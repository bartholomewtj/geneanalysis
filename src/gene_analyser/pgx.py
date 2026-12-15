"""Stage 5 — pharmacogenomics via PharmCAT.

PharmCAT is the reference implementation of CPIC's guidelines, so star-allele
calling and dosing guidance are delegated to it rather than reimplemented.

The important work here is refusing to over-claim. Star alleles are defined by
specific combinations of positions, and consumer arrays assay only some of them:

  - Absent positions are not reference. PharmCAT needs to know a position was
    not assayed, otherwise a missing variant is silently read as wild-type and
    the caller confidently returns *1/*1 — a normal-metabolizer result that is
    really just an absence of data.

  - CYP2D6 cannot be called from array data at all. Its clinically important
    alleles include whole-gene deletions, duplications and hybrid genes with
    CYP2D7; copy number is invisible to a genotyping array and cannot be
    recovered by imputation. It is suppressed with an explicit reason rather
    than reported.

  - A gene-wide coverage audit reads PharmCAT's own `*.match.json` and
    `*.missing_pgx_var.vcf` outputs and refuses any diplotype whose defining
    positions were not all observed. PharmCAT assigns the reference star
    allele wherever nothing contradicts it, so a call built from a partial
    subset of positions reports the rest as normal by construction -- the
    same failure CYP2D6 suppression exists to prevent, applied gene by gene
    instead of by a fixed list.

FDA boxed-warning and dosage-section flags are a second claim about a drug
label, not a finding about this person. They come from a curated YAML table
shipped in the package (`pgx_fda_labels.yaml`). Nothing fetches openFDA or
any other host at report time — a live lookup keyed on this person's genes
is a genotype leak. TGA is the local regulator; FDA wording can overclaim
here.
"""

from __future__ import annotations

import functools
import gzip
import json
import logging
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from .config import Settings, require_binary
from .models import GenotypeOrigin, PgxFinding, SourceKind
from .source_words import SourceWords, source_words
from .vcfio import info_get

logger = logging.getLogger(__name__)


class PgxError(RuntimeError):
    pass


def structurally_uncallable(words: SourceWords) -> dict[str, str]:
    """Gene-level refusals whose wording names the input."""
    return {
        "CYP2D6": (
            "CYP2D6 activity depends on gene deletions, duplications and CYP2D7 hybrid "
            f"alleles. {words.cyp2d6_copy_clause}, so no diplotype is reported. Dedicated CYP2D6 "
            "genotyping (long-read or copy-number aware) is required."
        ),
        "HLA-A": (
            "HLA typing requires resolution of a highly polymorphic region that "
            f"{words.hla_cover_clause}."
        ),
        "HLA-B": (
            "HLA typing requires resolution of a highly polymorphic region that "
            f"{words.hla_cover_clause}. This includes HLA-B*57:01 "
            "(abacavir), HLA-B*58:01 (allopurinol) and HLA-B*15:02 (carbamazepine)."
        ),
    }


def hla_b_remaining(words: SourceWords, *, positive: bool) -> str:
    """HLA-B leftover after a measured *57:01 tag."""
    cover = (
        "HLA typing requires resolution of a highly polymorphic region that "
        f"{words.hla_cover_clause}. HLA-B*58:01 (allopurinol) and "
        "HLA-B*15:02 (carbamazepine) remain untyped."
    )
    if positive:
        return cover
    return cover + " A negative HLA-B*57:01 tag is not HLA-B clear."


_ARRAY_WORDS = source_words(SourceKind.ARRAY)

# Genes whose clinically relevant variation is structural (copy number, hybrid
# genes, tandem arrangements) and therefore outside what an array or imputation
# can determine. Reported as uncallable rather than guessed.
STRUCTURALLY_UNCALLABLE: dict[str, str] = structurally_uncallable(_ARRAY_WORDS)


# Genes whose CPIC guidance is keyed on the genotype itself rather than a
# metaboliser/function class. PharmCAT therefore reports no phenotype ("n/a")
# even though the diplotype is a real, measured, usable result. Maps each
# diplotype to a plain-language phrase, plus True for the reference (common)
# form and False otherwise.
GENOTYPE_KEYED: dict[str, dict[str, tuple[str, bool]]] = {
    "VKORC1": {
        "C/C": ("usual warfarin sensitivity at this site", True),
        "C/T": ("increased warfarin sensitivity (one copy)", False),
        "T/T": ("increased warfarin sensitivity (two copies)", False),
    },
    "IFNL3": {
        "C/C": ("favourable interferon-response genotype", True),
        "C/T": ("reduced interferon-response genotype (one copy)", False),
        "T/T": ("reduced interferon-response genotype (two copies)", False),
    },
}

GENOTYPE_KEYED_NOTE = "genotype result, not a metaboliser class"


def _genotype_key(diplotype: str | None) -> str | None:
    """Normalize diplotype string to sorted allele pair like 'C/T' or 'C/C'."""
    if not diplotype or "/" not in diplotype:
        return None
    parts = diplotype.split("/")
    if len(parts) != 2:
        return None
    left = parts[0].strip().split()[-1].upper() if parts[0].strip() else ""
    right = parts[1].strip().split()[-1].upper() if parts[1].strip() else ""
    if not left or not right:
        return None
    alleles = sorted([left, right])
    return f"{alleles[0]}/{alleles[1]}"


def genotype_keyed_phrase(gene: PgxFinding) -> str | None:
    """Plain phrase for a genotype-keyed gene's diplotype, else None."""
    if not gene.gene or not gene.diplotype:
        return None
    gene_table = GENOTYPE_KEYED.get(gene.gene.upper())
    if not gene_table:
        return None
    key = _genotype_key(gene.diplotype)
    if not key or key not in gene_table:
        return None
    return gene_table[key][0]


def is_genotype_keyed_typical(gene: PgxFinding) -> bool:
    """True only when the phrase exists and is the reference form."""
    if not gene.gene or not gene.diplotype:
        return False
    gene_table = GENOTYPE_KEYED.get(gene.gene.upper())
    if not gene_table:
        return False
    key = _genotype_key(gene.diplotype)
    if not key or key not in gene_table:
        return False
    return gene_table[key][1]


# Remaining HLA-B alleles after a measured *57:01 tag. A negative tag is not
# "HLA-B clear"; *58:01 and *15:02 stay untyped.
HLA_B_REMAINING_UNCALLABLE = hla_b_remaining(_ARRAY_WORDS, positive=False)
HLA_B_REMAINING_UNCALLABLE_POSITIVE = hla_b_remaining(_ARRAY_WORDS, positive=True)


@dataclass(frozen=True)
class TagSite:
    """One chip SNP that can support a tagged PGx call, and only if assayed."""

    gene: str
    rsid: str
    chroms: tuple[str, ...]
    pos: int
    ref: str
    alt: str


@dataclass(frozen=True)
class TagObservation:
    """A measured genotype at a tag site. Absence of this object means unassayed."""

    site: TagSite
    alt_copies: int


# GRCh38 / rCRS. m.1555A>G is rs267606617; rs2395029 tags HLA-B*57:01.
MT_RNR1_TAG = TagSite(
    gene="MT-RNR1",
    rsid="rs267606617",
    chroms=("MT", "chrM", "M", "chrMT"),
    pos=1555,
    ref="A",
    alt="G",
)
HLA_B_5701_TAG = TagSite(
    gene="HLA-B",
    rsid="rs2395029",
    chroms=("6", "chr6"),
    pos=31_464_003,
    ref="T",
    alt="G",
)
TAG_SITES: tuple[TagSite, ...] = (MT_RNR1_TAG, HLA_B_5701_TAG)

MT_RNR1_NEGATIVE_PHENOTYPE = "this SNP not detected; other variants not tested"
HLA_B_5701_NEGATIVE_PHENOTYPE = (
    "this tag SNP not detected; not HLA-B clear. European *57:01 tag accuracy "
    "~99%; HLA-B*58:01 and *15:02 remain untyped."
)
HLA_B_5701_POSITIVE_PHENOTYPE = (
    "HLA-B*57:01 tagged proxy (~99% accurate in European populations). "
    "Not a sequenced HLA type; HLA-B*58:01 and *15:02 remain untyped."
)
MT_RNR1_POSITIVE_PHENOTYPE = (
    "tagged call: assayed m.1555A>G detected; other MT-RNR1 variants not tested"
)

_DEFAULT_MT_RNR1_DRUGS = (
    "amikacin",
    "gentamicin",
    "tobramycin",
    "streptomycin",
)
_DEFAULT_HLA_B_5701_DRUGS = ("abacavir",)
_HLA_B_5701_DRUG_NAMES = frozenset({"abacavir", "flucloxacillin"})


def _chrom_matches(chrom: str | None, site: TagSite) -> bool:
    if not chrom:
        return False
    return chrom in site.chroms


def _record_rsid(record: Mapping[str, Any]) -> str | None:
    value = record.get("id") or record.get("rsid")
    if not value or value == ".":
        return None
    return str(value)


def _alleles_compatible(record: Mapping[str, Any], site: TagSite) -> bool:
    ref = str(record.get("ref") or "")
    if ref.upper() != site.ref.upper():
        return False
    alt = record.get("alt")
    if alt is None or alt == "." or alt == "":
        return True
    return site.alt.upper() in {a.upper() for a in str(alt).split(",")}


def _record_matches_site(record: Mapping[str, Any], site: TagSite) -> bool:
    rsid = _record_rsid(record)
    if rsid == site.rsid:
        return _alleles_compatible(record, site)
    try:
        pos = int(record["pos"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        _chrom_matches(record.get("chrom"), site)
        and pos == site.pos
        and _alleles_compatible(record, site)
    )


def _alt_index(alt: str | None, site_alt: str) -> int | None:
    if alt is None or alt in {".", ""}:
        return None
    alleles = [a.upper() for a in str(alt).split(",")]
    try:
        return alleles.index(site_alt.upper()) + 1
    except ValueError:
        return None


def _gt_alleles(gt: Any) -> list[int] | None:
    if gt is None:
        return None
    if isinstance(gt, str):
        if gt in {".", "./.", ".|.", ""}:
            return None
        parts = gt.replace("|", "/").split("/")
        alleles: list[int] = []
        for part in parts:
            if part == ".":
                return None
            try:
                alleles.append(int(part))
            except ValueError:
                return None
        return alleles
    try:
        values = list(gt)
    except TypeError:
        return None
    if any(v is None for v in values):
        return None
    try:
        return [int(v) for v in values]
    except (TypeError, ValueError):
        return None


def _alt_copies(gt: Any, rec_alt: str | None, site_alt: str) -> int | None:
    alleles = _gt_alleles(gt)
    if alleles is None:
        return None
    target = _alt_index(rec_alt, site_alt)
    if target is None:
        return 0 if all(a == 0 for a in alleles) else None
    return sum(1 for a in alleles if a == target)


def measured_tag(
    records: Iterable[Mapping[str, Any]], site: TagSite
) -> TagObservation | None:
    """Return a measured observation of `site`, or None if it was not assayed.

    An absent row is not reference. An IMP-flagged row is imputed, not
    measured, so it cannot support a tagged call. ALT='.' is assayed hom-ref.
    """
    for record in records:
        if record.get("imp"):
            continue
        if not _record_matches_site(record, site):
            continue
        copies = _alt_copies(record.get("gt"), record.get("alt"), site.alt)
        if copies is None:
            continue
        return TagObservation(site=site, alt_copies=copies)
    return None


def _pysam_record_as_mapping(rec: Any) -> dict[str, Any]:
    alts = rec.alts
    alt = "." if not alts else ",".join(alts)
    gt = None
    if rec.samples:
        sample = rec.samples[0]
        gt = sample.get("GT")
    return {
        "chrom": rec.chrom,
        "pos": rec.pos,
        "ref": rec.ref,
        "alt": alt,
        "id": rec.id,
        "gt": gt,
        "imp": bool(info_get(rec, "IMP", False)),
    }


def lookup_tag_in_vcf(vcf_path: Path, site: TagSite) -> TagObservation | None:
    """Fetch a measured tag observation from a VCF. Missing site → None."""
    import pysam

    if not vcf_path.exists():
        return None
    with pysam.VariantFile(str(vcf_path)) as vcf:
        available = set(vcf.header.contigs)
        mappings: list[dict[str, Any]] = []
        for chrom in site.chroms:
            if chrom not in available:
                continue
            try:
                iterator = vcf.fetch(chrom, site.pos - 1, site.pos)
            except ValueError:
                continue
            for rec in iterator:
                mappings.append(_pysam_record_as_mapping(rec))
    return measured_tag(mappings, site)


def tagged_mt_rnr1(
    observation: TagObservation, existing: PgxFinding | None = None
) -> PgxFinding:
    """Build the assayed-m.1555A>G tagged call. Negative is never 'not at risk'."""
    drugs = (
        list(existing.drugs)
        if existing and existing.drugs
        else list(_DEFAULT_MT_RNR1_DRUGS)
    )
    if observation.alt_copies > 0:
        diplotype = "m.1555A>G (tagged)"
        phenotype = MT_RNR1_POSITIVE_PHENOTYPE
    else:
        diplotype = "m.1555A (tagged)"
        phenotype = MT_RNR1_NEGATIVE_PHENOTYPE
    return PgxFinding(
        gene="MT-RNR1",
        diplotype=diplotype,
        phenotype=phenotype,
        drugs=drugs,
        origin=GenotypeOrigin.MEASURED,
        tagged=True,
        tag_negative=(observation.alt_copies == 0),
    )


def tagged_hla_b_5701(
    observation: TagObservation, existing: PgxFinding | None = None
) -> PgxFinding:
    """Build the assayed-rs2395029 *57:01 proxy. Negative is never 'HLA-B clear'."""
    drugs: list[str] = []
    if existing and existing.drugs:
        for d in existing.drugs:
            if d.casefold() in _HLA_B_5701_DRUG_NAMES:
                drugs.append(d)
    if not any(d.casefold() == "abacavir" for d in drugs):
        drugs = list(_DEFAULT_HLA_B_5701_DRUGS) + drugs

    if observation.alt_copies > 0:
        diplotype = "rs2395029 T>G (tagged *57:01 proxy)"
        phenotype = HLA_B_5701_POSITIVE_PHENOTYPE
    else:
        diplotype = "rs2395029 T (tagged)"
        phenotype = HLA_B_5701_NEGATIVE_PHENOTYPE
    return PgxFinding(
        gene="HLA-B*57:01",
        diplotype=diplotype,
        phenotype=phenotype,
        drugs=drugs,
        origin=GenotypeOrigin.MEASURED,
        tagged=True,
        tag_negative=(observation.alt_copies == 0),
    )


def apply_tagged_calls(
    findings: list[PgxFinding],
    observations: Iterable[TagObservation],
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[PgxFinding]:
    """Replace MT-RNR1 / add HLA-B*57:01 when the tag SNP was measured.

    Unassayed tags are simply not in `observations`; those genes stay as
    parse_report left them (typically uncallable). CYP2D6 and HLA-A are
    untouched. Non-*57:01 HLA-B stays refused.
    """
    by_gene = {f.gene: f for f in findings}
    for observation in observations:
        if observation.site.rsid == MT_RNR1_TAG.rsid:
            by_gene["MT-RNR1"] = tagged_mt_rnr1(observation, by_gene.get("MT-RNR1"))
        elif observation.site.rsid == HLA_B_5701_TAG.rsid:
            existing = by_gene.get("HLA-B")
            by_gene["HLA-B*57:01"] = tagged_hla_b_5701(observation, existing)
            remaining_drugs: list[str] = []
            if existing and existing.drugs:
                remaining_drugs = [
                    d
                    for d in existing.drugs
                    if d.casefold() not in _HLA_B_5701_DRUG_NAMES
                ]
            words = source_words(source_kind)
            reason = hla_b_remaining(words, positive=observation.alt_copies > 0)
            if existing is None:
                by_gene["HLA-B"] = PgxFinding(
                    gene="HLA-B",
                    uncallable_reason=reason,
                    origin=GenotypeOrigin.MEASURED,
                    drugs=remaining_drugs,
                )
            else:
                by_gene["HLA-B"] = existing.model_copy(
                    update={
                        "uncallable_reason": reason,
                        "drugs": remaining_drugs,
                    }
                )
    return sorted(by_gene.values(), key=lambda f: f.gene)


def apply_tagged_calls_from_vcf(
    findings: list[PgxFinding],
    vcf_path: Path | None,
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[PgxFinding]:
    """Apply tagged calls from a VCF, or leave findings unchanged if none."""
    if vcf_path is None or not vcf_path.exists():
        return findings
    observations = [
        obs
        for site in TAG_SITES
        if (obs := lookup_tag_in_vcf(vcf_path, site)) is not None
    ]
    if not observations:
        return findings
    return apply_tagged_calls(findings, observations, source_kind=source_kind)


# GRCh38 names the mitochondrion chrM. Everything else just gains the prefix.
_CONTIG_RENAMES = {"MT": "chrM", "M": "chrM"}


def _pharmcat_contig(name: str) -> str:
    if name.startswith("chr"):
        return name
    return _CONTIG_RENAMES.get(name, f"chr{name}")


# ---------------------------------------------------------------------------
# Star-allele coverage audit (issue #40)
#
# PharmCAT assigns a gene's reference star allele wherever nothing observed
# contradicts it. That is fine when every defining position was assayed; it
# is not fine when some were not, because an unobserved position is then
# silently read as reference. This audit reads PharmCAT's own coverage
# accounting -- `*.match.json`'s `matchData.missingPositions` and
# `*.missing_pgx_var.vcf` -- and refuses the diplotype for any gene that was
# not fully covered, rather than inventing a coverage threshold.
# ---------------------------------------------------------------------------

Key = tuple[str, int]


@dataclass(frozen=True)
class GeneCoverage:
    """How much of a gene's star-allele definition this input actually observed."""

    gene: str
    observed: int
    missing: int
    missing_labels: tuple[str, ...]
    has_denominator: bool
    """False when this gene is known only from `missing_pgx_var.vcf`: that
    file names positions PharmCAT missed but never says how many exist in
    total, so `missing` is a lower bound, not a fraction."""

    @property
    def total(self) -> int | None:
        return self.observed + self.missing if self.has_denominator else None

    @property
    def complete(self) -> bool:
        return self.missing == 0


# vcfCall values that mean "not actually observed" -- a no-call must never be
# read as a matched, reference-supporting position.
_NO_CALL_VCF_CALLS = {None, "", ".", "./.", ".|."}


def find_match_json(pharmcat_dir: Path) -> Path | None:
    """Locate PharmCAT's per-gene match data. Unlike `find_report_json`, this
    never raises -- the coverage audit degrades to "not audited", it does not
    fail the pharmaco stage."""
    candidates = sorted(pharmcat_dir.glob("*.match.json"))
    return candidates[0] if candidates else None


def find_missing_pgx_vcf(pharmcat_dir: Path) -> Path | None:
    """Locate PharmCAT's missing-PGx-position VCF, plain or bgzipped."""
    for pattern in (
        "*.missing_pgx_var.vcf",
        "*.missing_pgx_var.vcf.gz",
        "*.missing_pgx_var.vcf.bgz",
    ):
        candidates = sorted(pharmcat_dir.glob(pattern))
        if candidates:
            return candidates[0]
    return None


def _position_key(chromosome: Any, position: Any) -> Key | None:
    if not chromosome or position is None:
        return None
    try:
        pos = int(position)
    except (TypeError, ValueError):
        return None
    return (_pharmcat_contig(str(chromosome)), pos)


def _position_label(record: Mapping[str, Any], key: Key) -> str:
    rsid = record.get("rsid")
    if isinstance(rsid, str) and rsid.strip() and rsid != ".":
        return rsid
    return f"{key[0]}:{key[1]}"


def read_match_coverage(
    path: Path,
) -> dict[str, tuple[set[Key], set[Key], dict[Key, str]]]:
    """Per gene: (observed positions, missing positions, position -> label).

    Defensive in `parse_report`'s style: malformed JSON, an unexpected top
    level, or a `GeneCall` missing the fields this reads yields fewer genes,
    never an exception. `variantsOfInterest` is deliberately not read -- those
    positions are not part of any allele definition.
    """
    result: dict[str, tuple[set[Key], set[Key], dict[Key, str]]] = {}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return result
    if not isinstance(data, dict):
        return result
    gene_calls = data.get("results")
    if not isinstance(gene_calls, list):
        return result

    for gene_call in gene_calls:
        if not isinstance(gene_call, dict):
            continue
        gene = gene_call.get("gene")
        if not gene:
            continue

        observed: set[Key] = set()
        missing: set[Key] = set()
        labels: dict[Key, str] = {}

        for variant in gene_call.get("variants") or []:
            if not isinstance(variant, dict):
                continue
            key = _position_key(variant.get("chromosome"), variant.get("position"))
            if key is None:
                continue
            if variant.get("vcfCall") in _NO_CALL_VCF_CALLS:
                missing.add(key)
                labels.setdefault(key, _position_label(variant, key))
            else:
                observed.add(key)

        match_data = gene_call.get("matchData")
        if isinstance(match_data, dict):
            for position in match_data.get("missingPositions") or []:
                if not isinstance(position, dict):
                    continue
                key = _position_key(
                    position.get("chromosome"), position.get("position")
                )
                if key is None:
                    continue
                missing.add(key)
                labels.setdefault(key, _position_label(position, key))

        prior = result.get(gene)
        if prior is not None:
            prior_observed, prior_missing, prior_labels = prior
            observed = observed | prior_observed
            missing = missing | prior_missing
            labels = {**prior_labels, **labels}
        result[gene] = (observed, missing, labels)

    return result


def read_missing_pgx_positions(path: Path) -> dict[str, dict[Key, str]]:
    """Per gene: position -> label, from `*.missing_pgx_var.vcf`.

    Streamed as text, gzip-aware, the same pattern `prepare_input` uses. The
    sample column is a placeholder named `Missing`; its `0|0` genotype is
    never read as an observation. A record carrying the `POI` flag is a
    position of interest, not part of an allele definition, and is skipped.
    """
    result: dict[str, dict[Key, str]] = {}
    if not path.exists():
        return result
    opener = gzip.open if path.suffix in {".gz", ".bgz"} else open
    try:
        with opener(path, "rt") as handle:  # type: ignore[operator]
            for line in handle:
                if not line or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 8:
                    continue
                chrom, pos_str, variant_id, _ref, _alt, _qual, _filter, info = fields[
                    :8
                ]
                info_fields = info.split(";")
                if any(f == "POI" for f in info_fields):
                    continue
                key = _position_key(chrom, pos_str)
                if key is None:
                    continue
                label = (
                    variant_id
                    if variant_id and variant_id != "."
                    else _position_label({}, key)
                )
                genes = ""
                for f in info_fields:
                    if f.startswith("PX="):
                        genes = f[len("PX=") :]
                        break
                for gene in genes.split(","):
                    gene = gene.strip()
                    if not gene:
                        continue
                    result.setdefault(gene, {}).setdefault(key, label)
    except OSError:
        return {}
    return result


def gene_coverage(pharmcat_dir: Path) -> dict[str, GeneCoverage]:
    """Union `match.json` and `missing_pgx_var.vcf` coverage, per gene.

    The two sources should agree; where they do not, the union refuses more,
    which is the conservative direction to be wrong in. Returns `{}` when
    neither file is present -- callers must treat that as "not audited", not
    as "audited and clean".
    """
    match_path = find_match_json(pharmcat_dir)
    vcf_path = find_missing_pgx_vcf(pharmcat_dir)

    match_coverage = read_match_coverage(match_path) if match_path else {}
    vcf_missing = read_missing_pgx_positions(vcf_path) if vcf_path else {}

    coverage: dict[str, GeneCoverage] = {}
    for gene in set(match_coverage) | set(vcf_missing):
        observed, missing, labels = match_coverage.get(gene, (set(), set(), {}))
        missing = set(missing)
        labels = dict(labels)
        has_denominator = gene in match_coverage

        for key, label in vcf_missing.get(gene, {}).items():
            missing.add(key)
            labels.setdefault(key, label)

        coverage[gene] = GeneCoverage(
            gene=gene,
            observed=len(observed),
            missing=len(missing),
            missing_labels=tuple(sorted(labels[k] for k in missing)),
            has_denominator=has_denominator,
        )
    return coverage


REFERENCE_ALLELE_SENTENCE = (
    "A star allele is assigned the reference form when nothing "
    "contradicts it, so a diplotype built from the remaining "
    "positions would report positions that were never assayed as normal."
)


def coverage_refusal_reason(cov: GeneCoverage) -> str:
    """Wording for a coverage-refused gene. Never echoes the withheld diplotype."""
    examples = ", ".join(cov.missing_labels[:3])
    more = (
        ""
        if len(cov.missing_labels) <= 3
        else f", and {len(cov.missing_labels) - 3} more"
    )
    if cov.has_denominator:
        scope = f"{cov.missing} of the {cov.total} positions"
    else:
        scope = f"At least {cov.missing} of the positions"
    return (
        f"{scope} that define {cov.gene}'s star alleles were not observed in "
        f"this input ({examples}{more}). {REFERENCE_ALLELE_SENTENCE} "
        f"The diplotype is withheld. This is an absence of evidence, "
        f"not evidence of a normal result."
    )


def apply_coverage_audit(
    findings: list[PgxFinding], coverage: dict[str, GeneCoverage]
) -> list[PgxFinding]:
    """Refuse any diplotype whose gene had an unobserved defining position.

    Must run before `apply_tagged_calls_from_vcf` -- a tagged MT-RNR1 or
    HLA-B*57:01 call is deliberately not derived from full gene coverage, and
    running this after would refuse them. Belt and braces: any finding already
    marked `tagged` is left untouched here too, and a gene already carrying an
    `uncallable_reason` (structural, or PharmCAT's own no-call) keeps its more
    specific reason rather than being overwritten by the coverage one. A gene
    absent from `coverage` is left alone -- absence of coverage data is not
    evidence the coverage was bad (issue #59's lesson, applied here too).
    """
    result: list[PgxFinding] = []
    for finding in findings:
        if finding.tagged or finding.uncallable_reason:
            result.append(finding)
            continue
        cov = coverage.get(finding.gene)
        if cov is None:
            result.append(finding)
            continue
        if cov.complete:
            result.append(
                finding.model_copy(
                    update={
                        "defining_positions_total": cov.total,
                        "defining_positions_missing": 0,
                    }
                )
            )
            continue
        result.append(
            finding.model_copy(
                update={
                    "diplotype": None,
                    "phenotype": None,
                    "activity_score": None,
                    "recommendations": [],
                    "cpic_level_a_drugs": [],
                    "uncallable_reason": coverage_refusal_reason(cov),
                    "defining_positions_total": cov.total,
                    "defining_positions_missing": cov.missing,
                }
            )
        )
    return sorted(result, key=lambda f: f.gene)


def _audit_and_log(findings: list[PgxFinding], pharmcat_dir: Path) -> list[PgxFinding]:
    """Run the coverage audit against whatever PharmCAT wrote to `pharmcat_dir`."""
    coverage = gene_coverage(pharmcat_dir)
    if not coverage:
        logger.warning(
            "No PharmCAT match data found in %s, so star-allele coverage was not "
            "audited. Any diplotype below may assign a reference allele from "
            "positions that were never assayed.",
            pharmcat_dir,
        )
        return findings
    audited = apply_coverage_audit(findings, coverage)
    complete = sum(1 for f in audited if f.defining_positions_missing == 0)
    refused = sum(
        1
        for f in audited
        if f.defining_positions_missing is not None and f.defining_positions_missing > 0
    )
    logger.info(
        "PharmCAT coverage audit: %d gene(s) with all defining positions observed, "
        "%d refused for incomplete coverage",
        complete,
        refused,
    )
    return audited


def _usable_by_pharmcat(ref: str, alt: str) -> bool:
    """False for records PharmCAT's preprocessor cannot normalize.

    Two kinds have to go:

    **Symbolic alleles.** AncestryDNA's indel probes come through `snps.to_vcf`
    as `<INS>`/`<DEL>` — 8,294 of them in a 677K export. A symbolic allele names
    no sequence, so `bcftools norm` cannot left-align it against the reference,
    and PharmCAT's preprocessor dies mid-write with an unsorted-index error
    pointing at a position nowhere near the real problem. They are no loss:
    star alleles are defined by specific sequence changes, which a symbolic
    placeholder does not provide.

    **N reference bases.** 141 records where `snps` could not resolve the
    reference base. Normalizing against a real reference makes them mismatch by
    construction.
    """
    if "N" in ref.upper():
        return False
    return not any(a.startswith("<") for a in alt.split(","))


def prepare_input(vcf_path: Path, dest: Path) -> tuple[Path, int]:
    """Write a PharmCAT-ready copy of a VCF. Returns the path and records dropped.

    Streams as text rather than through pysam so the contig rename and the
    filter happen in one pass, then bgzips and indexes with pysam so ingest's
    "no external binary dependency" rule still holds.
    """
    import pysam

    dest.parent.mkdir(parents=True, exist_ok=True)
    plain = dest.with_suffix("")
    dropped = 0

    opener = gzip.open if vcf_path.suffix == ".gz" else open
    with opener(vcf_path, "rt") as src, plain.open("w") as out:  # type: ignore[operator]
        for line in src:
            if line.startswith("##contig=<ID="):
                head, _, tail = line.partition("##contig=<ID=")
                name, sep, rest = tail.partition(",")
                if not sep:
                    name, sep, rest = tail.partition(">")
                out.write(f"##contig=<ID={_pharmcat_contig(name)}{sep}{rest}")
                continue
            if line.startswith("#"):
                out.write(line)
                continue

            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5 or not _usable_by_pharmcat(fields[3], fields[4]):
                dropped += 1
                continue
            fields[0] = _pharmcat_contig(fields[0])
            out.write("\t".join(fields) + "\n")

    pysam.tabix_compress(str(plain), str(dest), force=True)
    pysam.tabix_index(str(dest), preset="vcf", force=True)
    plain.unlink(missing_ok=True)

    logger.info(
        "PharmCAT input written to %s (%d record(s) dropped as unusable)",
        dest,
        dropped,
    )
    return dest, dropped


def run_pharmcat(
    vcf_path: Path,
    sample_id: str,
    settings: Settings,
    *,
    timeout_seconds: int = 1800,
) -> Path:
    """Run PharmCAT in Docker and return the directory holding its JSON report.

    The input VCF's directory is mounted read-only; PharmCAT writes only to the
    output directory.
    """
    docker = require_binary(
        settings.docker_bin, "Install Docker to run PharmCAT, or supply a report JSON."
    )
    out_dir = settings.sample_dir(sample_id) / "pharmcat"
    out_dir.mkdir(parents=True, exist_ok=True)

    # PharmCAT will not accept the ingested VCF as-is; see `prepare_input`.
    prepared, _ = prepare_input(
        vcf_path, settings.sample_dir(sample_id) / "pgx_ready.vcf.gz"
    )

    vcf_path = prepared.resolve()
    cmd = [
        docker,
        "run",
        "--rm",
        "-v",
        f"{vcf_path.parent}:/data:ro",
        "-v",
        f"{out_dir.resolve()}:/out",
        settings.pharmcat_image,
        "/pharmcat/pharmcat_pipeline",
        f"/data/{vcf_path.name}",
        "-o",
        "/out",
        "-reporterJson",
    ]

    logger.info("Running PharmCAT on %s", vcf_path.name)
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_seconds
        )
    except subprocess.TimeoutExpired as exc:
        raise PgxError(
            f"PharmCAT exceeded {timeout_seconds}s and was terminated."
        ) from exc

    if proc.returncode != 0:
        raise PgxError(
            f"PharmCAT failed (exit {proc.returncode}).\n"
            f"stderr:\n{proc.stderr[-3000:]}\n"
            "PharmCAT requires a GRCh38 VCF with its expected positions present; "
            "a preprocessing step may be needed for array-derived input."
        )
    return out_dir


def find_report_json(pharmcat_dir: Path) -> Path:
    """Locate PharmCAT's reporter JSON, whose exact filename varies by version."""
    candidates = sorted(pharmcat_dir.glob("*.report.json")) or sorted(
        pharmcat_dir.glob("*report*.json")
    )
    if not candidates:
        raise PgxError(
            f"No PharmCAT report JSON found in {pharmcat_dir}. "
            f"Contents: {[p.name for p in pharmcat_dir.iterdir()][:10]}"
        )
    return candidates[0]


def parse_report(
    report_json: Path,
    *,
    origin: GenotypeOrigin = GenotypeOrigin.MEASURED,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[PgxFinding]:
    """Translate PharmCAT's reporter JSON into report findings.

    The schema has shifted across PharmCAT versions, so gene and drug records are
    read defensively: an unrecognized shape yields fewer findings rather than a
    crash.
    """
    data = json.loads(report_json.read_text())
    findings: dict[str, PgxFinding] = {}
    words = source_words(source_kind)
    uncallable = structurally_uncallable(words)

    for gene_record in _iter_genes(data):
        symbol = gene_record.get("gene") or gene_record.get("geneSymbol")
        if not symbol:
            continue

        if symbol in uncallable:
            findings[symbol] = PgxFinding(
                gene=symbol,
                origin=origin,
                drugs=_related_drug_names(gene_record),
                uncallable_reason=uncallable[symbol],
            )
            continue

        diplotype, phenotype = _extract_call(gene_record)

        # Genotype-keyed genes (e.g. VKORC1, IFNL3) have real diplotype calls but
        # PharmCAT reports phenotype as "n/a" because CPIC guidance is keyed on
        # genotype rather than metaboliser class. Keep the call and normalize
        # phenotype to None so "n/a" does not trigger _is_no_call.
        if (
            symbol in GENOTYPE_KEYED
            and diplotype
            and _genotype_key(diplotype) in GENOTYPE_KEYED[symbol]
        ):
            findings[symbol] = PgxFinding(
                gene=symbol,
                diplotype=diplotype,
                phenotype=None,
                activity_score=_first_str(gene_record, "activityScore"),
                drugs=_related_drug_names(gene_record),
                cpic_level_a_drugs=_level_a_from_related(gene_record),
                origin=origin,
            )
            continue

        # PharmCAT reports genes it could not call as "Unknown/Unknown" with a
        # "No Result" phenotype rather than omitting them. Passing that through
        # as a diplotype would present an absence of data as a finding, so it is
        # normalized to no call — the same reasoning as STRUCTURALLY_UNCALLABLE,
        # applied to genes that failed for input-specific reasons.
        if _is_no_call(diplotype, phenotype):
            findings[symbol] = PgxFinding(
                gene=symbol,
                origin=origin,
                drugs=_related_drug_names(gene_record),
                uncallable_reason=(
                    f"PharmCAT returned no call for {symbol} from this input. The "
                    f"positions defining its alleles {words.no_call_covered_by}, "
                    "so no diplotype can be reported. This is an absence "
                    "of evidence, not evidence of a normal result."
                ),
            )
            continue

        findings[symbol] = PgxFinding(
            gene=symbol,
            diplotype=diplotype,
            phenotype=phenotype,
            activity_score=_first_str(gene_record, "activityScore"),
            drugs=_related_drug_names(gene_record),
            cpic_level_a_drugs=_level_a_from_related(gene_record),
            origin=origin,
        )

    _attach_drugs(data, findings)

    # Ensure structurally uncallable genes are always represented, even when
    # PharmCAT omitted them entirely — their absence is itself the finding.
    for gene, reason in uncallable.items():
        findings.setdefault(
            gene, PgxFinding(gene=gene, origin=origin, uncallable_reason=reason)
        )

    return sorted(findings.values(), key=lambda f: f.gene)


def _iter_genes(data: dict):
    """Yield per-gene records across the shapes PharmCAT versions have used.

    PharmCAT 3.4 keys `genes` by gene symbol with a single record as the value
    (`{"CYP2C19": {...}}`). Earlier versions keyed it by annotation source with a
    list (`{"CPIC": [{...}, ...]}`). Only the list shape was handled, so on 3.4
    every real gene was skipped and the report contained nothing but the three
    genes suppressed as structurally uncallable — which looked like a plausible
    result rather than a parsing failure.
    """
    genes = data.get("genes")
    if isinstance(genes, dict):
        for value in genes.values():
            if isinstance(value, list):
                yield from (g for g in value if isinstance(g, dict))
            elif isinstance(value, dict):
                yield value
    elif isinstance(genes, list):
        yield from (g for g in genes if isinstance(g, dict))

    for report in data.get("geneReports", []) or []:
        if isinstance(report, dict):
            yield report


def _related_drug_names(gene_record: dict) -> list[str]:
    """Drug names attached directly to a gene record.

    3.4 carries `relatedDrugs` on the gene itself, which is more reliable than
    walking the top-level `drugs` map and reversing the gene association.
    """
    names: list[str] = []
    for drug in gene_record.get("relatedDrugs") or []:
        if isinstance(drug, dict) and drug.get("name"):
            names.append(drug["name"])
        elif isinstance(drug, str):
            names.append(drug)
    return names


def _level_a_from_related(gene_record: dict) -> list[str]:
    """CPIC Level A drug names declared on the gene record, if the JSON has them."""
    names: list[str] = []
    for drug in gene_record.get("relatedDrugs") or []:
        if not isinstance(drug, dict) or not drug.get("name"):
            continue
        source = _source_label(drug.get("source")) or _source_from_drug(drug)
        if _is_cpic_level_a(source, _guideline_level(drug)):
            names.append(drug["name"])
    return names


NO_CALL_TOKENS = {"unknown", "no result", "indeterminate/unknown", "n/a"}


def _is_no_call(diplotype: str | None, phenotype: str | None) -> bool:
    """True when PharmCAT reported a placeholder instead of an actual call."""
    if not diplotype and not phenotype:
        return True
    if phenotype and phenotype.strip().lower() in NO_CALL_TOKENS:
        return True
    if diplotype:
        parts = [p.strip().lower() for p in diplotype.split("/") if p.strip()]
        if parts and all(p in NO_CALL_TOKENS for p in parts):
            return True
    return False


def _extract_call(gene_record: dict) -> tuple[str | None, str | None]:
    """Pull the diplotype and metabolizer phenotype out of a gene record."""
    for key in ("recommendationDiplotypes", "sourceDiplotypes", "diplotypes"):
        entries = gene_record.get(key)
        if not isinstance(entries, list) or not entries:
            continue
        entry = entries[0]
        if not isinstance(entry, dict):
            continue
        label = (
            entry.get("label")
            or _join(entry.get("alleles"))
            # 3.4 splits the diplotype into two allele objects; `label` is
            # normally present alongside them, but building it from the parts
            # keeps this working if that changes again.
            or _allele_pair(entry)
        )
        phenotypes = entry.get("phenotypes") or entry.get("phenotype")
        return label, _join(phenotypes)
    return None, None


def _allele_pair(entry: dict) -> str | None:
    raw_names = [
        (entry.get(key) or {}).get("name")
        for key in ("allele1", "allele2")
        if isinstance(entry.get(key), dict)
    ]
    names: list[str] = [n for n in raw_names if n is not None and n]
    return "/".join(names) if names else None


def _join(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [v.get("name") if isinstance(v, dict) else str(v) for v in value]
        joined = ", ".join(p for p in parts if p)
        return joined or None
    return str(value)


def _first_str(record: dict, key: str) -> str | None:
    value = record.get(key)
    return None if value is None else str(value)


def _iter_drug_records(data: dict):
    """Yield (drug, source) across the shapes PharmCAT versions have used.

    3.4 nests them two deep: `{"CPIC Guideline Annotation": {"clopidogrel": {...}}}`.
    Iterating the old way yielded the source names as bare strings, which the
    isinstance check then discarded — so no drug ever gained a recommendation.
    The nesting key is also the guideline source; a flat list may carry `source`
    on the drug or its first guideline.
    """
    drugs = data.get("drugs")
    if isinstance(drugs, dict):
        for source_key, by_source in drugs.items():
            source = _source_label(source_key)
            if isinstance(by_source, dict):
                yield from (
                    (d, source) for d in by_source.values() if isinstance(d, dict)
                )
            elif isinstance(by_source, list):
                yield from ((d, source) for d in by_source if isinstance(d, dict))
    elif isinstance(drugs, list):
        for drug in drugs:
            if isinstance(drug, dict):
                yield drug, _source_from_drug(drug)


def _source_label(key: object) -> str | None:
    if not isinstance(key, str) or not key.strip():
        return None
    upper = key.upper()
    if "CPIC" in upper:
        return "CPIC"
    if "DPWG" in upper:
        return "DPWG"
    if "FDA" in upper:
        return "FDA"
    return key


def _source_from_drug(drug: dict) -> str | None:
    labelled = _source_label(drug.get("source"))
    if labelled:
        return labelled
    for guideline in drug.get("guidelines") or []:
        if isinstance(guideline, dict):
            labelled = _source_label(guideline.get("source"))
            if labelled:
                return labelled
    return None


def _guideline_level(drug: dict) -> str | None:
    """CPIC pair level if the reporter JSON exposes one, else None.

    Do not invent a Level A table when the field is absent: refuse
    `established` on that pair instead (#29).
    """
    for key in ("cpicLevel", "level", "guidelineLevel"):
        value = drug.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    for guideline in drug.get("guidelines") or []:
        if not isinstance(guideline, dict):
            continue
        for key in ("cpicLevel", "level", "guidelineLevel"):
            value = guideline.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    return None


def _is_cpic_level_a(source: str | None, level: str | None) -> bool:
    if not source or source.upper() != "CPIC" or not level:
        return False
    normalized = level.lower().replace("level", "").strip()
    return normalized == "a"


def _attach_drugs(data: dict, findings: dict[str, PgxFinding]) -> None:
    """Attach affected drugs and recommendation text to the genes that drive them."""
    for drug, source in _iter_drug_records(data):
        if not isinstance(drug, dict):
            continue
        name = drug.get("name") or drug.get("drug")
        if not name:
            continue

        recommendations = [
            text
            for entry in drug.get("guidelines", []) or []
            if isinstance(entry, dict)
            for text in _recommendation_texts(entry)
        ]
        level_a = _is_cpic_level_a(source, _guideline_level(drug))

        for gene in _related_genes(drug):
            finding = findings.get(gene)
            if finding is None:
                continue
            if name not in finding.drugs:
                finding.drugs.append(name)
            if level_a and name not in finding.cpic_level_a_drugs:
                finding.cpic_level_a_drugs.append(name)
            # A suppressed gene must not carry dosing advice: the advice depends
            # on a diplotype that was never determined.
            if finding.uncallable_reason:
                continue
            for text in recommendations:
                if text not in finding.recommendations:
                    finding.recommendations.append(text)


def _recommendation_texts(guideline: dict) -> list[str]:
    texts: list[str] = []
    for annotation in guideline.get("annotations", []) or []:
        if not isinstance(annotation, dict):
            continue
        for key in ("drugRecommendation", "recommendation", "text"):
            value = annotation.get(key)
            if isinstance(value, str) and value.strip():
                texts.append(value.strip())
                break
    return texts


def _related_genes(drug: dict) -> list[str]:
    genes = drug.get("relatedGenes") or drug.get("genes") or []
    result: list[str] = []
    for gene in genes:
        if isinstance(gene, str):
            result.append(gene)
        elif isinstance(gene, dict):
            symbol = gene.get("symbol") or gene.get("gene")
            if symbol:
                result.append(symbol)
    return result


def analyse(
    vcf_path: Path,
    sample_id: str,
    settings: Settings,
    *,
    origin: GenotypeOrigin = GenotypeOrigin.MEASURED,
    report_json: Path | None = None,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[PgxFinding]:
    """Parse PharmCAT findings, running PharmCAT first unless one is supplied.

    `report_json` accepts a report produced elsewhere. This is what makes the
    stage usable from inside a container: `run_pharmcat` shells out to `docker
    run`, which cannot work from within a container that has no Docker socket,
    and even with one the bind-mount paths it builds refer to the wrong host.
    Running PharmCAT alongside the container and passing its output in keeps the
    parsing — the part that encodes the CYP2D6 refusal and the drug mapping — in
    one place rather than duplicated by whoever works around the limitation.
    """
    if report_json is not None:
        if not report_json.exists():
            raise PgxError(f"PharmCAT report not found at {report_json}.")
        logger.info("Parsing supplied PharmCAT report %s", report_json)
        findings = parse_report(report_json, origin=origin, source_kind=source_kind)
        findings = _audit_and_log(findings, report_json.parent)
        findings = apply_tagged_calls_from_vcf(
            findings, vcf_path, source_kind=source_kind
        )
        logger.info(
            "PharmCAT: %d genes reported, %d suppressed as uncallable from this input",
            len(findings),
            sum(1 for f in findings if f.uncallable_reason),
        )
        return findings

    out_dir = run_pharmcat(vcf_path, sample_id, settings)
    findings = parse_report(
        find_report_json(out_dir), origin=origin, source_kind=source_kind
    )
    findings = _audit_and_log(findings, out_dir)
    findings = apply_tagged_calls_from_vcf(findings, vcf_path, source_kind=source_kind)
    logger.info(
        "PharmCAT: %d genes reported, %d suppressed as uncallable from this input",
        len(findings),
        sum(1 for f in findings if f.uncallable_reason),
    )
    return findings


def version_from_image(image: str) -> str | None:
    """PharmCAT version implied by a docker image tag, or None for `:latest`."""
    if ":" not in image:
        return None
    tag = image.rsplit(":", 1)[-1].strip()
    if not tag or tag == "latest":
        return None
    return tag


def version_from_report(report_json: Path | None) -> str | None:
    """PharmCAT version declared in a reporter JSON, if the schema carries one."""
    if report_json is None or not report_json.exists():
        return None
    try:
        data = json.loads(report_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    for key in ("pharmcatVersion", "pharmcat_version", "version"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    meta = data.get("metadata") or data.get("meta")
    if isinstance(meta, dict):
        for key in ("pharmcatVersion", "pharmcat_version", "version"):
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def resolve_version(image: str, report_json: Path | None = None) -> str | None:
    """Prefer the pinned image tag; fall back to a version in the reporter JSON."""
    return version_from_image(image) or version_from_report(report_json)


# ---------------------------------------------------------------------------
# Offline FDA label flags (issue #291)
#
# A fact about a US drug label, not a finding about this person. The table
# is shipped in the package; a live openFDA call at report time would leak
# this person's genes. A flag may only name a drug already on that gene's
# PharmCAT finding — never a drug-first index (#185).
# ---------------------------------------------------------------------------

FDA_LABELS_PATH = Path(__file__).parent / "pgx_fda_labels.yaml"

FDA_LABEL_CAVEAT = (
    "These flags come from United States FDA prescribing information. The "
    "Therapeutic Goods Administration (TGA) is the regulator in Australia, and "
    "the Australian Product Information for the same medicine may differ or may "
    "carry no pharmacogenomic statement at all. This is not Australian product "
    "information, it is not a finding about this person, and it is not a reason "
    "to start, stop or change a medicine."
)


class FdaLabelSection(StrEnum):
    BOXED_WARNING = "boxed_warning"
    DOSAGE = "dosage_and_administration"


class FdaLabelTableError(ValueError):
    """The curated FDA label table failed schema validation."""


class FdaLabelEntry(BaseModel):
    gene: str = Field(min_length=1)
    drug: str = Field(min_length=1)
    section: FdaLabelSection
    summary: str = Field(min_length=1)
    checked: str = Field(min_length=1)


class FdaLabelTable(BaseModel):
    name: str
    version: str
    regulator: str
    citation: str
    url: str
    notes: str
    pair_count: int
    entries: list[FdaLabelEntry]

    @model_validator(mode="after")
    def _check(self) -> FdaLabelTable:
        from .actionability import normalise_gene

        if not self.citation.strip():
            raise ValueError("citation is required")
        if not self.notes.strip():
            raise ValueError("notes is required")
        if self.pair_count != len(self.entries):
            raise ValueError(
                f"pair_count {self.pair_count} does not match "
                f"{len(self.entries)} entries"
            )
        keys: list[tuple[str, str, FdaLabelSection]] = []
        for entry in self.entries:
            expected = normalise_gene(entry.gene)
            if expected != entry.gene:
                raise ValueError(
                    f"{entry.gene!r} is not stored normalised (expected {expected!r})"
                )
            keys.append((entry.gene, entry.drug, entry.section))
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate (gene, drug, section) in list")
        return self


def load_fda_labels(path: Path = FDA_LABELS_PATH) -> FdaLabelTable:
    """Load and validate the curated FDA PGx label table."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return FdaLabelTable.model_validate(raw)
    except Exception as exc:
        raise FdaLabelTableError(f"{path.name}: {exc}") from exc


@functools.lru_cache(maxsize=1)
def _fda_labels_cached() -> FdaLabelTable:
    return load_fda_labels()


@dataclass(frozen=True)
class GeneLabelFlags:
    gene: str
    regulator: str
    boxed_warning_drugs: tuple[str, ...]
    dose_section_drugs: tuple[str, ...]


def fda_label_flags(findings: Iterable[PgxFinding]) -> list[GeneLabelFlags]:
    """Return gene-first FDA label flags for callable or tagged findings.

    A drug is included only when it is already on that finding's `drugs`
    list. The table never introduces a name the gene row does not already
    show (#185). Findings with an `uncallable_reason` are skipped: a
    regulator flag beside "treat as untested" reads as a finding.
    """
    from . import medications
    from .actionability import normalise_gene

    table = _fda_labels_cached()
    by_gene: dict[str, list[FdaLabelEntry]] = {}
    for entry in table.entries:
        by_gene.setdefault(entry.gene, []).append(entry)

    flags: list[GeneLabelFlags] = []
    for finding in findings:
        if finding.uncallable_reason:
            continue
        gene_key = normalise_gene(finding.gene)
        if not gene_key:
            continue
        entries = by_gene.get(gene_key)
        if not entries:
            continue

        boxed: list[str] = []
        dose: list[str] = []
        seen_boxed: set[str] = set()
        seen_dose: set[str] = set()
        for drug_name in finding.drugs:
            drug_key = medications.normalise(drug_name)
            if not drug_key:
                continue
            for entry in entries:
                if medications.normalise(entry.drug) != drug_key:
                    continue
                if entry.section is FdaLabelSection.BOXED_WARNING:
                    if drug_name not in seen_boxed:
                        boxed.append(drug_name)
                        seen_boxed.add(drug_name)
                elif entry.section is FdaLabelSection.DOSAGE:
                    if drug_name not in seen_dose:
                        dose.append(drug_name)
                        seen_dose.add(drug_name)

        if boxed or dose:
            flags.append(
                GeneLabelFlags(
                    gene=finding.gene,
                    regulator=table.regulator,
                    boxed_warning_drugs=tuple(boxed),
                    dose_section_drugs=tuple(dose),
                )
            )

    flags.sort(key=lambda item: item.gene)
    return flags

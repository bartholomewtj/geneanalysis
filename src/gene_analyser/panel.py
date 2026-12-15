"""Stage — score the curated catalogue against measured and imputed VCFs.

Measured calls win; imputed calls are retained only at the DR2 floor and are
reported in a separate weaker tier. Sub-floor calls remain not_on_chip.
`ALT='.'` is an assayed homozygous-reference call, not a missing site.

Catalogue findings never become recommendations.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pysam

from .catalogue import CatalogueEntry, validate
from .clinvar import _zygosity, canonical_chrom, implausible_homozygote
from .config import Settings
from .gnomad import GnomadAF
from .models import Category, PanelFinding, PanelStatus, SourceKind
from .source_words import SourceWords, fill, source_words
from .vcfio import info_float, info_get

DEFAULT_MIN_DR2 = Settings.model_fields["min_dr2"].default

logger = logging.getLogger(__name__)

_NO_IMPUTED_CATEGORIES = frozenset({Category.MEDICATIONS, Category.CARRIER_FAMILY})
_NO_IMPUTED_IDS = frozenset({"apoe"})


def _refuse_imputed(entry: CatalogueEntry) -> bool:
    return entry.category in _NO_IMPUTED_CATEGORIES or entry.id in _NO_IMPUTED_IDS


def _tier_for(entry: CatalogueEntry, status: PanelStatus) -> str:
    if status is PanelStatus.IMPUTED and entry.tier == "supported":
        return "preliminary"
    return entry.tier


def _story_fields(entry: CatalogueEntry) -> dict:
    return {
        "function": entry.function,
        "topics": list(entry.topics),
        "headline": entry.headline,
        "story": entry.story,
        "noteworthy_genotypes": list(entry.noteworthy_genotypes),
        "limited": entry.limited,
        "named": entry.named,
    }


def _for_you_line(
    entry: CatalogueEntry, key: str | None, words: SourceWords
) -> str | None:
    if not entry.for_you or not key:
        return None
    text = entry.for_you.get(key)
    if not text:
        return None
    return fill(text.strip(), words)


COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def _revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def _gt_string(gt: tuple[int | None, ...]) -> str:
    return "/".join("." if a is None else str(a) for a in gt)


def _alleles_string(ref: str, alt: str, gt: tuple[int | None, ...]) -> str:
    """Unphased diploid (or haploid) allele letters, sorted within the call."""
    letters: list[str] = []
    for a in gt:
        if a is None:
            continue
        letters.append(ref if a == 0 else alt)
    if not letters:
        return ""
    if len(letters) == 1:
        return letters[0]
    return "".join(sorted(letters))


class _Site:
    __slots__ = ("ref", "alt", "gt", "chrom", "dr2", "imputed")

    def __init__(
        self,
        ref: str,
        alt: str | None,
        gt: tuple[int | None, ...],
        chrom: str,
        dr2: float | None = None,
        imputed: bool = False,
    ):
        self.ref = ref
        self.alt = alt
        self.gt = gt
        self.chrom = chrom
        self.dr2 = dr2
        self.imputed = imputed

    @property
    def is_homref_dot(self) -> bool:
        return self.alt is None


def _index_sites(vcf_path: Path) -> dict[tuple[str, int], _Site]:
    """Index the measured VCF by (canonical chrom, pos).

    A 150-site catalogue against a ~600k-row array VCF is cheap to walk
    once. Fetch-by-position would also work (the file is tabixed) but
    walking once means `ALT='.'` records — which pysam still yields —
    are not lost to a fetch that some writers omit from the index.
    """
    index: dict[tuple[str, int], _Site] = {}
    with pysam.VariantFile(str(vcf_path)) as vcf:
        sample = vcf.header.samples[0]
        for rec in vcf:
            if rec.ref is None:
                continue
            gt = rec.samples[sample].get("GT")
            if gt is None:
                continue
            alt = None if rec.alts is None else rec.alts[0]
            index[(canonical_chrom(rec.chrom), rec.pos)] = _Site(
                rec.ref, alt, tuple(gt), rec.chrom
            )
    return index


def _index_imputed_sites(vcf_path: Path, min_dr2: float):
    usable: dict[tuple[str, int], _Site] = {}
    below: dict[tuple[str, int], float | None] = {}
    with pysam.VariantFile(str(vcf_path)) as vcf:
        sample = vcf.header.samples[0]
        for rec in vcf:
            if rec.ref is None:
                continue
            gt = rec.samples[sample].get("GT")
            if gt is None:
                continue
            key = (canonical_chrom(rec.chrom), rec.pos)
            dr2 = info_float(rec, "DR2")
            is_imp = bool(info_get(rec, "IMP", False))
            if is_imp and (dr2 is None or dr2 < min_dr2):
                below[key] = dr2
                continue
            alt = None if rec.alts is None else rec.alts[0]
            usable[key] = _Site(
                rec.ref, alt, tuple(gt), rec.chrom, dr2=dr2, imputed=is_imp
            )
    return usable, below


def _merge_indexes(measured, imputed):
    merged = dict(imputed)
    merged.update(measured)
    return merged


def _align(
    entry: CatalogueEntry, site: _Site
) -> tuple[str, str, tuple[int | None, ...]] | None:
    """Return (ref, alt, gt) in catalogue orientation, or None if alleles clash.

    Catalogue REF/ALT are the conformed VCF's alleles. A swapped pair is
    inverted so 0/0 still means "no copies of the catalogue alt". A
    reverse-complemented pair is treated the same way — palindromic
    sites were flagged at curation.
    """
    assert entry.grch38 is not None
    want_ref = entry.grch38.ref
    want_alt = entry.grch38.alt
    got_ref = site.ref
    got_alt = site.alt
    if got_alt is None:
        # Assayed hom-ref. Trust the catalogue alt; the site has no ALT to compare.
        if (
            got_ref.upper() != want_ref.upper()
            and _revcomp(got_ref).upper() != want_ref.upper()
        ):
            return None
        return want_ref, want_alt, site.gt
    if got_ref.upper() == want_ref.upper() and got_alt.upper() == want_alt.upper():
        return want_ref, want_alt, site.gt
    if got_ref.upper() == want_alt.upper() and got_alt.upper() == want_ref.upper():
        inverted = tuple(
            None if a is None else (1 - a if a in (0, 1) else a) for a in site.gt
        )
        return want_ref, want_alt, inverted
    if (
        _revcomp(got_ref).upper() == want_ref.upper()
        and _revcomp(got_alt).upper() == want_alt.upper()
    ):
        return want_ref, want_alt, site.gt
    if (
        _revcomp(got_ref).upper() == want_alt.upper()
        and _revcomp(got_alt).upper() == want_ref.upper()
    ):
        inverted = tuple(
            None if a is None else (1 - a if a in (0, 1) else a) for a in site.gt
        )
        return want_ref, want_alt, inverted
    return None


def _pick_text(entry: CatalogueEntry, key: str) -> str:
    text = entry.genotypes.get(key)
    if text:
        return text
    # Unphased het is written 0/1; some maps also use 1/0.
    if key == "1/0":
        return entry.genotypes.get("0/1", "")
    return ""


def _score_snp(
    entry: CatalogueEntry,
    index: dict[tuple[str, int], _Site],
    *,
    inferred_sex: str | None,
    gnomad: GnomadAF | None,
    below_floor: dict[tuple[str, int], float | None] | None = None,
    min_dr2: float | None = None,
    source_kind: SourceKind | None = None,
) -> PanelFinding:
    assert entry.grch38 is not None
    words = source_words(source_kind or SourceKind.ARRAY)
    site = index.get((entry.canonical_chrom, entry.grch38.pos))
    if site is not None and site.imputed and _refuse_imputed(entry):
        site = None

    if site is None:
        below = {} if _refuse_imputed(entry) else (below_floor or {})
        key = (entry.canonical_chrom, entry.grch38.pos)
        dr2 = below.get(key)
        interpretation = f"{entry.name} was {words.not_covered}."
        if key in below:
            floor = min_dr2 if min_dr2 is not None else 0.0
            value = (
                f"at DR2 {dr2:.2f}, " if dr2 is not None else "with no DR2 recorded, "
            )
            interpretation = (
                f"{entry.name} was not measured on {words.input_noun}. It was imputed "
                f"{value}below the DR2 floor ({floor:.2f}), so it is not reported."
            )
        return PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype=None,
            interpretation=interpretation,
            status=PanelStatus.NOT_ON_CHIP,
            dr2=dr2,
            citation=entry.citation,
            rsid=entry.id if entry.id.startswith("rs") else None,
            **_story_fields(entry),
        )

    aligned = _align(entry, site)
    if aligned is None:
        return PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype=None,
            interpretation=(
                f"{entry.name} is on {words.input_noun} at this position but the "
                "alleles do not match the catalogue, so it was not scored."
            ),
            status=PanelStatus.UNRESOLVED,
            dr2=site.dr2,
            citation=entry.citation,
            rsid=entry.id if entry.id.startswith("rs") else None,
            **_story_fields(entry),
        )

    ref, alt, gt = aligned
    status = PanelStatus.IMPUTED if site.imputed else PanelStatus.MEASURED
    gt_key = _gt_string(gt)
    chrom = site.chrom
    zygosity = _zygosity(gt, chrom=chrom, inferred_sex=inferred_sex)
    # Hom-ref: _zygosity returns None. That is 0/0, not missing.
    is_male = (inferred_sex or "").strip().lower() == "male"
    haploid_chrom = entry.canonical_chrom in {"X", "Y", "MT"}
    if is_male and haploid_chrom and zygosity == "heterozygous":
        return PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype=gt_key,
            interpretation=(
                f"{entry.name} was called heterozygous on a single-copy "
                "chromosome in a male sample. That is a probable genotyping "
                "artifact, not a finding."
            ),
            status=PanelStatus.ARTIFACT,
            dr2=site.dr2,
            citation=entry.citation,
            artifact_reason=(
                "Heterozygous call on male "
                f"{entry.canonical_chrom}; the chromosome is haploid."
            ),
            rsid=entry.id if entry.id.startswith("rs") else None,
            **_story_fields(entry),
        )

    if is_male and haploid_chrom:
        alleles = [a for a in gt if a is not None]
        hap_key = "1" if any(a > 0 for a in alleles) else "0"
        text = _pick_text(entry, hap_key) or _pick_text(entry, gt_key)
        genotype = hap_key
    else:
        text = _pick_text(entry, gt_key)
        genotype = gt_key

    if text:
        text = fill(text, words, name=entry.name)
    else:
        text = f"{entry.name}: genotype {genotype} has no catalogue interpretation."

    artifact = None
    if entry.tier == "supported" and zygosity in {"homozygous_alt", "hemizygous"}:
        surveyed = None
        af = None
        if gnomad is not None:
            surveyed = gnomad.lookup(chrom, entry.grch38.pos, ref, alt)
            if surveyed is not None:
                af = surveyed.af
        artifact = implausible_homozygote(zygosity, af, surveyed=surveyed)

    if artifact:
        return PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype=genotype,
            interpretation=text,
            status=PanelStatus.ARTIFACT,
            dr2=site.dr2,
            citation=entry.citation,
            artifact_reason=artifact,
            rsid=entry.id if entry.id.startswith("rs") else None,
            **_story_fields(entry),
        )

    return PanelFinding(
        id=entry.id,
        name=entry.name,
        gene=entry.gene,
        category=entry.category,
        tier=_tier_for(entry, status),
        genotype=genotype,
        interpretation=text,
        for_you=_for_you_line(entry, genotype, words),
        status=status,
        dr2=site.dr2,
        citation=entry.citation,
        rsid=entry.id if entry.id.startswith("rs") else None,
        **_story_fields(entry),
    )


def _score_composite(
    entry: CatalogueEntry,
    by_id: dict[str, PanelFinding],
    members: dict[str, CatalogueEntry],
    index: dict[tuple[str, int], _Site],
    *,
    source_kind: SourceKind | None = None,
) -> PanelFinding:
    words = source_words(source_kind or SourceKind.ARRAY)
    missing: list[str] = []
    imputed_members: list[str] = []
    parts: list[str] = []
    for mid in entry.members:
        scored = by_id.get(mid)
        member = members[mid]
        if scored is None or scored.status is PanelStatus.NOT_ON_CHIP:
            missing.append(mid)
            continue
        if scored.status is PanelStatus.IMPUTED:
            imputed_members.append(mid)
            continue
        if scored.status is PanelStatus.UNRESOLVED or scored.genotype is None:
            missing.append(mid)
            continue
        site = (
            index.get((member.canonical_chrom, member.grch38.pos))
            if member.grch38
            else None
        )
        if site is None:
            missing.append(mid)
            continue
        if site.imputed:
            imputed_members.append(mid)
            continue
        aligned = _align(member, site)
        if aligned is None:
            missing.append(mid)
            continue
        ref, alt, gt = aligned
        parts.append(_alleles_string(ref, alt, gt) or scored.genotype)

    if missing or imputed_members:
        if imputed_members and missing:
            text = (
                f"{entry.name} could not be determined: "
                f"{', '.join(missing)} {words.not_covered}; "
                f"{', '.join(imputed_members)} imputed, not measured."
            )
        elif imputed_members:
            text = f"{entry.name} could not be determined: {', '.join(imputed_members)} imputed, not measured."
        else:
            template = entry.genotypes.get(
                "unresolved",
                "{name} could not be determined: {missing} {not_covered}.",
            )
            text = fill(template, words, name=entry.name, missing=", ".join(missing))
        return PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype=None,
            interpretation=text,
            status=PanelStatus.UNRESOLVED,
            citation=entry.citation,
            **_story_fields(entry),
        )

    key = "+".join(parts)
    # Also try GT-joined form (0/0+0/1) for maps that used that convention.
    gt_key = "+".join(by_id[mid].genotype or "" for mid in entry.members)
    matched_text = entry.genotypes.get(key) or entry.genotypes.get(gt_key)
    if matched_text:
        text = fill(matched_text, words, name=entry.name)
    else:
        text = f"{entry.name}: combination {key} has no catalogue interpretation."
    return PanelFinding(
        id=entry.id,
        name=entry.name,
        gene=entry.gene,
        category=entry.category,
        tier=entry.tier,
        genotype=key,
        interpretation=text,
        for_you=_for_you_line(entry, key, words) or _for_you_line(entry, gt_key, words),
        status=PanelStatus.MEASURED,
        citation=entry.citation,
        **_story_fields(entry),
    )


def score(
    sample_vcf: Path,
    *,
    imputed_vcf: Path | None = None,
    inferred_sex: str | None = None,
    gnomad_table: Path | None = None,
    settings: Settings | None = None,
    source_kind: SourceKind | None = None,
) -> list[PanelFinding]:
    """Score every catalogue entry against `sample_vcf`."""
    entries = validate()
    measured_index = _index_sites(sample_vcf)
    min_dr2 = settings.min_dr2 if settings is not None else DEFAULT_MIN_DR2
    imputed_index, below_floor = ({}, {})
    if imputed_vcf is not None:
        imputed_index, below_floor = _index_imputed_sites(imputed_vcf, min_dr2)
    index = _merge_indexes(measured_index, imputed_index)
    gnomad = None
    table = gnomad_table
    if table is None and settings is not None:
        table = settings.gnomad_af_table
    if table is not None and table.exists():
        gnomad = GnomadAF(table)

    snps = [e for e in entries if not e.is_composite]
    composites = [e for e in entries if e.is_composite]
    by_id: dict[str, PanelFinding] = {}
    findings: list[PanelFinding] = []

    try:
        for entry in snps:
            finding = _score_snp(
                entry,
                index,
                inferred_sex=inferred_sex,
                gnomad=gnomad,
                below_floor=below_floor,
                min_dr2=min_dr2,
                source_kind=source_kind,
            )
            by_id[entry.id] = finding
            findings.append(finding)
        members = {e.id: e for e in snps}
        for entry in composites:
            finding = _score_composite(
                entry, by_id, members, index, source_kind=source_kind
            )
            findings.append(finding)
    finally:
        if gnomad is not None:
            close = getattr(gnomad, "close", None)
            if close is not None:
                close()
            else:
                tabix = getattr(gnomad, "_tabix", None)
                if tabix is not None:
                    tabix.close()

    measured = sum(1 for f in findings if f.status is PanelStatus.MEASURED)
    logger.info(
        "Panel: %d catalogue entries, %d measured, %d imputed, %d not on chip (%d of them imputed below DR2 %.2f), %d unresolved, %d artifacts",
        len(findings),
        measured,
        sum(1 for f in findings if f.status is PanelStatus.IMPUTED),
        sum(1 for f in findings if f.status is PanelStatus.NOT_ON_CHIP),
        sum(
            1
            for f in findings
            if f.status is PanelStatus.NOT_ON_CHIP and "imputed" in f.interpretation
        ),
        min_dr2,
        sum(1 for f in findings if f.status is PanelStatus.UNRESOLVED),
        sum(1 for f in findings if f.status is PanelStatus.ARTIFACT),
    )
    return findings

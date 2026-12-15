"""Answer "what does my data say at this rsID" between full runs (issue #70).

Reads only what a finished run left in `results/<sample>/` plus the reference
data already on disk. No pipeline stage runs, nothing is fetched. Every source
that could not be consulted says so in the output, in the same words each
time, so an absent line is never mistaken for a negative result.

Provenance is the first thing printed for each rsID and it is one of exactly
four states:

  assayed          the array read this site (`genotyped.grch38.vcf.gz`)
  imputed          Beagle inferred it (`imputed.grch38.vcf.gz`, IMP flag), with
                   the DR2 shown beside it
  not observed     the position is known but neither file has a genotype at
                   it -- the honest answer, and it is never treated as
                   reference
  unknown position no local source (array, catalogue, PharmCAT match data)
                   knows where this rsID sits, so nothing about it can be
                   looked up here at all

Positions come from three offline sources, tried in order: the array VCF
(rsIDs are its ID column), the panel catalogue (GRCh38 coordinates), and
PharmCAT's match JSON (rsID per defining position). The imputed VCF cannot be
searched by rsID -- Beagle writes `chr:pos:ref:alt` IDs -- which is why a
position must be resolved before an imputed genotype can be found.

pysam is imported lazily so this module, like `results`, can be imported
without it; the VCF reads themselves need it, so on Windows `lookup` runs in
the container like every other stage.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from . import catalogue as catalogue_mod
from . import results as results_mod
from .config import Settings
from .models import AnalysisResult, PanelFinding, PgxFinding

logger = logging.getLogger(__name__)

NOT_ASSAYED_NOT_IMPUTED = "not observed: not on this array and not imputed"
POSITION_UNKNOWN = (
    "unknown position: no local source (array, catalogue, PharmCAT) knows where "
    "this rsID sits, so nothing about it can be looked up here"
)


@dataclass
class ClinVarHit:
    variation_id: str
    significance: str
    stars: int
    gene: str | None
    conditions: list[str]
    alt: str
    carried: bool | None  # None when no genotype is known to compare against
    inheritance: str = ""
    inheritance_source: str = ""


@dataclass
class PgxContext:
    gene: str
    pharmcat_call: str | None  # PharmCAT's own vcfCall, or None if missing
    finding: PgxFinding | None  # what this run said about the gene


@dataclass
class Lookup:
    rsid: str
    chrom: str | None = None
    pos: int | None = None
    position_source: str | None = None
    provenance: str = POSITION_UNKNOWN
    genotype: str | None = None  # allele letters, e.g. "C/T"
    dr2: float | None = None
    clinvar: list[ClinVarHit] | None = None  # None: ClinVar not consulted
    clinvar_note: str = ""
    pgx: PgxContext | None = None
    catalogue: catalogue_mod.CatalogueEntry | None = None
    panel: PanelFinding | None = None
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Position and genotype sources
# --------------------------------------------------------------------------- #


def _alleles(ref: str, alts: tuple[str, ...] | None, gt) -> str | None:
    """'0/1' with REF=C ALT=T -> 'C/T'. None for a no-call."""
    if gt is None or all(a is None for a in gt):
        return None
    letters = [ref, *(alts or ())]
    out = []
    for a in gt:
        if a is None:
            out.append(".")
        else:
            out.append(letters[a] if a < len(letters) else "?")
    return "/".join(out)


def _scan_genotyped(vcf_path: Path, wanted: set[str]) -> dict[str, dict]:
    """One walk of the array VCF for every wanted rsID (ID column)."""
    import pysam

    found: dict[str, dict] = {}
    with pysam.VariantFile(str(vcf_path)) as vcf:
        sample = vcf.header.samples[0]
        for rec in vcf:
            if rec.id not in wanted or rec.id in found:
                continue
            gt = rec.samples[sample].get("GT")
            found[rec.id] = {
                "chrom": rec.chrom,
                "pos": rec.pos,
                "genotype": _alleles(rec.ref, rec.alts, gt),
            }
            if len(found) == len(wanted):
                break
    return found


def _pharmcat_positions(
    pharmcat_dir: Path,
) -> dict[str, tuple[str, int, str, str | None]]:
    """rsID -> (chrom, pos, gene, PharmCAT vcfCall or None if missing).

    Defensive like `pgx.read_match_coverage`: anything malformed yields fewer
    entries, never an exception. `variantsOfInterest` is skipped for the same
    reason it is there -- those positions define no allele.
    """
    from .pgx import find_match_json

    out: dict[str, tuple[str, int, str, str | None]] = {}
    path = find_match_json(pharmcat_dir) if pharmcat_dir.exists() else None
    if path is None:
        return out
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return out
    for call in (data.get("results") if isinstance(data, dict) else None) or []:
        if not isinstance(call, dict) or not call.get("gene"):
            continue
        gene = call["gene"]
        chrom = call.get("chromosome")
        for v in call.get("variants") or []:
            if (
                isinstance(v, dict)
                and isinstance(v.get("rsid"), str)
                and v.get("position")
            ):
                vc = v.get("vcfCall")
                out.setdefault(
                    v["rsid"],
                    (
                        str(chrom),
                        int(v["position"]),
                        gene,
                        None if vc in (None, "", ".") else vc,
                    ),
                )
        md = call.get("matchData")
        for m in (md.get("missingPositions") if isinstance(md, dict) else None) or []:
            if (
                isinstance(m, dict)
                and isinstance(m.get("rsid"), str)
                and m.get("position")
            ):
                out.setdefault(
                    m["rsid"],
                    (str(m.get("chromosome") or chrom), int(m["position"]), gene, None),
                )
    return out


def fetch_at(vcf_path: Path, chrom: str, pos: int):
    """Yield records at exactly (chrom, pos), reconciling 'chr1' vs '1'."""
    import pysam

    with pysam.VariantFile(str(vcf_path)) as vcf:
        available = set(vcf.header.contigs)
        bare = chrom.removeprefix("chr")
        contig = next((c for c in (chrom, bare, f"chr{bare}") if c in available), None)
        if contig is None:
            return
        for rec in vcf.fetch(contig, pos - 1, pos):
            if rec.pos == pos:
                yield rec


def _imputed_genotype(
    vcf_path: Path, chrom: str, pos: int
) -> tuple[str | None, float | None, bool] | None:
    """(genotype letters, DR2, was_imputed) at the position, or None if absent."""
    from .vcfio import info_float, info_get

    for rec in fetch_at(vcf_path, chrom, pos):
        sample = rec.samples[0]
        gt = sample.get("GT")
        return (
            _alleles(rec.ref, rec.alts, gt),
            info_float(rec, "DR2"),
            bool(info_get(rec, "IMP", False)),
        )
    return None


def _clinvar_hits(
    vcf_path: Path, chrom: str, pos: int, genotype: str | None
) -> list[ClinVarHit]:
    from . import inheritance
    from .clinvar import _parse_conditions, _parse_gene, review_status_to_stars
    from .vcfio import info_str

    carried_alleles = set(genotype.split("/")) if genotype else None
    hits: list[ClinVarHit] = []
    for cv in fetch_at(vcf_path, chrom, pos):
        if not cv.alts:
            continue
        for alt in cv.alts:
            gene = _parse_gene(info_str(cv, "GENEINFO"))
            if gene:
                inh = inheritance.lookup(gene)
                inh_plain = inh.plain
                inh_src = inh.source
            else:
                inh_plain = "not recorded"
                inh_src = ""
            hits.append(
                ClinVarHit(
                    variation_id=str(cv.id),
                    significance=(info_str(cv, "CLNSIG") or "unknown").replace(
                        "_", " "
                    ),
                    stars=review_status_to_stars(info_str(cv, "CLNREVSTAT")),
                    gene=gene,
                    conditions=_parse_conditions(info_str(cv, "CLNDN")),
                    alt=alt,
                    carried=(alt in carried_alleles)
                    if carried_alleles is not None
                    else None,
                    inheritance=inh_plain,
                    inheritance_source=inh_src,
                )
            )
    return hits


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def lookup(
    rsids: list[str],
    sample_dir: Path,
    settings: Settings,
    result: AnalysisResult | None = None,
) -> list[Lookup]:
    """One `Lookup` per requested rsID, in the order asked."""
    if result is None:
        result = results_mod.load_result(sample_dir)
    wanted = {r.strip() for r in rsids if r.strip()}
    genotyped = sample_dir / "genotyped.grch38.vcf.gz"
    imputed = sample_dir / "imputed.grch38.vcf.gz"
    clinvar_vcf = settings.clinvar_vcf

    assayed = _scan_genotyped(genotyped, wanted) if genotyped.exists() else {}
    entries = {e.id: e for e in catalogue_mod.load()}
    panel_by_id = {p.id: p for p in result.panel}
    panel_by_rsid = {p.rsid: p for p in result.panel if p.rsid}
    pgx_by_gene = {g.gene: g for g in result.pgx}
    pharmcat = _pharmcat_positions(sample_dir / "pharmcat")

    out: list[Lookup] = []
    for rsid in [r.strip() for r in rsids if r.strip()]:
        item = Lookup(rsid=rsid)

        # 1. Position, and the assayed genotype if the array has it.
        if rsid in assayed:
            hit = assayed[rsid]
            item.chrom, item.pos = hit["chrom"], hit["pos"]
            item.position_source = "array"
            item.genotype = hit["genotype"]
        elif rsid in entries and (g := entries[rsid].grch38) is not None:
            item.chrom, item.pos = g.chrom, g.pos
            item.position_source = "catalogue"
        elif rsid in pharmcat:
            item.chrom, item.pos = pharmcat[rsid][0], pharmcat[rsid][1]
            item.position_source = "PharmCAT"

        # 2. Provenance: assayed / imputed / not observed / unknown position.
        if item.genotype is not None:
            item.provenance = "assayed"
        elif item.pos is not None and item.chrom is not None:
            imp = (
                _imputed_genotype(imputed, item.chrom, item.pos)
                if imputed.exists()
                else None
            )
            if imp is not None and imp[0] is not None:
                item.genotype, item.dr2, was_imputed = imp
                item.provenance = (
                    f"imputed (DR2={item.dr2:.2f})"
                    if was_imputed and item.dr2 is not None
                    else "imputed (DR2 not recorded)"
                    if was_imputed
                    else "assayed (carried through the imputed file)"
                )
            elif rsid in assayed:
                item.provenance = "assayed but no call: the array read this site and returned no genotype"
            else:
                item.provenance = NOT_ASSAYED_NOT_IMPUTED
                if not imputed.exists():
                    item.notes.append("imputation has not been run for this sample")
        else:
            item.provenance = POSITION_UNKNOWN

        # 3. ClinVar, only where a position is known.
        if item.pos is not None and item.chrom is not None:
            if clinvar_vcf.exists():
                item.clinvar = _clinvar_hits(
                    clinvar_vcf, item.chrom, item.pos, item.genotype
                )
            else:
                item.clinvar_note = f"ClinVar not consulted: {clinvar_vcf} is missing"

        # 4. PharmCAT context.
        if rsid in pharmcat:
            _, _, gene, call = pharmcat[rsid]
            item.pgx = PgxContext(
                gene=gene, pharmcat_call=call, finding=pgx_by_gene.get(gene)
            )

        # 5. Catalogue entry and this run's panel finding.
        item.catalogue = entries.get(rsid)
        item.panel = panel_by_id.get(rsid) or panel_by_rsid.get(rsid)

        # 6. Mitochondrial sample QC (issue #229). One note, on MT rsIDs only,
        # when this sample's MT reads were flagged noisy against their
        # haplogroup — the same sentence the findings carry.
        if results_mod.is_mt_chrom(item.chrom):
            mt_reason = results_mod.mt_noisy_artifact_reason(result.haplogroups)
            if mt_reason:
                item.notes.append(mt_reason)

        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# Rendering: plain text, one block per rsID
# --------------------------------------------------------------------------- #


def format_lookup(item: Lookup) -> str:
    lines = [item.rsid]
    where = (
        f"chr{item.chrom.removeprefix('chr')}:{item.pos:,} (GRCh38, position from {item.position_source})"
        if item.pos is not None and item.chrom is not None
        else "position unknown locally"
    )
    lines.append(f"  position:   {where}")
    geno = item.genotype if item.genotype is not None else "—"
    lines.append(f"  genotype:   {geno}  [{item.provenance}]")
    for note in item.notes:
        lines.append(f"              note: {note}")

    if item.clinvar is None:
        lines.append(
            f"  ClinVar:    {item.clinvar_note or 'not looked up (position unknown)'}"
        )
    elif not item.clinvar:
        lines.append("  ClinVar:    no record at this position")
    else:
        for h in item.clinvar:
            carried = (
                "carried"
                if h.carried
                else "not carried"
                if h.carried is False
                else "genotype unknown, cannot say if carried"
            )
            cond = ", ".join(h.conditions[:3]) or "—"
            gene = f" {h.gene}" if h.gene else ""
            lines.append(
                f"  ClinVar:    {h.significance} ({h.stars}★){gene}, ALT {h.alt} {carried} — {cond} — inheritance: {h.inheritance} [ClinVar {h.variation_id}]"
            )

    if item.pgx is not None:
        p = item.pgx
        call = (
            f"PharmCAT saw {p.pharmcat_call}"
            if p.pharmcat_call
            else "PharmCAT needed this position and it was missing"
        )
        if p.finding is None:
            gene_line = f"{p.gene}: no result for this gene in this run"
        elif p.finding.uncallable_reason:
            gene_line = f"{p.gene}: refused — {p.finding.uncallable_reason}"
        else:
            gene_line = f"{p.gene}: {p.finding.diplotype or '?'} {p.finding.phenotype or ''}".rstrip()
        lines.append(f"  PGx:        {call}; {gene_line}")
    else:
        lines.append(
            "  PGx:        not a PharmCAT defining position for any gene in this run"
        )

    if item.catalogue is not None:
        e = item.catalogue
        gene = f" ({e.gene})" if e.gene else ""
        lines.append(f"  catalogue:  {e.name}{gene}, {e.tier} tier, {e.category.value}")
        if item.panel is not None:
            lines.append(
                f"  panel:      {item.panel.status.value}"
                + (
                    f" — {item.panel.interpretation}"
                    if item.panel.interpretation
                    else ""
                )
            )
        else:
            lines.append(
                "  panel:      not scored in this run (panel stage not run, or entry unresolved)"
            )
    else:
        lines.append("  catalogue:  not in the panel catalogue")
    return "\n".join(lines)


def format_all(items: list[Lookup]) -> str:
    return "\n\n".join(format_lookup(i) for i in items)

#!/usr/bin/env python3
"""Check whether an imputed (or genotyped) VCF covers the three PGx gap variants.

Reports coverage and quality for the three pharmacogenomic gap variants named in
issue #66 and docs/history/roadmap-2026-08.md: rs1800460 and rs1142345 (TPMT *3B/*3C) and rs75017182
(DPYD HapB3).

Usage:
    uv run python scripts/check_pgx_gap_coverage.py <path_to_vcf>

For each variant the script reports:
- rsID, gene, allele label
- GRCh38 expected coordinate
- whether a matching record is present
- how it matched (ID column or GRCh38 coordinate)
- whether Beagle flagged it IMP (imputed) or it was measured
- DR2 (dosage r-squared)
- whether DR2 clears settings.min_dr2 (applied to IMP records only)

Privacy rule (#52):
The output is aggregate-only by construction. Sample columns (GT, DS, GP) and
genotypes are never read, and REF/ALT alleles are never printed (ALT='.' on a
measured VCF indicates a homozygous reference call). Output is safe to quote
in issues.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pysam  # noqa: E402

from gene_analyser.config import Settings  # noqa: E402
from gene_analyser.vcfio import info_float, info_get  # noqa: E402


@dataclass(frozen=True)
class GapVariant:
    """One pharmacogenomic variant this pipeline is known to miss."""

    rsid: str
    gene: str
    allele: str  # display label, e.g. "*3B"
    chroms: tuple[
        str, ...
    ]  # both contig conventions; the conformed VCF
    # inherits the panel's naming, not the sample's
    pos: int  # GRCh38 / hg38, 1-based
    ref: str  # genome orientation, not transcript orientation
    alt: str


# GRCh38 coordinates. Sources, checked 2026-08-15:
#
# rs1800460  TPMT *3B, NM_000367.5:c.460G>A (p.Ala154Thr). TPMT is on the
#            minus strand, so the genomic change is C>T.
#            NC_000006.12:g.18138997C>T -- ClinVar RCV000013561, ClinPGx
#            rs1800460, and PharmCAT's own positions VCF
#            (`chr6 18138997 rs1800460 C T`).
# rs1142345  TPMT *3C, NM_000367.5:c.719A>G (p.Tyr240Cys). Minus strand, so
#            genomic T>C. NC_000006.12:g.18130687T>C -- ClinPGx rs1142345 and
#            PharmCAT positions (`chr6 18130687 rs1142345 T C,G`; the G is
#            TPMT *41 at the same site, which is why the allele check below
#            accepts a multi-allelic ALT list).
# rs75017182 DPYD HapB3, NM_000110.4:c.1129-5923C>G, deep intronic. DPYD is on
#            the minus strand, so genomic G>C.
#            NC_000001.11:g.97579893G>C -- PharmCAT positions
#            (`chr1 97579893 rs75017182 G C`), consistent with the DPYD*2A
#            anchor rs3918290 at chr1:97450058 in the same file.
#
# All three were cross-checked against a second source; do not "fix" one to
# match a single database without checking the variant *name*, per the
# catalogue lesson in CLAUDE.md ("a coordinate is not the thing to trust").
GAP_VARIANTS: tuple[GapVariant, ...] = (
    GapVariant("rs1800460", "TPMT", "*3B", ("6", "chr6"), 18_138_997, "C", "T"),
    GapVariant("rs1142345", "TPMT", "*3C", ("6", "chr6"), 18_130_687, "T", "C"),
    GapVariant("rs75017182", "DPYD", "HapB3", ("1", "chr1"), 97_579_893, "G", "C"),
)


# Modelled on pgx.lookup_tag_in_vcf, but do NOT import or extend TagSite/measured_tag:
# TagSite/measured_tag exist to support a tagged clinical call (they skip IMP records
# and read genotypes). This script wants the opposite: imputed records are the whole point,
# and it must NEVER read a genotype or sample column. Keeping them separate is deliberate.
@dataclass(frozen=True)
class GapResult:
    variant: GapVariant
    matched_by: str | None  # "id" | "position" | None
    dr2: float | None
    imputed: bool | None  # None when absent
    records_at_site: int  # how many records the fetch returned
    note: str  # "" unless something needs saying


def _has_rsid(rec: pysam.VariantRecord, rsid: str) -> bool:
    if not rec.id:
        return False
    return rec.id == rsid or rsid in rec.id.split(";")


def check_vcf(
    path: Path, variants: tuple[GapVariant, ...] = GAP_VARIANTS
) -> list[GapResult]:
    """Inspect a VCF for coverage and quality of the gap variants."""
    results: list[GapResult] = []
    with pysam.VariantFile(str(path)) as vcf:
        for variant in variants:
            contigs = [c for c in variant.chroms if c in vcf.header.contigs]
            if not contigs:
                results.append(
                    GapResult(
                        variant=variant,
                        matched_by=None,
                        dr2=None,
                        imputed=None,
                        records_at_site=0,
                        note="contig absent from header",
                    )
                )
                continue

            records: list[pysam.VariantRecord] = []
            for chrom in contigs:
                try:
                    for rec in vcf.fetch(chrom, variant.pos - 1, variant.pos):
                        if rec.pos == variant.pos:
                            records.append(rec)
                except ValueError:
                    # Degradation for unindexed files or missing index contigs
                    pass

            if not records:
                results.append(
                    GapResult(
                        variant=variant,
                        matched_by=None,
                        dr2=None,
                        imputed=None,
                        records_at_site=0,
                        note="",
                    )
                )
                continue

            # Classify in priority order:
            # 1. Match by ID column
            id_match = next((r for r in records if _has_rsid(r, variant.rsid)), None)
            if id_match is not None:
                dr2 = info_float(id_match, "DR2")
                imputed = bool(info_get(id_match, "IMP", False))
                results.append(
                    GapResult(
                        variant=variant,
                        matched_by="id",
                        dr2=dr2,
                        imputed=imputed,
                        records_at_site=len(records),
                        note="",
                    )
                )
                continue

            # 2. Match by position and alleles
            # Check exact ALT match first
            pos_match = None
            pos_note = ""
            for r in records:
                if r.ref.upper() == variant.ref.upper():
                    alts: list[str] = []
                    if r.alts:
                        for a in r.alts:
                            if a and a != ".":
                                alts.extend(
                                    sub_a.strip().upper()
                                    for sub_a in a.split(",")
                                    if sub_a.strip() and sub_a.strip() != "."
                                )
                    if variant.alt.upper() in alts:
                        pos_match = r
                        pos_note = ""
                        break

            # If no ALT match, check for hom-ref record (ALT='.')
            if pos_match is None:
                for r in records:
                    if r.ref.upper() == variant.ref.upper():
                        alts = []
                        if r.alts:
                            for a in r.alts:
                                if a and a != ".":
                                    alts.extend(
                                        sub_a.strip().upper()
                                        for sub_a in a.split(",")
                                        if sub_a.strip() and sub_a.strip() != "."
                                    )
                        if not alts:
                            pos_match = r
                            pos_note = "allele check limited to REF"
                            break

            if pos_match is not None:
                dr2 = info_float(pos_match, "DR2")
                imputed = bool(info_get(pos_match, "IMP", False))
                results.append(
                    GapResult(
                        variant=variant,
                        matched_by="position",
                        dr2=dr2,
                        imputed=imputed,
                        records_at_site=len(records),
                        note=pos_note,
                    )
                )
                continue

            # 3. Records present at coordinate but none agreed
            results.append(
                GapResult(
                    variant=variant,
                    matched_by=None,
                    dr2=None,
                    imputed=None,
                    records_at_site=len(records),
                    note="a different variant sits at this coordinate",
                )
            )

    return results


def clears_floor(result: GapResult, min_dr2: float) -> bool | None:
    """Decide whether an imputed result clears the minimum DR2 floor.

    Returns None if the variant is absent, measured, or imputed without DR2.
    Returns bool (result.dr2 >= min_dr2) only for imputed records with a DR2.
    """
    if result.matched_by is None or not result.imputed or result.dr2 is None:
        return None
    return result.dr2 >= min_dr2


def format_report(
    results: list[GapResult],
    min_dr2: float | None = None,
    filename: str | None = None,
) -> str:
    """Render an aggregate-only ASCII summary table of the gap variant check."""
    if min_dr2 is None:
        min_dr2 = Settings().min_dr2

    if filename:
        title = f"Pharmacogenomic gap variants in {filename}"
    else:
        title = "Pharmacogenomic gap variants"

    floor_line = f"DR2 floor: {min_dr2:.2f} (settings.min_dr2, applied to IMP-flagged sites only)"

    headers = [
        "rsID",
        "Gene",
        "Allele",
        "GRCh38 (expected)",
        "Present",
        "Matched by",
        "Source",
        "DR2",
        "Clears floor",
    ]

    header_row = (
        f"{headers[0]:<12} {headers[1]:<5} {headers[2]:<7} {headers[3]:<18} "
        f"{headers[4]:<8} {headers[5]:<11} {headers[6]:<9} {headers[7]:<6} {headers[8]}"
    )

    rows: list[str] = []
    for r in results:
        rsid = r.variant.rsid
        gene = r.variant.gene
        allele = r.variant.allele
        canonical_chrom = r.variant.chroms[0].removeprefix("chr")
        expected_coord = f"chr{canonical_chrom}:{r.variant.pos}"

        if r.matched_by is None:
            present = "no"
            matched_by = "-"
            source = "-"
            dr2_str = "-"
            clears = "-"
        else:
            present = "yes"
            matched_by = "ID" if r.matched_by == "id" else r.matched_by
            if r.imputed is True:
                source = "imputed"
                dr2_str = f"{r.dr2:.2f}" if r.dr2 is not None else "-"
                floor_verdict = clears_floor(r, min_dr2)
                if floor_verdict is True:
                    clears = "yes"
                elif floor_verdict is False:
                    clears = "no"
                else:
                    clears = "-"
            else:
                source = "measured"
                dr2_str = f"{r.dr2:.2f}" if r.dr2 is not None else "-"
                clears = "n/a (measured)"

        row_str = (
            f"{rsid:<12} {gene:<5} {allele:<7} {expected_coord:<18} "
            f"{present:<8} {matched_by:<11} {source:<9} {dr2_str:<6} {clears}"
        )
        rows.append(row_str)

    present_count = sum(1 for r in results if r.matched_by is not None)
    total_count = len(results)
    imp_above = sum(
        1
        for r in results
        if r.imputed is True and r.dr2 is not None and r.dr2 >= min_dr2
    )
    imp_below = sum(
        1
        for r in results
        if r.imputed is True and r.dr2 is not None and r.dr2 < min_dr2
    )
    imp_no_dr2 = sum(1 for r in results if r.imputed is True and r.dr2 is None)
    measured_count = sum(
        1 for r in results if r.matched_by is not None and r.imputed is False
    )

    summary_line = (
        f"{present_count} of {total_count} present. "
        f"Imputed: {imp_above} above the floor, {imp_below} below, {imp_no_dr2} with no DR2. "
        f"Measured: {measured_count}."
    )

    notes = [f"{r.variant.rsid}: {r.note}" for r in results if r.note]

    lines = [
        title,
        floor_line,
        "",
        header_row,
        *rows,
        "",
        summary_line,
    ]

    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"Note: {n}")

    lines.extend(
        [
            "",
            "Coverage and quality only. No genotype, dosage or sample field is read or",
            "printed, so this output is safe to quote.",
        ]
    )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "vcf",
        type=Path,
        help="Path to a VCF file (bgzipped and indexed)",
    )
    args = parser.parse_args(argv)

    if not args.vcf.exists():
        print(f"error: {args.vcf} does not exist", file=sys.stderr)
        return 2

    try:
        results = check_vcf(args.vcf)
    except Exception as err:
        print(f"error: failed to read {args.vcf}: {err}", file=sys.stderr)
        return 2

    report = format_report(results, Settings().min_dr2, filename=args.vcf.name)
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

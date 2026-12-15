#!/usr/bin/env python3
"""Check every catalogue rsID against the coordinates it really has.

The schema test gates the shape of an entry. Nothing gated whether the
coordinates belong to the rsID, and 91 of 210 checkable entries turned out
not to (issue #54). This is that check, so it can be re-run rather than
rediscovered.

    uv run scripts/verify_catalogue_coords.py
    uv run scripts/verify_catalogue_coords.py --vcf results/me/genotyped.grch38.vcf.gz

Three sources, all used when available:

* **ClinVar** (`data/clinvar/clinvar.grch38.vcf.gz`) — authoritative, offline,
  and written in the same allele convention the catalogue uses, so indels can
  be compared as well as SNVs. It only knows clinically submitted variants,
  which leaves most GWAS tags unchecked.
* **An ingested sample VCF** (`--vcf`) — the chip's own rsIDs after `ingest`
  remapped them to GRCh38, which covers the tags ClinVar does not. Vendor files
  write indels with their own anchoring and symbolic ALTs, so for anything that
  is not a plain SNV this source checks nothing and is skipped.
* **The GRCh38 reference** (`resources/fasta/GRCh38/`) — the base the genome
  actually carries at each position. It says nothing about which ALT is right,
  but it covers *every* entry, including the 88 rsIDs no other source knows.

Exits 1 if any entry is on the wrong chromosome or position, or if its REF is
not the reference base. A wrong position is scored against whatever else sits
at that coordinate. A wrong REF is not cosmetic either: `panel.py:_align`
inverts a swapped pair only when the site carries an ALT to compare, so at an
assayed hom-ref site a swapped entry clashes and comes back UNRESOLVED —
`rs1746048` and `rs10741657` did exactly that (#63).

An ALT disagreement is still only a warning. It means the two sources name
different alternate alleles at a site both agree on, which `_align` handles.

A sample VCF holds personal genotypes. This reads positions and rsIDs from it
and prints neither, but point it at a file you are allowed to read.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLINVAR = ROOT / "data" / "clinvar" / "clinvar.grch38.vcf.gz"
FASTA = ROOT / "resources" / "fasta" / "GRCh38"

COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _is_snv(ref: str, alt: str) -> bool:
    return len(ref) == 1 and len(alt) == 1 and not alt.startswith("<")


def missing_reference_coverage_message(ref_checked: int) -> str | None:
    """Return an error message if FASTA reference coverage is zero."""
    if ref_checked == 0:
        return (
            "error: GRCh38 FASTA covered 0 catalogue positions. Without reference "
            "coverage, GWAS-only tags have no source and coordinate verification "
            f"is incomplete. Mount or place FASTA files under {FASTA}."
        )
    return None


def _revcomp(seq: str) -> str:
    return seq.upper().translate(COMPLEMENT)[::-1]


def _reference_bases(wanted: dict[str, set[int]]) -> dict[tuple[str, int], str]:
    """(chrom, pos) -> the GRCh38 base, read straight out of the Ensembl FASTA.

    The files are plain gzip, one chromosome each, wrapped at a fixed width, so
    a base is at a computable offset in the decompressed stream. gzip cannot
    seek backwards without starting over, so positions are read in ascending
    order and each chromosome is decompressed once, as far as its last wanted
    position and no further.
    """
    found: dict[tuple[str, int], str] = {}
    for chrom in sorted(wanted):
        path = FASTA / f"Homo_sapiens.GRCh38.dna.chromosome.{chrom}.fa.gz"
        if not path.exists():
            continue
        with gzip.open(path, "rb") as fh:
            start = len(fh.readline())  # ">11 dna:chromosome ...\n"
            width = len(fh.readline().rstrip(b"\n"))
            if width <= 0:
                continue
            for pos in sorted(wanted[chrom]):
                index = pos - 1
                fh.seek(start + index + index // width)  # one newline per line
                base = fh.read(1).decode("ascii", "replace").upper()
                if not base:
                    raise SystemExit(
                        f"error: {chrom}:{pos} is past the end of {path.name}"
                    )
                if base not in {"A", "C", "G", "T", "N"}:
                    raise SystemExit(
                        f"error: {path.name} is not wrapped at {width} — read {base!r} "
                        f"where {chrom}:{pos} should be"
                    )
                found[(chrom, pos)] = base
    return found


def _compare_reference(entry, base: str) -> tuple[str, str] | None:
    """The entry's REF must be the base the genome carries at that position."""
    want = entry.grch38
    if not _is_snv(want.ref, want.alt):
        return None  # an indel's REF is a span; ClinVar is the source for those
    if want.ref.upper() == base:
        return None
    where = f"{entry.id} ({entry.gene}) is {want.ref}>{want.alt}"
    if want.alt.upper() == base:
        return "FAIL", f"{where}, but GRCh38 carries {base} — REF/ALT are swapped"
    if _revcomp(want.ref) == base:
        return (
            "FAIL",
            f"{where}, but GRCh38 carries {base} — written on the other strand",
        )
    if _revcomp(want.alt) == base:
        return "FAIL", f"{where}, but GRCh38 carries {base} — other strand and swapped"
    return (
        "FAIL",
        f"{where}, but GRCh38 carries {base} — neither allele is the reference",
    )


def _clinvar_index(
    wanted: set[str],
) -> dict[str, tuple[str, int, str, tuple[str, ...]]]:
    """rsID -> the first ClinVar record carrying it, merging every ALT at that site.

    ClinVar writes one record per allele, so a site with three submitted ALTs is
    three records sharing an rsID. Reading only the first one reports a "wrong
    allele" for any entry that names a different allele at the same position --
    which is how six correct CFTR, HBB, NOD2 and MC1R entries were first flagged
    as broken. Collect the ALTs across records instead.
    """
    import pysam

    want = {r.removeprefix("rs") for r in wanted}
    found: dict[str, tuple[str, int, str, tuple[str, ...]]] = {}
    with pysam.VariantFile(str(CLINVAR)) as vcf:
        for rec in vcf:
            rs = rec.info.get("RS")
            if rs is None or rec.alts is None:
                continue
            if isinstance(rs, tuple):
                rs = rs[0]
            key = str(rs)
            if key not in want:
                continue
            rid = f"rs{key}"
            prev = found.get(rid)
            if prev is None:
                found[rid] = (
                    rec.chrom.removeprefix("chr"),
                    rec.pos,
                    rec.ref,
                    tuple(rec.alts),
                )
            elif (prev[0], prev[1], prev[2]) == (
                rec.chrom.removeprefix("chr"),
                rec.pos,
                rec.ref,
            ):
                found[rid] = (prev[0], prev[1], prev[2], prev[3] + tuple(rec.alts))
    return found


def _clinvar_accessions(wanted: set[str]) -> dict[str, list[tuple[str, int, str, str]]]:
    """VariationID -> the records it names, so a cited VCV can be checked."""
    import pysam

    found: dict[str, list[tuple[str, int, str, str]]] = {}
    with pysam.VariantFile(str(CLINVAR)) as vcf:
        for rec in vcf:
            if rec.id not in wanted or rec.alts is None:
                continue
            rs = rec.info.get("RS")
            if isinstance(rs, tuple):
                rs = rs[0]
            found.setdefault(rec.id, []).append(
                (
                    rec.chrom.removeprefix("chr"),
                    rec.pos,
                    rec.ref,
                    f"rs{rs}" if rs else "-",
                )
            )
    return found


def _check_citations(entries) -> list[str]:
    """Every cited `VCV...` accession must name this entry's own variant.

    21 of the 23 accessions in the catalogue pointed at an unrelated variant --
    Factor V Leiden cited an accession that resolves into HFE (#54, #48). An
    accession is checked by resolving it in ClinVar and requiring it to sit at
    the entry's position or carry the entry's rsID.
    """
    cited: dict[str, list] = {}
    for entry in entries:
        for match in re.finditer(r"VCV0*(\d+)", entry.citation):
            cited.setdefault(match.group(1), []).append(entry)
    if not cited:
        return []

    resolved = _clinvar_accessions(set(cited))
    problems = []
    for vid, group in cited.items():
        records = resolved.get(vid)
        for entry in group:
            accession = f"VCV{int(vid):09d}"
            if not records:
                problems.append(
                    f"{entry.id} ({entry.gene}) cites {accession}, which is not in ClinVar"
                )
                continue
            if any(
                (chrom.upper() == entry.canonical_chrom and pos == entry.grch38.pos)
                or rs == entry.id
                for chrom, pos, _ref, rs in records
            ):
                continue
            chrom, pos, _ref, rs = records[0]
            problems.append(
                f"{entry.id} ({entry.gene}) cites {accession}, which is {rs} at {chrom}:{pos}"
            )
    return problems


def _vcf_index(
    path: Path, wanted: set[str]
) -> dict[str, tuple[str, int, str, tuple[str, ...]]]:
    import pysam

    found: dict[str, tuple[str, int, str, tuple[str, ...]]] = {}
    with pysam.VariantFile(str(path)) as vcf:
        for rec in vcf:
            if rec.id is None or rec.id not in wanted or rec.id in found:
                continue
            found[rec.id] = (
                rec.chrom.removeprefix("chr"),
                rec.pos,
                rec.ref,
                tuple(rec.alts or ()),
            )
    return found


def _compare(entry, truth, source: str) -> tuple[str, str] | None:
    """Return (severity, message) when the entry disagrees with the truth."""
    chrom, pos, ref, alts = truth
    want = entry.grch38
    where = f"{want.chrom}:{want.pos}"
    real = f"{chrom}:{pos}"

    if want.chrom.removeprefix("chr").upper() != chrom.upper():
        return "FAIL", f"{entry.id} ({entry.gene}) claims {where}, {source} says {real}"
    if want.pos != pos:
        return "FAIL", f"{entry.id} ({entry.gene}) claims {where}, {source} says {real}"

    # A site the sample carries hom-ref has no ALT to compare, and a symbolic
    # ALT (<DEL>) carries no sequence. Neither is a disagreement.
    usable = [a for a in alts if _is_snv(ref, a)]
    if not (_is_snv(want.ref, want.alt) and usable):
        return None
    if want.ref.upper() == ref.upper() and want.alt.upper() in {
        a.upper() for a in usable
    }:
        return None
    if want.alt.upper() == ref.upper() and want.ref.upper() in {
        a.upper() for a in usable
    }:
        return "WARN", f"{entry.id} ({entry.gene}) has REF/ALT swapped against {source}"
    shown = "/".join(usable)
    return (
        "WARN",
        f"{entry.id} ({entry.gene}) is {want.ref}>{want.alt}, {source} says {ref}>{shown}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vcf",
        type=Path,
        help="An ingested GRCh38 sample VCF, to check entries ClinVar does not carry.",
    )
    args = parser.parse_args()

    from gene_analyser.catalogue import validate

    entries = [e for e in validate() if e.grch38 is not None and e.id.startswith("rs")]
    ids = {e.id for e in entries}
    print(f"{len(entries)} rsID entries with coordinates")

    truths: list[tuple[str, dict[str, tuple[str, int, str, str]]]] = []
    if CLINVAR.exists():
        clinvar = _clinvar_index(ids)
        print(f"  ClinVar knows {len(clinvar)}")
        truths.append(("ClinVar", clinvar))
    else:
        print(f"  ClinVar not found at {CLINVAR}, skipping that source")

    if args.vcf:
        if not args.vcf.exists():
            print(f"error: {args.vcf} does not exist", file=sys.stderr)
            return 2
        sample = _vcf_index(args.vcf, ids)
        print(f"  {args.vcf.name} carries {len(sample)}")
        truths.append((args.vcf.name, sample))

    if not truths:
        print(
            "error: no source to check against. Fetch ClinVar or pass --vcf.",
            file=sys.stderr,
        )
        return 2

    fails: list[str] = []
    warns: list[str] = []
    checked: set[str] = set()
    for entry in entries:
        for source, index in truths:
            truth = index.get(entry.id)
            if truth is None:
                continue
            # A vendor file's indel anchoring is its own; only ClinVar can judge those.
            if source != "ClinVar" and not _is_snv(entry.grch38.ref, entry.grch38.alt):
                continue
            checked.add(entry.id)
            verdict = _compare(entry, truth, source)
            if verdict is None:
                continue
            severity, message = verdict
            (fails if severity == "FAIL" else warns).append(message)
            break  # one source disagreeing is enough; don't report it twice

    ref_problems: list[str] = []
    ref_checked = 0
    if FASTA.is_dir():
        positions: dict[str, set[int]] = {}
        for entry in entries:
            positions.setdefault(entry.canonical_chrom, set()).add(entry.grch38.pos)
        bases = _reference_bases(positions)
        for entry in entries:
            base = bases.get((entry.canonical_chrom, entry.grch38.pos))
            if base is None or base == "N":
                continue
            ref_checked += 1
            checked.add(entry.id)
            verdict = _compare_reference(entry, base)
            if verdict is not None:
                ref_problems.append(verdict[1])
        print(f"  GRCh38 reference covers {ref_checked}")
    else:
        print(f"  GRCh38 FASTA not found at {FASTA}, skipping that source")

    ref_coverage_error = missing_reference_coverage_message(ref_checked)
    if ref_coverage_error:
        print(f"\n{ref_coverage_error}", file=sys.stderr)

    unchecked = sorted(ids - checked)
    print(f"\nchecked {len(checked)}, no source for {len(unchecked)}")

    if warns:
        print(f"\n{len(warns)} ALT disagreements (cosmetic — _align handles these):")
        for w in sorted(warns):
            print(f"  {w}")

    if ref_problems:
        print(f"\n{len(ref_problems)} entries whose REF is not the reference base:")
        for problem in sorted(ref_problems):
            print(f"  {problem}")
        print("\nAt a hom-ref site _align has no ALT to compare, so these come back")
        print("UNRESOLVED and are never scored.")

    citation_problems = _check_citations(entries) if CLINVAR.exists() else []

    if fails:
        print(f"\n{len(fails)} wrong positions:")
        for f in sorted(fails):
            print(f"  {f}")
        print("\nA wrong position is scored as 'not on this chip', or against whatever")
        print("else sits at that coordinate.")

    if citation_problems:
        print(f"\n{len(citation_problems)} citations naming the wrong variant:")
        for problem in sorted(citation_problems):
            print(f"  {problem}")

    if fails or citation_problems or ref_problems or ref_coverage_error:
        print("\nFix the YAML in src/gene_analyser/catalogue/ (the source of truth),")
        print(
            "and record any curation notes in src/gene_analyser/catalogue/PROVENANCE.md."
        )
        return 1

    print(
        "\nevery position and REF matches, and every cited accession resolves to its entry"
    )
    if unchecked:
        print(f"still unverified, no source carries them: {', '.join(unchecked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate examples/demo-sample.txt, a fake 23andMe-format export.

    python scripts/make_demo_sample.py            # writes examples/demo-sample.txt
    python scripts/make_demo_sample.py --out /tmp/x.txt

The file is synthetic. It is not anyone's genome, it never touches data/ or
results/, and it needs no network. The same seed produces the same bytes every
time, which is what lets the file be committed and checked in the test suite.

Stdlib only, so this also runs with the plain `python` on the Windows host,
which has no project dependencies installed -- only the container does.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

# The hook (scripts/hooks/pre-commit) and the `snps` library both key off the
# very first line of the file, in opposite directions:
#
#   - The hook's demo exemption matches the *start* of line 1. Anything before
#     this marker means the committed file is refused.
#   - `snps.io.reader.Reader` decides the vendor by testing whether "23andMe"
#     appears anywhere in line 1. That is why "23andMe" is folded into the
#     same line, after the marker, rather than kept separate.
#
# Do not move the marker off the start of line 1, and do not drop "23andMe"
# from that same line -- both conditions are load-bearing and verified by
# tests/test_demo_sample.py and tests/test_scripts.py.
DEMO_MARKER = "# SYNTHETIC-DEMO-NOT-REAL-DATA"

SEED = 20260811

# Target background row count. The actual count comes out slightly higher
# because every chromosome (including MT) gets a minimum row floor -- see
# _rows_per_chromosome -- so treat this as "roughly how many", not an exact
# assertion.
BACKGROUND_SNPS = 5000

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "examples" / "demo-sample.txt"

# GRCh37 chromosome order and lengths (primary assembly, in bases). Public,
# well-known reference constants -- not derived from any DNA export. No Y
# chromosome: the demo is treated as female-typed, so X carries diploid
# genotypes and there is no Y row at all.
CHROMOSOMES: list[str] = [str(i) for i in range(1, 23)] + ["X", "MT"]

GRCH37_LENGTHS: dict[str, int] = {
    "1": 249_250_621,
    "2": 243_199_373,
    "3": 198_022_430,
    "4": 191_154_276,
    "5": 180_915_260,
    "6": 171_115_067,
    "7": 159_138_663,
    "8": 146_364_022,
    "9": 141_213_431,
    "10": 135_534_747,
    "11": 135_006_516,
    "12": 133_851_895,
    "13": 115_169_878,
    "14": 107_349_540,
    "15": 102_531_392,
    "16": 90_354_753,
    "17": 81_195_210,
    "18": 78_077_248,
    "19": 59_128_983,
    "20": 63_025_520,
    "21": 48_129_895,
    "22": 51_304_566,
    "X": 155_270_560,
    "MT": 16_569,
}

# Every chromosome gets at least this many background rows regardless of its
# proportional share of BACKGROUND_SNPS. Without a floor, MT (16,569 bases out
# of a ~2.9 Gb genome) would round down to zero rows and never exercise the
# haploid genotype path.
MIN_ROWS_PER_CHROMOSOME = 15

# Non-palindromic allele pairs only. conform.py refuses palindromic sites
# (A/T, C/G) because a single observed base cannot resolve which strand a
# panel read them on -- see CLAUDE.md's "conform.py is the highest-risk code".
# There is nothing to gain from filling the demo with sites the pipeline
# would just discard, so the generator never draws from A/T or C/G at all.
# Weighted towards transitions (A<->G, C<->T), which are commoner in real
# data than transversions.
ALLELE_PAIRS: list[tuple[str, str]] = [("A", "G"), ("C", "T"), ("A", "C"), ("G", "T")]
ALLELE_PAIR_WEIGHTS: list[int] = [3, 3, 1, 1]

# Fixed demonstration genotypes: GRCh37 plus-strand coordinates for
# well-known, publicly documented variant positions (not anyone's DNA). The
# demo's clinical and pharmacogenomic report sections depend on these being
# right, and nothing offline can check that -- the follow-up engineer running
# the pipeline is the check. If an expected finding does not appear in the
# report, suspect the coordinate here first.
#
# CYP2D6 is deliberately not seeded: pgx.STRUCTURALLY_UNCALLABLE refuses it by
# design regardless of genotype, and the demo should show that refusal rather
# than fake a diplotype the pipeline would never actually call.
SEEDED_ROWS: list[tuple[str, str, int, str]] = [
    # rsid, chrom, position (GRCh37), genotype
    ("rs4244285", "10", 96_541_616, "AA"),  # CYP2C19*2/*2 -- poor metaboliser
    ("rs12248560", "10", 96_521_657, "CC"),  # CYP2C19*17 absent
    # Factor V Leiden, heterozygous. The reference base here is C and the
    # Leiden allele is T, so "CT" -- an earlier "AG" asserted a genotype that
    # cannot exist at this site, and ingest duly wrote a two-alt call that
    # matched nothing. This row is deliberately kept even though it produces
    # no clinical finding: ClinVar classifies Leiden as drug_response
    # (record 642) and its aggregate germline record (226007) as
    # Conflicting_classifications_of_pathogenicity, so the demo shows a famous
    # variant matching a ClinVar record and still not clearing the pathogenic
    # gate.
    ("rs6025", "1", 169_519_049, "CT"),
    ("rs1800562", "6", 26_093_141, "AG"),  # HFE C282Y, heterozygous
    ("rs334", "11", 5_248_232, "AT"),  # HBB Glu6Val, heterozygous -- sickle cell trait
]

HEADER = (
    f"{DEMO_MARKER} -- synthetic file in the 23andMe export format, "
    "generated by scripts/make_demo_sample.py\n"
    "#\n"
    "# This file contains no real person's data. It is not a genome. A handful of\n"
    "# rows are fixed demonstration genotypes and the rest are drawn from a fixed\n"
    "# random seed, so two runs of the generator produce identical bytes.\n"
    "#\n"
    "# Do not use it for anything clinical, and do not treat any finding derived\n"
    "# from it as a result about anybody.\n"
    "#\n"
    "# Genotype calls are oriented to the plus strand of the reference human\n"
    "# assembly build 37.\n"
    "#\n"
    "# rsid\tchromosome\tposition\tgenotype\n"
)


def _rows_per_chromosome(total: int) -> dict[str, int]:
    """Allocate `total` rows across CHROMOSOMES, proportional to length, with
    a floor of MIN_ROWS_PER_CHROMOSOME so short chromosomes (MT above all)
    still get exercised.
    """
    genome_length = sum(GRCH37_LENGTHS.values())
    counts: dict[str, int] = {}
    for chrom in CHROMOSOMES:
        share = round(total * GRCH37_LENGTHS[chrom] / genome_length)
        counts[chrom] = max(MIN_ROWS_PER_CHROMOSOME, share)
    return counts


def _background_positions(rng: Random, length: int, count: int) -> list[int]:
    """`count` strictly ascending, unique positions inside [1, length].

    Each position is drawn from its own bucket of the chromosome, so buckets
    never overlap and the result is ascending by construction -- no dedup or
    sort-and-retry needed.
    """
    stride = max(length // (count + 2), 1)
    positions = []
    for i in range(count):
        bucket_start = (i + 1) * stride
        positions.append(bucket_start + rng.randint(1, stride))
    return positions


def build_rows() -> list[tuple[str, str, int, str]]:
    """Build the full (rsid, chrom, pos, genotype) row set: the fixed seeded
    rows plus deterministic background rows, sorted by chromosome then
    position.

    One `random.Random(SEED)` instance is used, consumed in a fixed order, so
    two calls to this function always produce the same rows in the same
    order.
    """
    rng = Random(SEED)

    seeded_positions: dict[str, set[int]] = {}
    for _, chrom, pos, _ in SEEDED_ROWS:
        seeded_positions.setdefault(chrom, set()).add(pos)

    counts = _rows_per_chromosome(BACKGROUND_SNPS)

    rows: list[tuple[str, str, int, str]] = list(SEEDED_ROWS)
    rsid_counter = 100_000_000

    for chrom in CHROMOSOMES:
        length = GRCH37_LENGTHS[chrom]
        taken = seeded_positions.get(chrom, set())
        positions = _background_positions(rng, length, counts[chrom])
        for pos in positions:
            # Vanishingly unlikely to collide with a seeded position, but
            # guard it anyway so (chrom, pos) always stays unique.
            while pos in taken:
                pos += 1
            taken.add(pos)

            allele_a, allele_b = rng.choices(
                ALLELE_PAIRS, weights=ALLELE_PAIR_WEIGHTS, k=1
            )[0]

            rsid_counter += 1
            rsid = f"rs{rsid_counter}"

            if chrom == "MT":
                # Haploid: one letter, one draw.
                genotype = rng.choice([allele_a, allele_b])
            else:
                # Diploid (autosomes and X -- the demo is female-typed, so X
                # is diploid too): ~60% homozygous major, 30% heterozygous,
                # 10% homozygous minor. Letters written sorted alphabetically
                # so the output is order-stable.
                roll = rng.random()
                if roll < 0.6:
                    pair = allele_a + allele_a
                elif roll < 0.9:
                    pair = "".join(sorted((allele_a, allele_b)))
                else:
                    pair = allele_b + allele_b
                genotype = pair

            rows.append((rsid, chrom, pos, genotype))

    order = {chrom: i for i, chrom in enumerate(CHROMOSOMES)}
    rows.sort(key=lambda row: (order[row[1]], row[2]))
    return rows


def render(rows: list[tuple[str, str, int, str]]) -> str:
    """Render the full file text: header plus tab-separated data rows, LF
    line endings, trailing newline, ASCII only.
    """
    lines = [HEADER]
    lines.extend(
        f"{rsid}\t{chrom}\t{pos}\t{genotype}\n" for rsid, chrom, pos, genotype in rows
    )
    return "".join(lines)


def write_demo_sample(path: Path) -> Path:
    """Write the generated demo export to `path` and return it.

    Uses `open(..., newline="\\n")` rather than `Path.write_text`, which on
    Windows would translate "\\n" to "\\r\\n" and break byte-stability between
    platforms.
    """
    text = render(build_rows())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args(argv)
    written = write_demo_sample(args.out)
    print(f"Wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

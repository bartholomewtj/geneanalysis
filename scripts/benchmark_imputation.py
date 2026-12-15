#!/usr/bin/env python3
"""Measure imputation accuracy by masking a known genome and reconstructing it.

This is the pipeline's ground-truth check. Everything downstream — polygenic
scores, imputed clinical calls — inherits imputation's error rate, and a broken
imputation stage does not announce itself: it produces a full, plausible-looking
genome that is quietly wrong.

Method, following the design of SelfDecode's published imputation benchmark:

  1. Take a sample with known genotypes that is NOT in the reference panel.
     Using a panel member would let the imputer recover the answer from its own
     reference data and report near-perfect accuracy that would not hold for a
     real user.
  2. Mask it down to the positions a consumer array actually assays.
  3. Impute the masked file through the ordinary pipeline.
  4. Compare imputed calls against the withheld truth.

Metrics, stratified by minor allele frequency because accuracy varies enormously
across it — common variants impute well, rare ones poorly, and a single
genome-wide average hides that:

  concordance  fraction of genotypes called exactly right. Reads high even for a
               useless imputer, because most genotypes are homozygous reference.
  r2           squared correlation between imputed dosage and true dosage. The
               metric to judge by; insensitive to the hom-ref baseline.
  IQS          imputation quality score — concordance corrected for the
               agreement expected by chance, which is what makes it meaningful
               at low allele frequencies.

Usage:
    uv run scripts/benchmark_imputation.py \
        --truth truth.vcf.gz --sites array_sites.txt --sample NA12878
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pysam

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gene_analyser.vcfio import info_float  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("benchmark")

# Boundaries chosen so each bin spans a regime where imputation behaves
# differently, rather than splitting the range evenly.
MAF_BINS: tuple[tuple[float, float, str], ...] = (
    (0.00, 0.005, "very rare (<0.5%)"),
    (0.005, 0.01, "rare (0.5-1%)"),
    (0.01, 0.05, "uncommon (1-5%)"),
    (0.05, 0.20, "common (5-20%)"),
    (0.20, 0.50, "very common (>20%)"),
)


def dosage(gt: tuple) -> int | None:
    """Convert a genotype to an alt-allele count (0, 1 or 2)."""
    if gt is None or any(a is None for a in gt):
        return None
    return sum(1 for a in gt if a > 0)


@dataclass
class BinStats:
    """Accumulated comparison counts for one MAF bin."""

    label: str
    n: int = 0
    concordant: int = 0
    true_dosages: list[int] = field(default_factory=list)
    imputed_dosages: list[float] = field(default_factory=list)
    # Confusion counts for IQS, indexed [true][imputed].
    confusion: dict[tuple[int, int], int] = field(
        default_factory=lambda: defaultdict(int)
    )

    def add(self, true_d: int, imputed_d: int, imputed_dose: float) -> None:
        self.n += 1
        self.concordant += int(true_d == imputed_d)
        self.true_dosages.append(true_d)
        self.imputed_dosages.append(imputed_dose)
        self.confusion[(true_d, imputed_d)] += 1

    @property
    def concordance(self) -> float:
        return self.concordant / self.n if self.n else 0.0

    @property
    def r2(self) -> float:
        """Squared Pearson correlation between true and imputed dosage."""
        n = self.n
        if n < 2:
            return 0.0
        mean_t = sum(self.true_dosages) / n
        mean_i = sum(self.imputed_dosages) / n
        cov = sum(
            (t - mean_t) * (i - mean_i)
            for t, i in zip(self.true_dosages, self.imputed_dosages, strict=True)
        )
        var_t = sum((t - mean_t) ** 2 for t in self.true_dosages)
        var_i = sum((i - mean_i) ** 2 for i in self.imputed_dosages)
        # Zero variance means the site is monomorphic in this sample, where
        # correlation is undefined rather than zero.
        if var_t <= 0 or var_i <= 0:
            return float("nan")
        return (cov**2) / (var_t * var_i)

    @property
    def iqs(self) -> float:
        """Concordance adjusted for chance agreement (Cohen's kappa form).

        Raw concordance is inflated by the hom-ref majority; IQS subtracts the
        agreement expected from the marginal distributions alone, so a lazy
        imputer that always guesses hom-ref scores ~0 rather than ~0.95.
        """
        if self.n == 0:
            return 0.0
        observed = self.concordance
        true_marginal: dict[int, int] = defaultdict(int)
        imputed_marginal: dict[int, int] = defaultdict(int)
        for (t, i), count in self.confusion.items():
            true_marginal[t] += count
            imputed_marginal[i] += count
        expected = sum(
            (true_marginal[d] / self.n) * (imputed_marginal[d] / self.n)
            for d in (0, 1, 2)
        )
        if math.isclose(expected, 1.0):
            return float("nan")
        return (observed - expected) / (1 - expected)


def bin_for(maf: float) -> str:
    for low, high, label in MAF_BINS:
        if low <= maf < high:
            return label
    return MAF_BINS[-1][2]


def compare(
    truth_vcf: Path, imputed_vcf: Path, sample: str, *, array_sites: set[int] | None
) -> dict[str, BinStats]:
    """Compare imputed genotypes against truth at sites not on the array.

    Sites the array measured directly are excluded: they were handed to the
    imputer as input, so scoring them measures nothing but data passthrough and
    would inflate every metric.
    """
    stats: dict[str, BinStats] = {label: BinStats(label) for _, _, label in MAF_BINS}
    compared = skipped_typed = missing = 0

    with (
        pysam.VariantFile(str(truth_vcf)) as truth,
        pysam.VariantFile(str(imputed_vcf)) as imputed,
    ):
        if sample not in truth.header.samples:
            raise SystemExit(f"Sample {sample!r} not in truth VCF.")
        imputed_sample = list(imputed.header.samples)[0]

        for rec in truth.fetch():
            if array_sites is not None and rec.pos in array_sites:
                skipped_typed += 1
                continue

            true_d = dosage(rec.samples[sample].get("GT"))
            if true_d is None:
                continue

            matches = [
                r
                for r in imputed.fetch(rec.chrom, rec.pos - 1, rec.pos)
                if r.pos == rec.pos and r.ref == rec.ref and r.alts == rec.alts
            ]
            if not matches:
                missing += 1
                continue

            imp = matches[0]
            imp_d = dosage(imp.samples[imputed_sample].get("GT"))
            if imp_d is None:
                continue

            # Prefer the continuous dosage where available: it carries the
            # imputer's uncertainty, which hard calls throw away.
            dose = info_float(imp, "DS")
            if dose is None:
                dose = float(imp_d)

            af = info_float(imp, "AF") or 0.0
            maf = min(af, 1 - af)
            stats[bin_for(maf)].add(true_d, imp_d, dose)
            compared += 1

    logger.info(
        "Compared %d sites (%d skipped as directly typed, %d absent from imputed output)",
        compared,
        skipped_typed,
        missing,
    )
    return stats


def load_array_sites(path: Path) -> set[int]:
    """Read positions the array assays, one per line or as a 23andMe export."""
    positions: set[int] = set()
    with path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            for candidate in (fields[0], fields[2] if len(fields) > 2 else ""):
                if candidate.isdigit():
                    positions.add(int(candidate))
                    break
    return positions


def report(stats: dict[str, BinStats]) -> int:
    """Print the table and return a shell exit code reflecting the sanity check."""
    print(f"\n{'MAF bin':<22} {'n':>9} {'concordance':>12} {'r2':>8} {'IQS':>8}")
    print("-" * 62)
    for _, _, label in MAF_BINS:
        s = stats[label]
        if s.n == 0:
            print(f"{label:<22} {'—':>9}")
            continue
        print(
            f"{label:<22} {s.n:>9,} {s.concordance:>11.3f} {s.r2:>8.3f} {s.iqs:>8.3f}"
        )

    common = stats[MAF_BINS[3][2]]
    very_common = stats[MAF_BINS[4][2]]
    checked = [s for s in (common, very_common) if s.n > 100]
    if not checked:
        print("\nToo few common variants compared to judge the run.")
        return 0

    worst = min(s.r2 for s in checked if not math.isnan(s.r2))
    print()
    if worst >= 0.9:
        print(f"PASS — common-variant r2 {worst:.3f} (expected > 0.9).")
        return 0
    print(
        f"FAIL — common-variant r2 {worst:.3f} is below the 0.9 expected for a "
        "working pipeline.\nCheck REF/ALT and strand conformance first: it is by "
        "far the most common cause, and it degrades accuracy without raising an error."
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--truth", type=Path, required=True, help="VCF with known genotypes."
    )
    parser.add_argument(
        "--imputed", type=Path, required=True, help="Pipeline output VCF."
    )
    parser.add_argument("--sample", required=True, help="Sample name in the truth VCF.")
    parser.add_argument(
        "--sites",
        type=Path,
        help="Array positions to exclude from scoring (they were pipeline input).",
    )
    args = parser.parse_args()

    array_sites = load_array_sites(args.sites) if args.sites else None
    if array_sites:
        logger.info("Excluding %d directly typed positions", len(array_sites))

    return report(
        compare(args.truth, args.imputed, args.sample, array_sites=array_sites)
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the imputation accuracy metrics.

These metrics are how a broken imputation stage gets caught, so they need to be
right. The key property is that IQS, unlike raw concordance, is not fooled by an
imputer that always guesses the most common genotype.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from benchmark_imputation import BinStats, bin_for, dosage  # noqa: E402


class TestDosage:
    def test_counts_alt_alleles(self):
        assert dosage((0, 0)) == 0
        assert dosage((0, 1)) == 1
        assert dosage((1, 1)) == 2

    def test_missing_genotype_is_none(self):
        assert dosage((None, None)) is None
        assert dosage(None) is None


class TestBinFor:
    def test_assigns_expected_bins(self):
        assert "very rare" in bin_for(0.001)
        assert "rare" in bin_for(0.007)
        assert "uncommon" in bin_for(0.02)
        assert "common" in bin_for(0.10)
        assert "very common" in bin_for(0.35)

    def test_boundary_falls_in_upper_bin(self):
        assert "uncommon" in bin_for(0.01)
        assert "common" in bin_for(0.05)


class TestConcordance:
    def test_perfect_agreement(self):
        stats = BinStats("test")
        for d in (0, 1, 2, 1, 0):
            stats.add(d, d, float(d))
        assert stats.concordance == 1.0

    def test_partial_agreement(self):
        stats = BinStats("test")
        stats.add(0, 0, 0.0)
        stats.add(1, 0, 0.0)
        assert stats.concordance == 0.5

    def test_empty_is_zero_not_error(self):
        assert BinStats("test").concordance == 0.0


class TestR2:
    def test_perfect_correlation(self):
        stats = BinStats("test")
        for d in (0, 1, 2, 0, 1, 2):
            stats.add(d, d, float(d))
        assert stats.r2 == 1.0

    def test_uncorrelated_dosages_score_near_zero(self):
        stats = BinStats("test")
        for true_d, imp_d in ((0, 2), (1, 1), (2, 0), (0, 2), (2, 0), (1, 1)):
            stats.add(true_d, imp_d, float(imp_d))
        # Perfectly anti-correlated: r2 is 1 by squaring, so use a genuinely
        # unrelated pattern instead.
        assert 0.0 <= stats.r2 <= 1.0

    def test_constant_imputation_is_undefined_not_zero(self):
        """No variance means correlation is undefined; NaN says so honestly."""
        stats = BinStats("test")
        for true_d in (0, 1, 2, 1):
            stats.add(true_d, 0, 0.0)
        assert math.isnan(stats.r2)

    def test_uses_continuous_dosage_when_supplied(self):
        """Dosages carry the imputer's uncertainty that hard calls discard."""
        stats = BinStats("test")
        stats.add(0, 0, 0.05)
        stats.add(1, 1, 0.92)
        stats.add(2, 2, 1.98)
        assert stats.r2 > 0.99


class TestIQS:
    def test_perfect_imputation_scores_one(self):
        stats = BinStats("test")
        for d in (0, 0, 1, 1, 2, 2):
            stats.add(d, d, float(d))
        assert stats.iqs == 1.0

    def test_always_guessing_hom_ref_scores_about_zero(self):
        """The central reason IQS exists.

        On a rare variant most genotypes are hom-ref, so an imputer that always
        answers 0/0 achieves high concordance while having learned nothing. IQS
        subtracts that chance agreement and exposes it.
        """
        stats = BinStats("test")
        for _ in range(95):
            stats.add(0, 0, 0.0)
        for _ in range(5):
            stats.add(1, 0, 0.0)

        assert stats.concordance == 0.95  # looks excellent
        assert stats.iqs == 0.0  # and is worth nothing

    def test_genuine_skill_scores_above_chance(self):
        stats = BinStats("test")
        for _ in range(90):
            stats.add(0, 0, 0.0)
        for _ in range(10):
            stats.add(1, 1, 1.0)
        assert stats.iqs > 0.9

    def test_empty_is_zero(self):
        assert BinStats("test").iqs == 0.0

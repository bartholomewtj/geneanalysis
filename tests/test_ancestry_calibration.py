"""Tests for the ancestry-coverage calibration metric logic (issue #8).

Everything here is synthetic and offline: no VCFs, no parquet, no just-prs, no
network, no `data/`. This is what makes `mask_indices`, `balanced_sample`,
`LevelStats` and `breakdown_level` trustworthy without running the (slow,
container-only) calibration sweep itself.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from calibrate_ancestry_coverage import (  # noqa: E402
    LevelStats,
    balanced_sample,
    breakdown_level,
    centroid_ratio,
    install_capturing_backend,
    knn_predict,
    level_rng,
    mask_indices,
    reference_row_index,
)

# Issue #61: the constructed reference geometry used throughout this file to
# demonstrate self-match bias. Row 0 is the sample's own reference point.
#
#   row  coordinate  label
#   0    [0.0]       EUR   <- the sample's own reference point
#   1    [1.0]       EUR
#   2    [2.0]       AFR
#   3    [3.0]       AFR
#   4    [9.0]       SAS
#
# Querying near [0.0] with k=3: self included, the 3 nearest are rows 0,1,2
# (EUR, EUR, AFR) -> EUR, the correct answer. Self excluded, the 3 nearest
# are rows 1,2,3 (EUR, AFR, AFR) -> AFR, the wrong answer. That is self-match
# inflation in miniature: the sample's own row displaces the marginal
# opposite-label neighbour.
SELF_MATCH_REF_PCS = [[0.0], [1.0], [2.0], [3.0], [9.0]]
SELF_MATCH_REF_LABELS = ["EUR", "EUR", "AFR", "AFR", "SAS"]
SELF_MATCH_QUERY = [0.05]


class TestInstallCapturingBackend:
    """`prs._ancestry_backend` is a zero-arg callable that `infer_ancestry`
    invokes on every call. The script once assigned the wrapper factory's
    *result* — a tuple — which crashed the first calibration run at the first
    inference with "'tuple' object is not callable"."""

    def test_installed_backend_is_the_seam_shape_and_captures(self, monkeypatch):
        from gene_analyser import prs

        def fake_infer(*args, **kwargs):
            return "raw-inference"

        # monkeypatch records the current backend and restores it afterwards,
        # so installing over it cannot leak into other tests.
        monkeypatch.setattr(
            prs, "_ancestry_backend", lambda: (fake_infer, "load", "read")
        )
        capture: dict = {}
        install_capturing_backend(capture)

        infer, load_model, read = prs._ancestry_backend()
        assert (load_model, read) == ("load", "read")
        assert infer() == "raw-inference"
        assert capture["last"] == "raw-inference"


class TestLevelRng:
    """`random.Random` accepts no tuple seed; building one from (seed, level)
    crashed the first real calibration run after the genotype extraction had
    already spent eight minutes. The helper exists so the seed construction is
    testable at all."""

    def test_constructs_a_usable_rng(self):
        assert 0 <= level_rng(1234, 0.4).random() < 1

    def test_deterministic_per_seed_and_level(self):
        assert level_rng(1234, 0.4).random() == level_rng(1234, 0.4).random()

    def test_levels_are_independent(self):
        assert level_rng(1234, 0.4).random() != level_rng(1234, 0.6).random()

    def test_seeds_are_independent(self):
        assert level_rng(1, 0.4).random() != level_rng(2, 0.4).random()


class TestMaskIndices:
    def test_returns_expected_count(self):
        assert len(mask_indices(1000, 0.3, random.Random(0))) == round(0.3 * 1000)

    def test_deterministic_for_same_seed(self):
        a = mask_indices(500, 0.4, random.Random(42))
        b = mask_indices(500, 0.4, random.Random(42))
        assert a == b

    def test_differs_for_different_seeds(self):
        a = mask_indices(500, 0.4, random.Random(1))
        b = mask_indices(500, 0.4, random.Random(2))
        assert a != b

    def test_zero_fraction_gives_none(self):
        assert mask_indices(100, 0.0, random.Random(0)) == []

    def test_full_fraction_gives_all(self):
        assert mask_indices(100, 1.0, random.Random(0)) == list(range(100))

    def test_indices_distinct_and_in_range(self):
        idx = mask_indices(200, 0.5, random.Random(7))
        assert len(idx) == len(set(idx))
        assert all(0 <= i < 200 for i in idx)
        assert idx == sorted(idx)

    def test_rejects_out_of_range_fraction(self):
        import pytest

        with pytest.raises(ValueError):
            mask_indices(100, 1.5, random.Random(0))


class TestBalancedSample:
    def _labels(self):
        labels = {}
        for i in range(50):
            labels[f"AFR{i}"] = "AFR"
        for i in range(10):
            labels[f"AMR{i}"] = "AMR"
        for i in range(50):
            labels[f"EUR{i}"] = "EUR"
        return labels

    def test_takes_per_group_when_group_is_large_enough(self):
        chosen = balanced_sample(self._labels(), per_group=20, rng=random.Random(0))
        afr = [c for c in chosen if c.startswith("AFR")]
        eur = [c for c in chosen if c.startswith("EUR")]
        assert len(afr) == 20
        assert len(eur) == 20

    def test_takes_all_of_a_small_group(self):
        chosen = balanced_sample(self._labels(), per_group=20, rng=random.Random(0))
        amr = [c for c in chosen if c.startswith("AMR")]
        assert len(amr) == 10

    def test_deterministic_for_seed(self):
        a = balanced_sample(self._labels(), per_group=5, rng=random.Random(3))
        b = balanced_sample(self._labels(), per_group=5, rng=random.Random(3))
        assert a == b


class TestKnnPredict:
    """Issue #61: `knn_predict` reproduces `just_prs.ancestry._knn_predict`
    in pure Python, so the harness can score a leave-one-out answer (the
    sample's own reference row excluded) beside the raw one."""

    def test_self_match_makes_raw_right_and_loo_wrong(self):
        """The headline case for the issue: raw recovery 1.0, leave-one-out 0.0."""
        included = knn_predict(
            SELF_MATCH_REF_PCS, SELF_MATCH_REF_LABELS, SELF_MATCH_QUERY, k=3
        )
        excluded = knn_predict(
            SELF_MATCH_REF_PCS,
            SELF_MATCH_REF_LABELS,
            SELF_MATCH_QUERY,
            k=3,
            exclude_index=0,
        )
        assert included[0] == "EUR"
        assert excluded[0] == "AFR"

    def test_confidence_is_share_of_k(self):
        _, confidence = knn_predict(
            SELF_MATCH_REF_PCS, SELF_MATCH_REF_LABELS, SELF_MATCH_QUERY, k=3
        )
        assert confidence == pytest.approx(2 / 3)

    def test_tie_breaks_alphabetically_like_just_prs(self):
        # k=2, one AFR neighbour and one EUR neighbour, equally close -> the
        # tie must resolve to AFR (alphabetically first), matching
        # np.unique + argmax in just_prs.ancestry._knn_predict.
        ref_pcs = [[0.0], [2.0]]
        ref_labels = ["EUR", "AFR"]
        label, _ = knn_predict(ref_pcs, ref_labels, [1.0], k=2)
        assert label == "AFR"

    def test_exclusion_removes_exactly_one_row(self):
        """Off-by-one guard: excluding row i must not shift other rows' labels.

        Every row has a distinct label. Excluding row 1 (EUR, at [1.0]) and
        querying at row 2's position ([2.0]) must return row 2's own label
        (AFR). An implementation that deletes row 1 from the coordinates but
        not from the labels list shifts every label after index 1 back by
        one -- row 2's coordinate would then pair with row 3's label (EAS),
        and the nearest neighbour returned would wrongly be row 2's
        coordinate mislabelled as EUR (row 1's label, now sitting at index 1
        again after the coordinate-only deletion).
        """
        ref_pcs = [[0.0], [1.0], [2.0], [3.0], [4.0]]
        ref_labels = ["SAS", "EUR", "AFR", "EAS", "AMR"]
        label, _ = knn_predict(ref_pcs, ref_labels, [2.0], k=1, exclude_index=1)
        assert label == "AFR"

    @pytest.mark.parametrize(
        "ref_pcs,ref_labels,query,k,exclude_index",
        [
            ([], [], [0.0], 3, None),
            ([[0.0]], ["EUR"], [], 1, None),
            ([[0.0]], ["EUR"], [0.0], 0, None),
            ([[0.0]], ["EUR"], [0.0], 1, 0),
            ([[0.0, 0.0]], ["EUR"], [0.0], 1, None),
        ],
    )
    def test_returns_none_rather_than_guessing(
        self, ref_pcs, ref_labels, query, k, exclude_index
    ):
        assert (
            knn_predict(ref_pcs, ref_labels, query, k, exclude_index=exclude_index)
            is None
        )

    def test_k_larger_than_available_rows_uses_all_of_them(self):
        ref_pcs = [[0.0], [1.0], [2.0]]
        ref_labels = ["EUR", "EUR", "AFR"]
        label, confidence = knn_predict(ref_pcs, ref_labels, [0.0], k=20)
        assert label == "EUR"
        assert confidence == pytest.approx(2 / 3)

    def test_ranking_matches_a_hand_computed_ordering(self):
        # 2-D case: distances from (0, 0) are 1, sqrt(8)~2.83, sqrt(18)~4.24 --
        # the two nearest are rows 0 and 1, both EUR.
        ref_pcs = [[1.0, 0.0], [2.0, 2.0], [3.0, 3.0]]
        ref_labels = ["EUR", "EUR", "AFR"]
        label, confidence = knn_predict(ref_pcs, ref_labels, [0.0, 0.0], k=2)
        assert label == "EUR"
        assert confidence == pytest.approx(1.0)

    def test_mutation_ignoring_exclude_index_makes_this_fail(self):
        """Mutation-testing guard: an implementation that ignores
        `exclude_index` would return the self-included answer (EUR) for the
        excluded call too. Re-derive the leave-one-out answer independently
        (rows 1, 2, 3 -> EUR, AFR, AFR -> AFR) rather than trusting the
        function under test to grade itself.
        """
        expected_loo_neighbours = ["EUR", "AFR", "AFR"]
        expected_loo_label = "AFR"  # AFR appears twice, EUR once
        assert expected_loo_neighbours.count("AFR") > expected_loo_neighbours.count(
            "EUR"
        )

        label, _ = knn_predict(
            SELF_MATCH_REF_PCS,
            SELF_MATCH_REF_LABELS,
            SELF_MATCH_QUERY,
            k=3,
            exclude_index=0,
        )
        assert label == expected_loo_label
        # A broken implementation that ignores exclude_index returns the
        # self-included answer instead -- this is the assertion it fails.
        assert label != "EUR"


class TestReferenceRowIndex:
    def test_found_id_returns_its_position(self):
        assert reference_row_index(["HG001", "HG002", "HG003"], "HG002") == 1

    def test_missing_id_returns_none(self):
        assert reference_row_index(["HG001", "HG002"], "HG999") is None

    def test_duplicate_id_returns_first_position(self):
        # The reference frame is not expected to contain duplicates; if it
        # somehow did, the first match is returned rather than raising.
        assert reference_row_index(["HG001", "HG002", "HG001"], "HG001") == 0


class TestLevelStats:
    def test_perfect_recovery_scores_one(self):
        stats = LevelStats()
        for _ in range(10):
            stats.add("EUR", "EUR", 0.9, 1.0)
        assert stats.accuracy == 1.0

    def test_half_wrong_scores_half(self):
        stats = LevelStats()
        for _ in range(5):
            stats.add("EUR", "EUR", 0.9, 1.0)
        for _ in range(5):
            stats.add("EUR", "AFR", 0.9, 1.0)
        assert stats.accuracy == 0.5

    def test_accuracy_by_label_is_per_true_label(self):
        stats = LevelStats()
        stats.add("EUR", "EUR", 0.9, 1.0)
        stats.add("EUR", "AFR", 0.9, 1.0)
        stats.add("AFR", "AFR", 0.9, 1.0)
        by_label = stats.accuracy_by_label
        assert by_label["EUR"] == 0.5
        assert by_label["AFR"] == 1.0

    def test_empty_stats_do_not_raise(self):
        stats = LevelStats()
        assert stats.accuracy == 0.0
        assert stats.accuracy_by_label == {}
        assert stats.collapse_rate() == 0.0
        assert stats.mean_coverage == 0.0
        assert stats.mean_posterior == 0.0
        assert stats.mean_posterior_when_wrong == 0.0
        assert stats.mean_centroid_ratio is None
        assert stats.loo_n == 0
        assert stats.repro_accuracy == 0.0
        assert stats.loo_accuracy == 0.0
        assert stats.repro_agreement == 0.0
        assert stats.self_match_inflation == 0.0

    def test_collapse_case_encodes_the_real_failure(self):
        """Ten EUR truths all predicted AMR at posterior 1.0.

        This is the documented failure mode: a confident, unanimous, wrong
        answer. Accuracy must read 0, collapse into AMR must read 1, and the
        mean posterior must stay at 1.0 -- proving the posterior cannot be the
        gate.
        """
        stats = LevelStats()
        for _ in range(10):
            stats.add("EUR", "AMR", 1.0, 0.1)
        assert stats.accuracy == 0.0
        assert stats.collapse_rate() == 1.0
        assert stats.mean_posterior == 1.0

    def test_mean_posterior_when_wrong_stays_high_while_accuracy_low(self):
        stats = LevelStats()
        for _ in range(9):
            stats.add("EUR", "AMR", 1.0, 0.1)
        stats.add("EUR", "EUR", 0.5, 0.1)
        assert stats.accuracy < 0.2
        assert stats.mean_posterior_when_wrong == 1.0

    def test_collapse_rate_ignores_samples_whose_true_label_is_the_target(self):
        stats = LevelStats()
        # AMR truths predicted AMR should not count toward collapse.
        for _ in range(5):
            stats.add("AMR", "AMR", 1.0, 0.1)
        # A single non-AMR truth predicted AMR should give collapse_rate 1.0.
        stats.add("EUR", "AMR", 1.0, 0.1)
        assert stats.collapse_rate() == 1.0

    def test_add_refusal_does_not_touch_n_or_accuracy(self):
        stats = LevelStats()
        stats.add("EUR", "EUR", 0.9, 1.0)
        stats.add_refusal()
        stats.add_refusal()
        assert stats.n == 1
        assert stats.refused == 2
        assert stats.accuracy == 1.0

    def test_mean_centroid_ratio_averages_provided_values(self):
        stats = LevelStats()
        stats.add("EUR", "EUR", 0.9, 1.0, centroid_ratio=0.2)
        stats.add("EUR", "EUR", 0.9, 1.0, centroid_ratio=0.4)
        assert stats.mean_centroid_ratio == pytest.approx(0.3)

    def test_mutation_break_collapse_rate_makes_this_fail(self):
        """Mutation-testing guard for the collapse test above.

        Following the project convention: reintroduce the bug (count the
        target's own-label predictions as collapse) and confirm the earlier
        assertion would fail, then restore. This test documents that check by
        re-deriving the correct answer independently rather than by calling
        the (already-verified-correct) implementation, so it cannot pass for
        the same wrong reason a broken implementation might.
        """
        stats = LevelStats()
        for _ in range(5):
            stats.add("AMR", "AMR", 1.0, 0.1)
        stats.add("EUR", "AMR", 1.0, 0.1)
        # Correct definition: only non-AMR truths are eligible; 1 of 1 collapsed.
        eligible = 1
        collapsed = 1
        assert stats.collapse_rate() == collapsed / eligible
        # The buggy definition (all truths eligible) would give 1/6, which is
        # a different number -- if collapse_rate() ever returns that, this
        # assertion (not the one above) is what should catch it.
        assert stats.collapse_rate() != 1 / 6

    def test_existing_positional_add_still_works(self):
        """The signature grew two keyword-only arguments; the pre-existing
        four-positional-argument call form (used throughout this file and by
        the harness before issue #61) must keep working unchanged."""
        stats = LevelStats()
        stats.add("EUR", "EUR", 0.9, 1.0)
        assert stats.n == 1
        assert stats.loo_n == 0

    def test_loo_counters_need_both_labels(self):
        """`loo_n` must only advance when both repro_label and loo_label are
        supplied -- otherwise repro_accuracy and loo_accuracy could be
        computed over different denominators, which is exactly what this
        issue's shared-denominator design is meant to prevent."""
        stats = LevelStats()
        stats.add("EUR", "EUR", 0.9, 1.0, repro_label="EUR")
        stats.add("EUR", "EUR", 0.9, 1.0, loo_label="EUR")
        stats.add("EUR", "EUR", 0.9, 1.0)
        assert stats.loo_n == 0
        stats.add("EUR", "EUR", 0.9, 1.0, repro_label="EUR", loo_label="EUR")
        assert stats.loo_n == 1

    def test_raw_and_loo_accuracies_are_tracked_separately(self):
        """Ten samples where the raw reproduction is always right and the
        leave-one-out reproduction is always wrong -- the constructed
        self-match-inflation case, fed in directly."""
        stats = LevelStats()
        for _ in range(10):
            stats.add(
                "EUR",
                "EUR",
                0.9,
                1.0,
                repro_label="EUR",
                loo_label="AFR",
            )
        assert stats.repro_accuracy == 1.0
        assert stats.loo_accuracy == 0.0
        assert stats.self_match_inflation == 1.0
        assert stats.loo_n == 10

    def test_self_match_inflation_is_visible_end_to_end(self):
        """Drive LevelStats through the actual knn_predict calls on the
        constructed reference set, not hand-passed labels. This is the
        assertion issue #61 asks for: raw recovery exceeds leave-one-out
        recovery on a constructed case."""
        stats = LevelStats()
        for _ in range(5):
            repro_label, _ = knn_predict(
                SELF_MATCH_REF_PCS, SELF_MATCH_REF_LABELS, SELF_MATCH_QUERY, k=3
            )
            loo_label, _ = knn_predict(
                SELF_MATCH_REF_PCS,
                SELF_MATCH_REF_LABELS,
                SELF_MATCH_QUERY,
                k=3,
                exclude_index=0,
            )
            stats.add(
                "EUR",
                repro_label,
                1.0,
                1.0,
                repro_label=repro_label,
                loo_label=loo_label,
            )
        assert stats.repro_accuracy > stats.loo_accuracy

    def test_repro_agreement_falls_when_reproduction_disagrees(self):
        stats = LevelStats()
        for _ in range(7):
            stats.add(
                "EUR",
                "EUR",
                0.9,
                1.0,
                repro_label="EUR",
                loo_label="EUR",
            )
        for _ in range(3):
            stats.add(
                "EUR",
                "EUR",
                0.9,
                1.0,
                repro_label="AFR",
                loo_label="EUR",
            )
        assert stats.repro_agreement == pytest.approx(0.7)


class TestBreakdownLevel:
    def test_clean_monotone_table(self):
        rows = [(0.2, 0.5), (0.4, 0.7), (0.6, 0.9), (0.8, 0.95), (1.0, 0.99)]
        assert breakdown_level(rows, 0.9) == 0.6

    def test_bumpy_table_returns_conservative_answer(self):
        # 0.6 dips below the bar even though 0.4 and 1.0 clear it, so the
        # smallest coverage above which *every* level qualifies is 0.8, not
        # the first qualifying level found scanning down from the top.
        rows = [(0.2, 0.5), (0.4, 0.95), (0.6, 0.85), (0.8, 0.95), (1.0, 0.99)]
        assert breakdown_level(rows, 0.9) == 0.8

    def test_nothing_qualifies_returns_none(self):
        rows = [(0.2, 0.3), (0.4, 0.5), (1.0, 0.6)]
        assert breakdown_level(rows, 0.9) is None


class TestCentroidRatio:
    def test_point_at_centroid_gives_zero(self):
        assert centroid_ratio([1.0, 2.0], [1.0, 2.0], mean_radius=5.0) == 0.0

    def test_point_at_mean_radius_gives_about_one(self):
        # 3-4-5 triangle: distance 5 from a centroid at the origin.
        ratio = centroid_ratio([3.0, 4.0], [0.0, 0.0], mean_radius=5.0)
        assert ratio == 1.0

    def test_none_point_gives_none(self):
        assert centroid_ratio(None, [0.0, 0.0], mean_radius=5.0) is None

    def test_zero_radius_gives_none_rather_than_dividing_by_zero(self):
        assert centroid_ratio([1.0, 1.0], [0.0, 0.0], mean_radius=0.0) is None

    def test_mismatched_dimensions_give_none(self):
        assert centroid_ratio([1.0, 2.0, 3.0], [0.0, 0.0], mean_radius=5.0) is None


class TestImportHygiene:
    def test_import_reads_no_data_or_results(self, monkeypatch, tmp_path):
        """Importing the module must have no filesystem side effects.

        Run it from an empty cwd with no `data/` or `results/` directory --
        if the module read either at import time, this would fail.
        """
        monkeypatch.chdir(tmp_path)
        import importlib

        import calibrate_ancestry_coverage as mod

        importlib.reload(mod)
        assert not (tmp_path / "data").exists()
        assert not (tmp_path / "results").exists()

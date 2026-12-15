"""Tests for score selection.

`select_scores` is the one place the PGS Catalog's own shape leaks into this
codebase, and it was written against a just-prs release that returned record
objects. The installed version returns a polars LazyFrame, so `list(matches)`
raised `TypeError: LazyFrame is not subscriptable` — on the first real `--trait`
run, and only there. Nothing covered it because the CLI tests monkeypatch
`select_scores` away entirely.

The frames here are real polars objects rather than stubs, for the same reason
the VCF tests build real bgzipped files: a stub that quacks like a LazyFrame
would not have caught the bug that motivated these tests.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import polars as pl
import pytest

from gene_analyser import models, prs
from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    Confidence,
    Provenance,
    PRSFinding,
    SourceKind,
)

# A trait search as the catalogue actually returns it: genome-wide models first
# (catalogue order is roughly chronological), the array-friendly curated scores
# buried further down.
ROWS = [
    {
        "pgs_id": "PGS000014",
        "n_variants": 6_917_436,
        "gsa_v3_array_ready": False,
        "gsa_v3_coverage": 0.07,
    },
    {
        "pgs_id": "PGS000020",
        "n_variants": 7_502,
        "gsa_v3_array_ready": False,
        "gsa_v3_coverage": 0.16,
    },
    {
        "pgs_id": "PGS000031",
        "n_variants": 62,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 0.71,
    },
    {
        "pgs_id": "PGS000032",
        "n_variants": 20,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 0.85,
    },
    {
        "pgs_id": "PGS000033",
        "n_variants": 10,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 0.80,
    },
]


class FakeCatalog:
    """Stands in for `just_prs.PRSCatalog`, returning whatever shape is asked for."""

    def __init__(self, result):
        self._result = result
        self.queries: list[str] = []
        self.listed = False

    def search(self, query: str):
        self.queries.append(query)
        return self._result

    def scores(self, genome_build=None, include_harmonized=True):
        self.listed = True
        return self._result


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture(autouse=True)
def _clear_dev_ancestry_cache():
    prs._dev_ancestry_table.cache_clear()
    yield
    prs._dev_ancestry_table.cache_clear()


def use_catalog(monkeypatch, result) -> FakeCatalog:
    catalog = FakeCatalog(result)
    monkeypatch.setattr(prs, "_catalog", lambda _settings: catalog)
    return catalog


def write_dev_table(tmp_path, rows):
    directory = tmp_path / "just-prs" / "metadata"
    directory.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(directory / "score_development_ancestry.parquet")
    return tmp_path


class TestDevAncestryTable:
    def test_missing_parquet_warns_and_degrades(self, settings, tmp_path, caplog):
        settings.data_dir = tmp_path
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            assert prs._dev_ancestry(settings) == {}
        assert "score_development_ancestry.parquet" in caplog.text

    def test_reads_the_table_keyed_by_pgs_id(self, settings, tmp_path):
        settings.data_dir = write_dev_table(
            tmp_path, [{"pgs_id": "PGS1", "dev_ancestry_broad": "East Asian"}]
        )
        assert prs._dev_ancestry(settings)["PGS1"]["dev_ancestry_broad"] == "East Asian"

    def test_unreadable_parquet_degrades(self, settings, tmp_path, caplog):
        directory = tmp_path / "just-prs" / "metadata"
        directory.mkdir(parents=True)
        (directory / "score_development_ancestry.parquet").write_bytes(b"junk")
        settings.data_dir = tmp_path
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            assert prs._dev_ancestry(settings) == {}
        assert "score_development_ancestry" in caplog.text


class TestAncestryAwareSelection:
    def _rows(self, *rows):
        base = {
            "trait_reported": "trait",
            "gsa_v3_coverage": 0.9,
            "gsa_v3_array_ready": True,
        }
        return [{**base, **row} for row in rows]

    def test_matching_model_outranks_a_stronger_mismatched_one(
        self, settings, monkeypatch, tmp_path
    ):
        rows = self._rows(
            {"pgs_id": "BAD", "n_variants": 100}, {"pgs_id": "GOOD", "n_variants": 10}
        )
        use_catalog(monkeypatch, pl.DataFrame(rows).lazy())
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {"pgs_id": "BAD", "dev_ancestry_broad": "European"},
                {"pgs_id": "GOOD", "dev_ancestry_broad": "EAS"},
            ],
        )
        assert prs.select_scores(settings, covered=True, superpopulation="EAS")[:2] == [
            "GOOD",
            "BAD",
        ]

    @pytest.mark.parametrize("distribution", [{"EAS": 0.25}, '{"EAS": 0.25}'])
    def test_multi_ancestry_counts_as_matched_above_the_share(
        self, settings, monkeypatch, tmp_path, distribution
    ):
        rows = self._rows(
            {"pgs_id": "BAD", "n_variants": 100}, {"pgs_id": "MULTI", "n_variants": 10}
        )
        use_catalog(monkeypatch, pl.DataFrame(rows).lazy())
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {"pgs_id": "BAD", "dev_ancestry_broad": "EUR"},
                {
                    "pgs_id": "MULTI",
                    "dev_ancestry_broad": "EUR",
                    "dev_is_multi_ancestry": True,
                    "dev_ancestry_distribution": distribution,
                },
            ],
        )
        assert prs.select_scores(settings, covered=True, superpopulation="EAS")[:2] == [
            "MULTI",
            "BAD",
        ]

    def test_multi_ancestry_below_the_share_is_not_preferred(
        self, settings, monkeypatch, tmp_path
    ):
        rows = self._rows(
            {"pgs_id": "BAD", "n_variants": 100}, {"pgs_id": "MULTI", "n_variants": 10}
        )
        use_catalog(monkeypatch, pl.DataFrame(rows).lazy())
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {"pgs_id": "BAD", "dev_ancestry_broad": "EUR"},
                {
                    "pgs_id": "MULTI",
                    "dev_ancestry_broad": "EUR",
                    "dev_is_multi_ancestry": True,
                    "dev_ancestry_distribution": '{"EAS": 0.15}',
                },
            ],
        )
        assert (
            prs.select_scores(settings, covered=True, superpopulation="EAS")[0] == "BAD"
        )

    def test_superpopulation_none_reproduces_todays_order(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        assert prs.select_scores(settings, covered=True) == ["PGS_CAD_BIG", "PGS_T2D"]

    def test_missing_table_leaves_the_order_unchanged(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        use_catalog(monkeypatch, covered_frame())
        settings.data_dir = tmp_path
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            assert prs.select_scores(settings, covered=True, superpopulation="EAS") == [
                "PGS_CAD_BIG",
                "PGS_T2D",
            ]
        assert "Development ancestry" in caplog.text

    def test_unknown_superpopulation_is_treated_as_none(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        assert prs.select_scores(settings, covered=True, superpopulation="UNKNOWN") == [
            "PGS_CAD_BIG",
            "PGS_T2D",
        ]

    def test_a_second_candidate_is_added_only_across_ancestry_classes(
        self, settings, monkeypatch, tmp_path
    ):
        rows = [
            {
                "pgs_id": "A",
                "trait_reported": "one",
                "n_variants": 20,
                "gsa_v3_coverage": 0.9,
            },
            {
                "pgs_id": "B",
                "trait_reported": "one",
                "n_variants": 10,
                "gsa_v3_coverage": 0.9,
            },
            {
                "pgs_id": "C",
                "trait_reported": "two",
                "n_variants": 20,
                "gsa_v3_coverage": 0.9,
            },
            {
                "pgs_id": "D",
                "trait_reported": "two",
                "n_variants": 10,
                "gsa_v3_coverage": 0.9,
            },
        ]
        use_catalog(monkeypatch, pl.DataFrame(rows).lazy())
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {"pgs_id": "A", "dev_ancestry_broad": "EUR"},
                {"pgs_id": "B", "dev_ancestry_broad": "EAS"},
                {"pgs_id": "C", "dev_ancestry_broad": "EUR"},
                {"pgs_id": "D", "dev_ancestry_broad": "EUR"},
            ],
        )
        assert prs.select_scores(settings, covered=True, superpopulation="EAS") == [
            "B",
            "A",
            "C",
        ]

    def test_explicit_pgs_ids_are_never_reordered_and_never_read_the_table(
        self, settings, monkeypatch
    ):
        monkeypatch.setattr(
            prs,
            "_dev_ancestry",
            lambda _: (_ for _ in ()).throw(AssertionError("read")),
        )
        assert prs.select_scores(
            settings, pgs_ids=["PGS2", "PGS1"], superpopulation="EAS"
        ) == ["PGS2", "PGS1"]

    def test_trait_path_orders_matched_models_first(
        self, settings, monkeypatch, tmp_path
    ):
        rows = self._rows(
            {"pgs_id": "BAD", "n_variants": 100}, {"pgs_id": "GOOD", "n_variants": 10}
        )
        use_catalog(monkeypatch, pl.DataFrame(rows).lazy())
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {"pgs_id": "BAD", "dev_ancestry_broad": "EUR"},
                {"pgs_id": "GOOD", "dev_ancestry_broad": "EAS"},
            ],
        )
        assert prs.select_scores(
            settings, trait_query="trait", array_ready_only=True, superpopulation="EAS"
        ) == ["GOOD", "BAD"]


class TestDisagreementPairs:
    def finding(self, pgs_id, trait="trait", percentile=50.0, **kwargs):
        values = dict(
            pgs_id=pgs_id,
            trait=trait,
            score=1.0,
            percentile=percentile,
            ancestry_used="EUR",
            weight_mass_coverage=0.9,
            variants_total=100,
            variants_matched=90,
        )
        values.update(kwargs)
        return PRSFinding(**values)

    def test_a_gap_at_the_threshold_keeps_both(self, settings):
        rows = [self.finding("A", percentile=40), self.finding("B", percentile=60)]
        assert [f.pgs_id for f in prs.keep_disagreeing_pairs(rows, settings)] == [
            "A",
            "B",
        ]

    def test_a_gap_below_the_threshold_keeps_the_preferred_only(self, settings):
        rows = [self.finding("A", percentile=40), self.finding("B", percentile=59.9)]
        assert [f.pgs_id for f in prs.keep_disagreeing_pairs(rows, settings)] == ["A"]

    def test_the_threshold_follows_the_setting(self, settings):
        settings.prs_disagreement_percentiles = 10
        rows = [self.finding("A", percentile=40), self.finding("B", percentile=55)]
        assert len(prs.keep_disagreeing_pairs(rows, settings)) == 2

    def test_only_scores_clearing_both_floors_are_compared(self, settings):
        rows = [
            self.finding("A", percentile=40),
            self.finding("B", percentile=90, weight_mass_coverage=0.3),
        ]
        assert [f.pgs_id for f in prs.keep_disagreeing_pairs(rows, settings)] == ["A"]

    def test_unmatched_percentiles_are_not_compared(self, settings):
        rows = [
            self.finding("A", percentile=40),
            self.finding("B", percentile=90, ancestry_used=None),
        ]
        assert [f.pgs_id for f in prs.keep_disagreeing_pairs(rows, settings)] == ["A"]

    def test_a_single_candidate_is_untouched(self, settings):
        row = self.finding("A")
        assert prs.keep_disagreeing_pairs([row], settings) == [row]

    def test_the_preferred_score_survives_even_when_it_fails_the_floors(self, settings):
        rows = [
            self.finding("A", percentile=None, weight_mass_coverage=0.3),
            self.finding("B", percentile=90, weight_mass_coverage=0.3),
        ]
        assert prs.keep_disagreeing_pairs(rows, settings) == [rows[0]]

    def test_the_alternative_is_kept_when_only_it_passes(self, settings):
        rows = [
            self.finding("A", percentile=40, weight_mass_coverage=0.3),
            self.finding("B", percentile=90),
        ]
        assert prs.keep_disagreeing_pairs(rows, settings) == [rows[1]]

    def test_findings_from_different_traits_do_not_pair(self, settings):
        rows = [
            self.finding("A", trait="one", percentile=40),
            self.finding("B", trait="two", percentile=90),
        ]
        assert prs.keep_disagreeing_pairs(rows, settings) == rows


class TestPrsTraitGrouping:
    def test_groups_trait_with_subscore_and_mismatched_duplicate(self, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=40.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.0,
            percentile=55.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        c = PRSFinding(
            pgs_id="PGS_C",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=80.0,
            ancestry_used="EUR",
            ancestry_match="mismatched",
            weight_mass_coverage=0.99,
            variants_total=100,
            variants_matched=99,
        )
        groups = prs.group_prs_by_trait([a, b, c])
        assert len(groups) == 1
        group = groups[0]
        assert group.trait == "Type 2 diabetes"
        assert group.primary.pgs_id == "PGS_A"
        assert [m.pgs_id for m in group.members] == ["PGS_B", "PGS_C"]
        assert prs.parent_trait_key(b) == prs.parent_trait_key(a)
        assert prs._trait_key(b) != prs._trait_key(a)

    def test_two_matched_models_pick_higher_coverage_as_primary(self):
        a = PRSFinding(
            pgs_id="A",
            trait="CAD",
            score=1.0,
            ancestry_match="matched",
            weight_mass_coverage=0.85,
        )
        b = PRSFinding(
            pgs_id="B",
            trait="CAD",
            score=1.0,
            ancestry_match="matched",
            weight_mass_coverage=0.95,
        )
        groups = prs.group_prs_by_trait([a, b])
        assert len(groups) == 1
        assert groups[0].primary.pgs_id == "B"

    def test_mismatched_only_group_picks_highest_coverage(self):
        a = PRSFinding(
            pgs_id="A",
            trait="CAD",
            score=1.0,
            ancestry_match="mismatched",
            weight_mass_coverage=0.85,
        )
        b = PRSFinding(
            pgs_id="B",
            trait="CAD",
            score=1.0,
            ancestry_match="mismatched",
            weight_mass_coverage=0.95,
        )
        groups = prs.group_prs_by_trait([a, b])
        assert len(groups) == 1
        assert groups[0].primary.pgs_id == "B"

    def test_non_subscore_parenthetical_does_not_fold(self):
        a = PRSFinding(pgs_id="A", trait="Type 2 diabetes", score=1.0)
        b = PRSFinding(pgs_id="B", trait="Type 2 diabetes (T2D)", score=1.0)
        assert prs.parent_trait_key(a) != prs.parent_trait_key(b)
        groups = prs.group_prs_by_trait([a, b])
        assert len(groups) == 2

    def test_keep_disagreeing_pairs_keeps_subscore_and_pair(self, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=40.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.0,
            percentile=55.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        c = PRSFinding(
            pgs_id="PGS_C",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=80.0,
            ancestry_used="EUR",
            ancestry_match="mismatched",
            weight_mass_coverage=0.99,
            variants_total=100,
            variants_matched=99,
        )
        kept = prs.keep_disagreeing_pairs([a, b, c], settings)
        assert [f.pgs_id for f in kept] == ["PGS_A", "PGS_B", "PGS_C"]


class TestLabelDevAncestry:
    @pytest.mark.parametrize(
        "broad, expected",
        [
            ("East Asian", "matched"),
            ("EAS", "matched"),
            ("European", "mismatched"),
            (None, "unknown"),
        ],
    )
    def test_labels_and_records_development_ancestry(
        self, settings, tmp_path, broad, expected
    ):
        settings.data_dir = (
            write_dev_table(tmp_path, [{"pgs_id": "A", "dev_ancestry_broad": broad}])
            if broad is not None
            else tmp_path
        )
        finding = PRSFinding(pgs_id="A", score=1)
        prs.label_dev_ancestry([finding], "EAS", settings)
        assert finding.ancestry_match == expected
        assert finding.dev_ancestry == broad

    def test_multi_and_unknown_states(self, settings, tmp_path):
        settings.data_dir = write_dev_table(
            tmp_path,
            [
                {
                    "pgs_id": "A",
                    "dev_ancestry_broad": "EUR",
                    "dev_is_multi_ancestry": True,
                    "dev_ancestry_distribution": '{"EAS": 25}',
                }
            ],
        )
        finding = PRSFinding(pgs_id="A", score=1)
        assert (
            prs.label_dev_ancestry([finding], "EAS", settings)[0].ancestry_match
            == "multi"
        )
        prs.label_dev_ancestry([finding], None, settings)
        assert finding.ancestry_match == "unknown"


class TestAncestryPercentiles:
    """Issue #86: the ancestry call was computed, stored, and never applied.

    Neither scorer takes an ancestry argument, so both percentile against a
    theoretical distribution. `score` inferred a well-covered ancestry in the
    same run and wrote it to `ancestry.json`, leaving every percentile in the
    report unmatched and every recommendation at INSUFFICIENT for want of a
    number sitting in the next file along.
    """

    DISTRIBUTIONS = object()

    @pytest.fixture
    def catalog(self, monkeypatch):
        """A catalogue whose reference distributions load successfully."""
        seen: dict[str, object] = {}

        class Cat:
            def reference_distributions(self, panel="1000g"):
                seen["panel"] = panel
                return TestAncestryPercentiles.DISTRIBUTIONS

        monkeypatch.setattr(prs, "_catalog", lambda _s: Cat())
        return seen

    def percentiles(self, monkeypatch, value):
        """Patch just-prs's lookup. `value` may be a float, None, or an exception."""
        import just_prs

        calls: list[dict] = []

        def fake(**kwargs):
            calls.append(kwargs)
            if isinstance(value, Exception):
                raise value
            return value

        monkeypatch.setattr(just_prs, "ancestry_percentile", fake)
        return calls

    def ancestry(self, superpopulation="EUR"):
        return models.AncestryResult(
            panel="1000g",
            superpopulation=superpopulation,
            confidence=1.0,
            coverage=0.98,
        )

    def finding(self, **overrides) -> PRSFinding:
        base = dict(
            pgs_id="PGS000125",
            score=1.5,
            percentile=37.1,
            percentile_method="theoretical",
            z_score=0.33,
        )
        return PRSFinding(**{**base, **overrides})

    def test_matched_percentile_replaces_the_theoretical_one(
        self, settings, monkeypatch, catalog
    ):
        calls = self.percentiles(monkeypatch, 82.4)
        f = self.finding()

        prs.apply_ancestry_percentiles([f], self.ancestry(), settings)

        assert f.percentile == pytest.approx(82.4)
        assert f.ancestry_used == "EUR"
        assert f.percentile_method == "ancestry_matched"
        assert calls[0]["superpopulation"] == "EUR"
        assert calls[0]["prs_score"] == pytest.approx(1.5)

    def test_the_stale_z_score_is_cleared(self, settings, monkeypatch, catalog):
        """A matched percentile paired with the theoretical z would disagree."""
        self.percentiles(monkeypatch, 82.4)
        f = self.finding()

        prs.apply_ancestry_percentiles([f], self.ancestry(), settings)

        assert f.z_score is None

    def test_no_ancestry_leaves_the_percentile_unmatched(self, settings, monkeypatch):
        """The gate refused the inference, so grading against any reference is wrong."""
        f = self.finding()

        prs.apply_ancestry_percentiles([f], None, settings)

        assert f.percentile == pytest.approx(37.1)
        assert f.percentile_method == "theoretical"
        assert not f.ancestry_used

    def test_a_score_missing_from_the_reference_stays_unmatched(
        self, settings, monkeypatch, catalog
    ):
        """`ancestry_percentile` returns None when the pair is not in the table.

        The finding must keep its empty `ancestry_used`, because that is what
        makes the report badge it "unmatched" and holds the recommendation at
        INSUFFICIENT. Claiming a match never looked up is the failure here.
        """
        self.percentiles(monkeypatch, None)
        f = self.finding()

        prs.apply_ancestry_percentiles([f], self.ancestry(), settings)

        assert f.percentile == pytest.approx(37.1)
        assert not f.ancestry_used
        assert f.percentile_method == "theoretical"

    def test_unloadable_distributions_do_not_fail_scoring(
        self, settings, monkeypatch, caplog
    ):
        """Percentiles are a presentation concern; scores are not."""

        def boom(_s):
            raise RuntimeError("hub unreachable")

        monkeypatch.setattr(prs, "_catalog", boom)
        f = self.finding()

        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            out = prs.apply_ancestry_percentiles([f], self.ancestry(), settings)

        assert out == [f]
        assert not f.ancestry_used
        assert "hub unreachable" in caplog.text

    def test_one_missing_score_does_not_stop_the_rest(
        self, settings, monkeypatch, catalog
    ):
        self.percentiles(monkeypatch, LookupError("no such pgs_id"))
        f = self.finding()

        prs.apply_ancestry_percentiles([f], self.ancestry(), settings)

        assert not f.ancestry_used

    def test_unknown_superpopulation_is_not_used(self, settings, monkeypatch, catalog):
        """`to_ancestry_result` defaults to UNKNOWN, which is not a reference group."""
        self.percentiles(monkeypatch, 82.4)
        f = self.finding()

        prs.apply_ancestry_percentiles([f], self.ancestry("UNKNOWN"), settings)

        assert not f.ancestry_used
        assert f.percentile == pytest.approx(37.1)


def lazyframe():
    return pl.DataFrame(ROWS).lazy()


class TestCatalogueShapes:
    """The regression: every shape just-prs has returned must yield plain IDs."""

    def test_lazyframe(self, settings, monkeypatch):
        use_catalog(monkeypatch, lazyframe())
        assert prs.select_scores(settings, trait_query="type 2 diabetes") == [
            r["pgs_id"] for r in ROWS
        ]

    def test_dataframe(self, settings, monkeypatch):
        use_catalog(monkeypatch, pl.DataFrame(ROWS))
        assert prs.select_scores(settings, trait_query="type 2 diabetes") == [
            r["pgs_id"] for r in ROWS
        ]

    def test_record_objects(self, settings, monkeypatch):
        """The older API shape, still accepted so the version is not pinned."""

        class Record:
            def __init__(self, pgs_id):
                self.pgs_id = pgs_id

        use_catalog(monkeypatch, [Record("PGS000031"), Record("PGS000032")])
        assert prs.select_scores(settings, trait_query="x") == [
            "PGS000031",
            "PGS000032",
        ]

    def test_rows_without_an_id_are_dropped(self, settings, monkeypatch):
        use_catalog(
            monkeypatch,
            pl.DataFrame([{"pgs_id": "PGS000031"}, {"pgs_id": None}]).lazy(),
        )
        assert prs.select_scores(settings, trait_query="x") == ["PGS000031"]


class TestArrayReadySelection:
    """Without imputation, catalogue order spends the limit on withheld scores."""

    def test_filters_on_array_coverage(self, settings, monkeypatch):
        use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(
            settings, trait_query="type 2 diabetes", array_ready_only=True
        )
        assert "PGS000014" not in ids  # 6.9M variants, 7% array coverage
        assert "PGS000020" not in ids  # 16% coverage
        assert "PGS000031" not in ids  # 71%, below the 80% gate
        assert set(ids) == {"PGS000032", "PGS000033"}

    def test_coverage_threshold_follows_the_report_gate(self, settings, monkeypatch):
        """Selection and reporting must answer the same question.

        PGS000031 sits at 71% array coverage: excluded at the default 80% gate,
        included once the gate is loosened. A fixed threshold here would let the
        two disagree, so a user who lowered the gate to see more would still not
        see this score.
        """
        use_catalog(monkeypatch, lazyframe())
        assert "PGS000031" not in prs.select_scores(
            settings, trait_query="x", array_ready_only=True
        )

        settings.min_weight_mass_coverage = 0.5
        assert "PGS000031" in prs.select_scores(
            settings, trait_query="x", array_ready_only=True
        )

    def test_uses_coverage_not_the_catalogue_flag(self, settings, monkeypatch):
        """The flag is stricter than the gate and misses usable scores.

        Modelled on coronary artery disease, where the catalogue flags nothing
        array-ready yet PGS000011 has 50 variants at 84% coverage.
        """
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS000011",
                        "n_variants": 50,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.84,
                    },
                    {
                        "pgs_id": "PGS000013",
                        "n_variants": 6_630_150,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.07,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert ids == ["PGS000011"]

    def test_orders_by_descending_variant_count(self, settings, monkeypatch):
        """PGS000033 has higher coverage than PGS000032 is small; size wins."""
        use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(
            settings, trait_query="type 2 diabetes", array_ready_only=True
        )
        assert ids == ["PGS000032", "PGS000033"]

    def test_coverage_alone_does_not_drive_the_order(self, settings, monkeypatch):
        """The bug the first real run exposed.

        A 3-variant score is trivially 100% covered, so ordering by coverage
        sorts the weakest predictors to the top. Here the best-covered score is
        also the smallest; it must not come first.
        """
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_TINY",
                        "n_variants": 3,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 1.0,
                    },
                    {
                        "pgs_id": "PGS_REAL",
                        "n_variants": 21,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 0.9,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert ids == ["PGS_REAL", "PGS_TINY"]

    def test_limit_keeps_the_strongest_model(self, settings, monkeypatch):
        """The point of the ordering: a truncating limit must not truncate blindly."""
        use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(
            settings, trait_query="type 2 diabetes", array_ready_only=True, limit=1
        )
        assert ids == ["PGS000032"]

    def test_coverage_breaks_ties_on_variant_count(self, settings, monkeypatch):
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_LOW",
                        "n_variants": 10,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 0.82,
                    },
                    {
                        "pgs_id": "PGS_HIGH",
                        "n_variants": 10,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 0.95,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert ids == ["PGS_HIGH", "PGS_LOW"]

    def test_missing_metadata_sorts_last(self, settings, monkeypatch):
        """polars orders nulls first; an unrated score must not outrank a rated one.

        Exercised on the flag fallback, where the coverage column is absent
        entirely and a null variant count is therefore possible.
        """
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_UNRATED",
                        "n_variants": None,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": None,
                    },
                    {
                        "pgs_id": "PGS_GOOD",
                        "n_variants": 20,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": None,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert ids == ["PGS_GOOD", "PGS_UNRATED"]

    def test_falls_back_to_the_flag_when_coverage_is_absent(
        self, settings, monkeypatch
    ):
        """Older catalogue snapshots carry the flag but no coverage column."""
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_FLAGGED",
                        "n_variants": 20,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": None,
                    },
                    {
                        "pgs_id": "PGS_OTHER",
                        "n_variants": 900_000,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": None,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert ids == ["PGS_FLAGGED"]

    def test_attempts_everything_when_nothing_qualifies(self, settings, monkeypatch):
        """Some traits are only modelled genome-wide; returning nothing helps no one.

        The coverage gate still withholds whatever is genuinely too sparse, so
        the cost of trying is time, not a misleading report.
        """
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS000014",
                        "n_variants": 6_917_436,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.07,
                    },
                    {
                        "pgs_id": "PGS000035",
                        "n_variants": 1_168,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.09,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, trait_query="x", array_ready_only=True)
        assert set(ids) == {"PGS000014", "PGS000035"}

    def test_hopeless_set_still_leads_with_the_best_covered(
        self, settings, monkeypatch
    ):
        """Catalogue order would lead with a 7%-coverage genome-wide score."""
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_HUGE",
                        "n_variants": 6_730_541,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.07,
                    },
                    {
                        "pgs_id": "PGS_BETTER",
                        "n_variants": 1_168,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.09,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(
            settings, trait_query="x", array_ready_only=True, limit=1
        )
        assert ids == ["PGS_BETTER"]

    def test_default_preserves_catalogue_order(self, settings, monkeypatch):
        """The imputed path has no coverage problem, so it is left untouched."""
        use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(settings, trait_query="x")
        assert ids == [r["pgs_id"] for r in ROWS]


COVERED_ROWS = [
    {
        "pgs_id": "PGS_CAD_BIG",
        "trait_reported": "coronary artery disease",
        "n_variants": 50,
        "gsa_v3_array_ready": False,
        "gsa_v3_coverage": 0.84,
    },
    {
        "pgs_id": "PGS_CAD_TINY",
        "trait_reported": "Coronary artery disease",
        "n_variants": 3,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 1.0,
    },
    {
        "pgs_id": "PGS_T2D",
        "trait_reported": "type 2 diabetes",
        "n_variants": 21,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 0.90,
    },
    {
        "pgs_id": "PGS_HUGE",
        "trait_reported": "height",
        "n_variants": 1_000_000,
        "gsa_v3_array_ready": False,
        "gsa_v3_coverage": 0.07,
    },
    {
        "pgs_id": "PGS_LOW",
        "trait_reported": "BMI",
        "n_variants": 10,
        "gsa_v3_array_ready": True,
        "gsa_v3_coverage": 0.71,
    },
]


def covered_frame(rows=None):
    return pl.DataFrame(rows or COVERED_ROWS).lazy()


class TestCoveredSelection:
    """Issue #134: walk the catalogue, not a named trait, and keep one model each."""

    def test_one_best_model_per_trait(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        ids = prs.select_scores(settings, covered=True)
        assert ids == ["PGS_CAD_BIG", "PGS_T2D"]

    def test_trait_names_are_matched_case_insensitively(self, settings, monkeypatch):
        """The two CAD rows differ only in capitalisation; they are one trait."""
        use_catalog(monkeypatch, covered_frame())
        ids = prs.select_scores(settings, covered=True)
        assert "PGS_CAD_TINY" not in ids
        assert "PGS_CAD_BIG" in ids

    def test_drops_scores_below_the_coverage_floor(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        ids = prs.select_scores(settings, covered=True)
        assert "PGS_HUGE" not in ids
        assert "PGS_LOW" not in ids

    def test_does_not_fall_through_to_genome_wide_models(self, settings, monkeypatch):
        """The named-trait path scores the least-bad huge model when nothing
        qualifies. `--covered` asking 'what can this chip cover' must not."""
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_HUGE",
                        "trait_reported": "height",
                        "n_variants": 1_000_000,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": 0.07,
                    }
                ]
            ).lazy(),
        )
        with pytest.raises(prs.ScoringError, match="coverage floor"):
            prs.select_scores(settings, covered=True)

    def test_flag_fallback_when_coverage_is_absent(self, settings, monkeypatch):
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_FLAGGED",
                        "trait_reported": "CAD",
                        "n_variants": 20,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": None,
                    },
                    {
                        "pgs_id": "PGS_OTHER",
                        "trait_reported": "height",
                        "n_variants": 900_000,
                        "gsa_v3_array_ready": False,
                        "gsa_v3_coverage": None,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, covered=True)
        assert ids == ["PGS_FLAGGED"]

    def test_missing_trait_name_does_not_collapse_rows(self, settings, monkeypatch):
        use_catalog(
            monkeypatch,
            pl.DataFrame(
                [
                    {
                        "pgs_id": "PGS_A",
                        "trait_reported": None,
                        "n_variants": 20,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 0.9,
                    },
                    {
                        "pgs_id": "PGS_B",
                        "trait_reported": None,
                        "n_variants": 10,
                        "gsa_v3_array_ready": True,
                        "gsa_v3_coverage": 0.9,
                    },
                ]
            ).lazy(),
        )
        ids = prs.select_scores(settings, covered=True)
        assert ids == ["PGS_A", "PGS_B"]

    def test_limit_still_caps(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        ids = prs.select_scores(settings, covered=True, limit=1)
        assert ids == ["PGS_CAD_BIG"]

    def test_floor_follows_the_report_gate(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        assert "PGS_LOW" not in prs.select_scores(settings, covered=True)
        settings.min_weight_mass_coverage = 0.5
        assert "PGS_LOW" in prs.select_scores(settings, covered=True)

    def test_reads_the_scores_table_not_a_search(self, settings, monkeypatch):
        catalog = use_catalog(monkeypatch, covered_frame())
        prs.select_scores(settings, covered=True)
        assert catalog.listed is True
        assert catalog.queries == []

    def test_falls_back_to_empty_search_when_scores_is_missing(
        self, settings, monkeypatch
    ):
        class OldCatalog:
            def search(self, query: str):
                self.query = query
                return covered_frame()

        cat = OldCatalog()
        monkeypatch.setattr(prs, "_catalog", lambda _settings: cat)
        ids = prs.select_scores(settings, covered=True)
        assert cat.query == ""
        assert ids == ["PGS_CAD_BIG", "PGS_T2D"]


class TestAncestryInputGuard:
    """A raw export reaching just-prs kills the process, not just the stage.

    `scan_vcf`'s Rust backend raises pyo3_runtime.PanicException on a non-VCF.
    That inherits from BaseException, so infer_ancestry's `except Exception`
    never sees it and `score` dies after the scores were already computed.
    """

    def test_raw_export_returns_none_without_calling_the_library(
        self, settings, monkeypatch, tmp_path
    ):
        def explode():
            raise AssertionError("just-prs must not be reached for a raw export")

        monkeypatch.setattr(prs, "_ancestry_backend", explode)
        raw = tmp_path / "AncestryDNA.txt"
        raw.write_text("rsid\tchromosome\tposition\tallele1\tallele2\n")

        assert prs.infer_ancestry(raw, settings) is None

    @pytest.mark.parametrize(
        "name",
        ["genotyped.grch38.vcf.gz", "sample.vcf", "sample.bcf", "IMPUTED.VCF.BGZ"],
    )
    def test_vcf_names_are_accepted(self, settings, monkeypatch, tmp_path, name):
        """Guards the suffix regex: Path.suffix sees only '.gz' on a bgzipped VCF."""
        backend = FakeAncestryBackend()
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())
        prs.infer_ancestry(tmp_path / name, settings)
        assert backend.read_path.name == name


class FakeAncestryBackend:
    """Stands in for the three just-prs ancestry entry points.

    Real polars frames rather than stubs, so `_restore_homref_sites` is
    genuinely exercised — a stub that quacked like a LazyFrame would not have
    caught the allele-matching bug these tests exist for.
    """

    _DEFAULT = object()

    def __init__(
        self,
        inference=_DEFAULT,
        genotypes=None,
        sites=None,
        fine=_DEFAULT,
        fine_error=None,
        primary_panel="1000g",
        panels=None,
        panel_sites=None,
    ):
        self._inference = (
            _inference(52_000, 0.97) if inference is self._DEFAULT else inference
        )
        self._genotypes = (
            genotypes
            if genotypes is not None
            else pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [100],
                    "ref": ["A"],
                    "alt": ["G"],
                    "GT": ["0/1"],
                }
            )
        )
        self._sites = (
            sites
            if sites is not None
            else pl.DataFrame(
                {"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["G"]}
            )
        )
        self._fine = None if fine is self._DEFAULT else fine
        self._fine_error = fine_error
        # Only the panels handed to this fake have a model on disk. Every other
        # panel raises what the real loader raises, which is the normal state of
        # a machine that has not run `fetch_reference_data.py --what ancestry`.
        self._primary_panel = primary_panel
        self._panels = dict(panels or {})
        self._panel_sites = dict(panel_sites or {})
        self.read_path = None
        self.kwargs: dict = {}
        self.frame_seen = None
        self.calls: list[dict] = []
        self.frames_by_panel: dict[str, pl.DataFrame] = {}

    def as_tuple(self):
        return self._infer, self._load_model, self._read_genotypes

    def _read_genotypes(self, path):
        self.read_path = path
        return self._genotypes.lazy()

    def _knows(self, panel):
        return panel == self._primary_panel or panel in self._panels

    def _load_model(self, model_dir, panel, build):
        if not self._knows(panel):
            raise FileNotFoundError(f"ancestry model artifact missing: {panel}")
        return SimpleNamespace(sites=self._panel_sites.get(panel, self._sites))

    def _infer(self, model_dir, genotypes_lf, **kwargs):
        self.kwargs = kwargs
        self.frame_seen = genotypes_lf.collect()
        self.calls.append(dict(kwargs))
        if kwargs.get("resolution") == "population":
            if self._fine_error is not None:
                raise self._fine_error
            return self._fine
        self.frames_by_panel[kwargs.get("panel")] = self.frame_seen
        return self._panels.get(kwargs.get("panel"), self._inference)


def _inference(
    n_variants_used,
    coverage,
    superpopulation="AMR",
    confidence=0.75,
    probabilities=None,
    panel="1000g",
):
    return SimpleNamespace(
        superpopulation=superpopulation,
        confidence=confidence,
        coverage=coverage,
        n_variants_used=n_variants_used,
        probabilities=probabilities or {},
        panel=panel,
        fine_population=None,
        mixture=None,
        mixture_method=None,
    )


def _fine_inference(
    population,
    superpopulation="EUR",
    coverage=0.97,
    n_variants_used=52_000,
    confidence=0.8,
):
    return SimpleNamespace(
        population=population,
        superpopulation=superpopulation,
        confidence=confidence,
        coverage=coverage,
        n_variants_used=n_variants_used,
        probabilities={},
        panel="1000g",
        fine_population=None,
        mixture=None,
        mixture_method=None,
    )


class TestAncestryModelPositions:
    """Issue #60. `impute` needs to know which positions the ancestry model

    reads so it can exempt them from the DR2 floor. This is where it learns
    them -- without touching the sample.
    """

    def test_positions_are_grouped_by_chromosome(self, settings, monkeypatch):
        sites = pl.DataFrame(
            {
                "chrom": ["1", "2", "2"],
                "pos": [100, 200, 300],
                "ref": ["A", "C", "T"],
                "alt": ["G", "T", "A"],
            }
        )
        backend = FakeAncestryBackend(sites=sites)
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())

        result = prs.ancestry_model_positions(settings)

        assert result == {"1": frozenset({100}), "2": frozenset({200, 300})}

    def test_a_chr_prefix_is_normalised(self, settings, monkeypatch):
        sites = pl.DataFrame(
            {"chrom": ["chr2"], "pos": [200], "ref": ["C"], "alt": ["T"]}
        )
        backend = FakeAncestryBackend(sites=sites)
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())

        result = prs.ancestry_model_positions(settings)

        assert result == {"2": frozenset({200})}

    def test_the_sample_is_never_read(self, settings, monkeypatch):
        backend = FakeAncestryBackend()
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())

        prs.ancestry_model_positions(settings)

        assert backend.read_path is None
        assert backend.kwargs == {}

    def test_an_unavailable_model_returns_none(self, settings, monkeypatch, caplog):
        def explode():
            raise RuntimeError("model not downloaded")

        monkeypatch.setattr(prs, "_ancestry_backend", explode)

        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.ancestry_model_positions(settings)

        assert result is None
        assert "unavailable" in caplog.text

    def test_a_model_without_a_sites_table_returns_none(self, settings, monkeypatch):
        backend = FakeAncestryBackend()
        monkeypatch.setattr(
            backend, "_load_model", lambda model_dir, panel, build: SimpleNamespace()
        )
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())

        result = prs.ancestry_model_positions(settings)

        assert result is None


class TestAncestryCoverageGate:
    """Coverage gates the call, because the posterior cannot.

    Unobserved model sites are mean-imputed before projection, pulling the
    sample toward the reference centroid — which lies inside AMR, the most
    diffuse cluster. On the real 677K export that produced AMR at posterior
    1.00 from a point sitting outside every cluster. A confident answer from a
    sparse chip is the failure mode, not the success case.
    """

    def _backend(self, monkeypatch, inference):
        backend = FakeAncestryBackend(inference)
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())
        return backend

    def test_array_coverage_is_discarded_however_confident(
        self, settings, monkeypatch, tmp_path
    ):
        """26% coverage at posterior 1.00 is the real observed failure."""
        self._backend(monkeypatch, _inference(14_027, 0.262, confidence=1.0))
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is None

    def test_just_under_the_gate_is_discarded(self, settings, monkeypatch, tmp_path):
        self._backend(monkeypatch, _inference(42_000, 0.79))
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is None

    def test_imputed_coverage_is_kept(self, settings, monkeypatch, tmp_path):
        """What the gate exists to let through: a dense post-imputation VCF."""
        self._backend(monkeypatch, _inference(52_000, 0.97, confidence=0.93))
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.superpopulation == "AMR"
        assert result.coverage == pytest.approx(0.97)

    def test_no_result_degrades_rather_than_raising(
        self, settings, monkeypatch, tmp_path
    ):
        """An unavailable call must leave percentiles unmatched, not kill `score`."""
        self._backend(monkeypatch, None)
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is None

    def test_gate_is_configurable(self, monkeypatch, tmp_path):
        settings = Settings(min_ancestry_coverage=0.25)
        self._backend(monkeypatch, _inference(14_027, 0.262))
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is not None

    def test_absent_sites_are_never_assumed_homozygous_reference(
        self, settings, monkeypatch, tmp_path
    ):
        """just-prs defaults this True, which suits WGS and not an array.

        Left at the default it fabricated ~39,500 hom-ref observations out of
        53,526 model sites, reporting 90% coverage from a chip covering 26%.
        """
        backend = self._backend(monkeypatch, _inference(52_000, 0.97))
        prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert backend.kwargs["assume_homref_absent"] is False


class TestFinePopulationResolution:
    """Issue #9: the fine label is a refinement of a call that already cleared

    the coverage gate, never an independent product. Data too thin for "EUR"
    cannot support "GBR".
    """

    def _backend(
        self, monkeypatch, inference, fine=FakeAncestryBackend._DEFAULT, fine_error=None
    ):
        backend = FakeAncestryBackend(inference, fine=fine, fine_error=fine_error)
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())
        return backend

    def test_a_passing_gate_produces_a_fine_label(
        self, settings, monkeypatch, tmp_path
    ):
        backend = self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=_fine_inference("GBR"),
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.fine_population == "GBR"
        assert len(backend.calls) == 2
        assert backend.calls[0]["resolution"] == "superpop"
        assert backend.calls[1]["resolution"] == "population"

    def test_a_refused_gate_makes_no_second_call(self, settings, monkeypatch, tmp_path):
        """The mutation-test target: the call-count assertion is the point.

        Without it, moving the fine call above the gate would still pass —
        `result` would just be None and the earlier assertion would still hold.
        """
        backend = self._backend(
            monkeypatch,
            _inference(14_027, 0.262, confidence=1.0),
            fine=_fine_inference("GBR"),
        )
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is None
        assert len(backend.calls) == 1

    def test_the_load_bearing_kwargs_are_passed_on_the_second_call(
        self, settings, monkeypatch, tmp_path
    ):
        backend = self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=_fine_inference("GBR"),
        )
        prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert backend.calls[1]["assume_homref_absent"] is False
        assert backend.calls[1]["panel"] == backend.calls[0]["panel"]
        assert backend.calls[1]["build"] == backend.calls[0]["build"]

    def test_a_failing_fine_call_leaves_the_broad_result_intact(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine_error=RuntimeError("model has no population resolution"),
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.superpopulation == "EUR"
        assert result.coverage == pytest.approx(0.97)
        assert result.fine_population is None
        assert caplog.text

    def test_a_fine_call_returning_nothing_leaves_it_unset(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=None,
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None
        assert caplog.text

    def test_a_mismatched_superpopulation_is_discarded(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=_fine_inference("JPT", superpopulation="EAS"),
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None
        assert "JPT" in caplog.text
        assert "EUR" in caplog.text

    def test_a_mismatch_is_caught_through_the_population_map(
        self, settings, monkeypatch, tmp_path
    ):
        """Guards the `_POPULATION_SUPERPOPULATION` fallback when the fine

        result carries no superpopulation attribute of its own.
        """
        fine = SimpleNamespace(
            population="JPT",
            confidence=0.8,
            coverage=0.97,
            n_variants_used=52_000,
            probabilities={},
            panel="1000g",
            fine_population=None,
            mixture=None,
            mixture_method=None,
        )
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=fine,
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None

    def test_a_broad_label_from_the_fine_call_is_not_a_refinement(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        fine = SimpleNamespace(
            superpopulation="EUR",
            confidence=0.8,
            coverage=0.97,
            n_variants_used=52_000,
            probabilities={},
            panel="1000g",
            fine_population=None,
            mixture=None,
            mixture_method=None,
        )
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=fine,
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None
        assert caplog.text

    def test_an_unknown_label_is_discarded_rather_than_trusted(
        self, settings, monkeypatch, tmp_path
    ):
        fine = SimpleNamespace(
            population="ZZZ",
            confidence=0.8,
            coverage=0.97,
            n_variants_used=52_000,
            probabilities={},
            panel="1000g",
            fine_population=None,
            mixture=None,
            mixture_method=None,
        )
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=fine,
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None

    def test_fine_coverage_below_the_gate_is_discarded(
        self, settings, monkeypatch, tmp_path
    ):
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=_fine_inference("GBR", coverage=0.4),
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result is not None
        assert result.fine_population is None
        assert result.coverage == pytest.approx(0.97)

    def test_a_fine_result_without_coverage_is_loud(
        self, settings, monkeypatch, tmp_path
    ):
        """A shape change is a wiring error, not a soft failure — the guard

        `_require` exists for exactly this.
        """
        fine = SimpleNamespace(population="GBR")
        self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=fine,
        )
        with pytest.raises(prs.ScoringError, match="coverage"):
            prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)

    def test_the_fine_call_sees_the_restored_homref_frame(
        self, settings, monkeypatch, tmp_path
    ):
        sites = pl.DataFrame({"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["G"]})
        genotypes = pl.DataFrame(
            {"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["."], "GT": ["0/0"]}
        )
        backend = self._backend(
            monkeypatch,
            _inference(52_000, 0.97, superpopulation="EUR"),
            fine=_fine_inference("GBR"),
        )
        backend._sites = sites
        backend._genotypes = genotypes
        prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        # `frame_seen` records the last call — the fine one — so this proves
        # the restored frame, not the raw one, reached the second call.
        assert backend.frame_seen["alt"].to_list() == ["G"]

    def test_percentile_matching_still_keys_on_the_superpopulation(
        self, settings, monkeypatch
    ):
        """Guards rule 4: the fine label is informational, never a grading

        population.
        """
        import just_prs

        class Cat:
            def reference_distributions(self, panel="1000g"):
                return object()

        monkeypatch.setattr(prs, "_catalog", lambda _s: Cat())
        monkeypatch.setattr(just_prs, "ancestry_percentile", lambda **kwargs: 82.4)

        finding = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile_method="theoretical",
            percentile=50.0,
        )
        ancestry = models.AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.9,
            fine_population="GBR",
            coverage=0.97,
            n_variants_used=52_000,
        )
        out = prs.apply_ancestry_percentiles([finding], ancestry, settings)
        assert all(f.ancestry_used == "EUR" for f in out)


def _hgdp(superpopulation, probabilities, coverage=0.91, n_variants_used=48_000):
    return _inference(
        n_variants_used,
        coverage,
        superpopulation=superpopulation,
        probabilities=probabilities,
        panel="hgdp_1kg",
    )


class TestAncestryConsensus:
    """Issue #98: a second panel is a second view, and it votes only if gated.

    Fusing posteriors across panels is the other half of the ancestry work. A
    consensus can only improve on the single-panel call if each panel going into
    it would have been trustworthy alone, so every panel faces the same coverage
    gate on its own model, and a panel that cannot clear it is dropped rather
    than down-weighted.
    """

    @pytest.fixture
    def settings(self, settings) -> Settings:
        return settings.model_copy(update={"ancestry_consensus_panels": ("hgdp_1kg",)})

    def _backend(self, monkeypatch, primary, **kwargs):
        backend = FakeAncestryBackend(primary, **kwargs)
        monkeypatch.setattr(prs, "_ancestry_backend", lambda: backend.as_tuple())
        return backend

    def _superpop_calls(self, backend):
        return [c for c in backend.calls if c.get("resolution") == "superpop"]

    def _primary(self, superpopulation="EUR", probabilities=None, coverage=0.97):
        return _inference(
            52_000,
            coverage,
            superpopulation=superpopulation,
            confidence=0.7,
            probabilities=probabilities
            if probabilities is not None
            else {"EUR": 0.7, "AMR": 0.3},
        )

    def test_a_second_gated_panel_is_fused(self, settings, monkeypatch, tmp_path):
        backend = self._backend(
            monkeypatch,
            self._primary(),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.8, "AMR": 0.2})},
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {"1000g": "EUR", "hgdp_1kg": "EUR"}
        assert result.panel == "1000g+hgdp_1kg"
        # Agreement sharpens a product-of-experts, so the fused posterior sits
        # above either panel's own. Nothing gates on it, which is why that is
        # allowed to happen.
        assert result.confidence > 0.8
        # Coverage and the variant count stay the primary panel's: they are
        # per-model diagnostics, and each fused panel cleared the gate itself.
        assert result.coverage == pytest.approx(0.97)
        assert result.n_variants_used == 52_000
        assert [c["panel"] for c in self._superpop_calls(backend)] == [
            "1000g",
            "hgdp_1kg",
        ]

    def test_a_panel_below_its_own_gate_does_not_vote(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        """The vote that would have flipped the call, from a panel observing 30%.

        An ungated second panel is the centroid collapse again, once per model:
        confident, wrong, and now outvoting a call that was properly covered.
        """
        self._backend(
            monkeypatch,
            self._primary(),
            panels={
                "hgdp_1kg": _hgdp("AMR", {"AMR": 0.95, "EUR": 0.05}, coverage=0.30)
            },
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {
            "1000g": "EUR",
            "hgdp_1kg": prs.PANEL_DROPPED,
        }
        assert result.panel == "1000g"
        assert result.confidence == pytest.approx(0.7)
        assert "hgdp_1kg" in caplog.text

    def test_a_panel_with_no_model_on_disk_is_skipped(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        """The normal state of a machine that has not fetched the extra models."""
        self._backend(monkeypatch, self._primary())
        with caplog.at_level(logging.INFO, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {}
        assert "--what ancestry" in caplog.text

    def test_every_panel_call_carries_the_load_bearing_kwargs(
        self, settings, monkeypatch, tmp_path
    ):
        backend = self._backend(
            monkeypatch,
            self._primary(),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.8, "AMR": 0.2})},
        )
        prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        calls = self._superpop_calls(backend)
        assert len(calls) == 2
        for call in calls:
            assert call["assume_homref_absent"] is False
            assert call["build"] == "GRCh38"

    def test_each_panel_restores_homref_against_its_own_sites(
        self, settings, monkeypatch, tmp_path
    ):
        """Restoration names the model's own ALT, so it must be redone per panel.

        Chaining one panel's restored frame into the next hands the second panel
        the first one's allele at every shared site, which fails its allele match
        and scores the site missing — a silent coverage drop, not an error.
        """
        backend = self._backend(
            monkeypatch,
            self._primary(),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.8, "AMR": 0.2})},
            genotypes=pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [100],
                    "ref": ["A"],
                    "alt": ["."],
                    "GT": ["0/0"],
                }
            ),
            panel_sites={
                "hgdp_1kg": pl.DataFrame(
                    {"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["T"]}
                )
            },
        )
        prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert backend.frames_by_panel["1000g"]["alt"].to_list() == ["G"]
        assert backend.frames_by_panel["hgdp_1kg"]["alt"].to_list() == ["T"]

    def test_a_refused_broad_gate_never_reaches_a_second_panel(
        self, settings, monkeypatch, tmp_path
    ):
        """Same ordering rule as the fine call: no refinement of a refused call."""
        backend = self._backend(
            monkeypatch,
            self._primary(coverage=0.26),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.8, "AMR": 0.2})},
        )
        assert prs.infer_ancestry(tmp_path / "s.vcf.gz", settings) is None
        assert len(backend.calls) == 1

    def test_panels_that_disagree_are_fused_rather_than_one_being_preferred(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        self._backend(
            monkeypatch,
            self._primary(
                superpopulation="AMR", probabilities={"AMR": 0.6, "EUR": 0.4}
            ),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.9, "AMR": 0.1})},
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {"1000g": "AMR", "hgdp_1kg": "EUR"}
        assert "disagree" in caplog.text
        # Disagreement flattens the posterior, so the fused number sits below the
        # confident panel's — the honest direction for a contested call.
        assert result.confidence < 0.9

    def test_a_panel_without_a_posterior_is_not_fused(
        self, settings, monkeypatch, tmp_path
    ):
        """Nothing to fuse against, so the second panel is never even loaded."""
        backend = self._backend(
            monkeypatch,
            self._primary(probabilities={}),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.8, "AMR": 0.2})},
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {}
        assert len(self._superpop_calls(backend)) == 1

    def test_a_label_outside_the_canonical_five_is_not_fused(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        """The installed hgdp_1kg model labels references MID, which 1000G has no

        equivalent for. just-prs drops it and renormalizes, so a call sitting
        entirely in MID arrives as a flat vote — indistinguishable from a panel
        that abstained. Skipping it visibly is the difference.
        """
        self._backend(
            monkeypatch,
            self._primary(),
            panels={"hgdp_1kg": _hgdp("MID", {"MID": 0.9})},
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {}
        assert "MID" in caplog.text

    def test_a_synonym_is_not_a_disagreement(
        self, settings, monkeypatch, tmp_path, caplog
    ):
        """hgdp_1kg calls Central/South Asia CSA where 1000 Genomes calls it SAS.

        Read raw, two panels giving the same answer would be logged and reported
        as a disagreement.
        """
        self._backend(
            monkeypatch,
            self._primary(
                superpopulation="SAS", probabilities={"SAS": 0.7, "EUR": 0.3}
            ),
            panels={"hgdp_1kg": _hgdp("CSA", {"CSA": 0.85, "EUR": 0.15})},
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.prs"):
            result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "SAS"
        assert result.panel_superpopulations == {"1000g": "SAS", "hgdp_1kg": "SAS"}
        assert "disagree" not in caplog.text

    def test_no_extra_panels_configured_keeps_the_single_panel_call(
        self, monkeypatch, tmp_path
    ):
        settings = Settings(ancestry_consensus_panels=())
        backend = self._backend(
            monkeypatch,
            self._primary(),
            panels={"hgdp_1kg": _hgdp("AMR", {"AMR": 0.9, "EUR": 0.1})},
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.panel_superpopulations == {}
        assert len(self._superpop_calls(backend)) == 1

    def test_the_fine_call_is_checked_against_the_fused_label(
        self, settings, monkeypatch, tmp_path
    ):
        """Consensus first, then the fine label — the ordering matters.

        Checked against the primary panel's outvoted AMR call instead, a correct
        EUR fine label would be thrown away as a super-population mismatch.
        """
        self._backend(
            monkeypatch,
            self._primary(
                superpopulation="AMR", probabilities={"AMR": 0.6, "EUR": 0.4}
            ),
            panels={"hgdp_1kg": _hgdp("EUR", {"EUR": 0.9, "AMR": 0.1})},
            fine=_fine_inference("GBR", superpopulation="EUR"),
        )
        result = prs.infer_ancestry(tmp_path / "s.vcf.gz", settings)
        assert result.superpopulation == "EUR"
        assert result.fine_population == "GBR"


class TestMissingCoverageFieldsAreLoud:
    """The bug that made every ancestry call vanish, and its guard.

    `PRSCatalog.infer_sample_ancestry` returns a `SampleAncestry`, which has
    neither `coverage` nor `n_variants_used`. Read through `_attr` those
    defaulted to 0.0 and 0, so a perfectly good inference was discarded as
    zero-evidence — and the log said "matched no model variants", pointing at
    the data rather than at the wiring.
    """

    def test_object_without_coverage_raises_rather_than_defaulting(self):
        without = SimpleNamespace(
            superpopulation="EUR", confidence=0.9, probabilities={}, panel="1000g"
        )
        with pytest.raises(prs.ScoringError, match="coverage"):
            prs.to_ancestry_result(without, "1000g")

    def test_a_real_zero_still_passes_through(self):
        """A genuine 0.0 must stay distinguishable from an absent field."""
        result = prs.to_ancestry_result(_inference(0, 0.0), "1000g")
        assert result.coverage == 0.0
        assert result.n_variants_used == 0


class TestHomRefRestoration:
    """`ALT='.'` is an assayed homozygous-reference call, not missing data.

    just-prs identifies a model site by its ALT allele, so `.` fails the match
    and the site scores missing. On the real export that discarded 5,365 of the
    14,027 covered model sites, dropping coverage from 26% to 16%.
    """

    SITES = pl.DataFrame(
        {
            "chrom": ["1", "1", "1", "2"],
            "pos": [100, 200, 300, 400],
            "ref": ["A", "C", "T", "G"],
            "alt": ["G", "T", "A", "C"],
        }
    )

    def _restore(self, genotypes):
        return prs._restore_homref_sites(genotypes.lazy(), self.SITES).collect()

    def test_assayed_homref_takes_the_model_alt(self):
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [100],
                    "ref": ["A"],
                    "alt": ["."],
                    "GT": ["0/0"],
                }
            )
        )
        assert out["alt"].to_list() == ["G"]

    def test_phased_homref_is_restored_too(self):
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [200],
                    "ref": ["C"],
                    "alt": ["."],
                    "GT": ["0|0"],
                }
            )
        )
        assert out["alt"].to_list() == ["T"]

    def test_no_call_is_left_missing(self):
        """The trap: `compute_dosage_expr` maps a no-call to dosage 0, not to
        missing. Restoring './.' would assert homozygous-reference at a position
        the array failed to read."""
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [300],
                    "ref": ["T"],
                    "alt": ["."],
                    "GT": ["./."],
                }
            )
        )
        assert out["alt"].to_list() == ["."]

    def test_polymorphic_rows_are_untouched(self):
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["1"],
                    "pos": [100],
                    "ref": ["A"],
                    "alt": ["G"],
                    "GT": ["0/1"],
                }
            )
        )
        assert out["alt"].to_list() == ["G"]

    def test_site_absent_from_the_model_is_untouched(self):
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["9"],
                    "pos": [999],
                    "ref": ["A"],
                    "alt": ["."],
                    "GT": ["0/0"],
                }
            )
        )
        assert out["alt"].to_list() == ["."]

    def test_chr_prefixed_contigs_still_join(self):
        """The model uses bare contig names; an ingested VCF may use either."""
        out = self._restore(
            pl.DataFrame(
                {
                    "chrom": ["chr1"],
                    "pos": [100],
                    "ref": ["A"],
                    "alt": ["."],
                    "GT": ["0/0"],
                }
            )
        )
        assert out["alt"].to_list() == ["G"]


class TestExplicitIds:
    def test_explicit_ids_do_not_touch_the_catalogue(self, settings, monkeypatch):
        catalog = use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(settings, pgs_ids=["PGS000004"], trait_query="ignored")
        assert ids == ["PGS000004"]
        assert catalog.queries == []

    def test_explicit_ids_survive_array_ready_filtering(self, settings, monkeypatch):
        """An ID the user named is computed even if the catalogue calls it unsuitable."""
        use_catalog(monkeypatch, lazyframe())
        ids = prs.select_scores(settings, pgs_ids=["PGS000014"], array_ready_only=True)
        assert ids == ["PGS000014"]

    def test_neither_ids_nor_trait_is_an_error(self, settings):
        with pytest.raises(prs.ScoringError, match="entire"):
            prs.select_scores(settings)

    def test_covered_does_not_require_a_trait(self, settings, monkeypatch):
        use_catalog(monkeypatch, covered_frame())
        assert prs.select_scores(settings, covered=True)


class TestMafFilledVariantsAreNotCoverage:
    """A MAF-filled variant is the population mean, not this person's genotype.

    Numbers below are PGS003333 from the first real 677K run: 1,088,415 of
    1,088,415 variants matched, 100% weight-mass coverage, 633,255 filled, shown
    as a fully-covered `high`-confidence score. (The percentile value here is
    synthetic; the real one is scrubbed per the #52 rule.)
    """

    def finding(self, **overrides) -> PRSFinding:
        base = dict(
            pgs_id="PGS003333",
            trait="Genome-wide model",
            score=1.0,
            percentile=0.0,
            ancestry_used="EUR",
            variants_total=1_088_415,
            variants_matched=1_088_415,
            variants_maf_filled=633_255,
            weight_mass_coverage=1.0,
            effective_coverage=1.0,
        )
        return PRSFinding(**{**base, **overrides})

    def result(self, *findings) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            prs=list(findings),
        )

    def test_measured_fraction_excludes_filled_variants(self):
        assert self.finding().measured_fraction == pytest.approx(0.418, abs=1e-3)

    def test_majority_filled_score_is_withheld(self):
        """The bug: 100% weight-mass coverage let it straight through the gate."""
        result = self.result(self.finding())
        assert result.reportable_prs(0.8, 0.8) == []

    def test_weight_mass_gate_alone_would_have_passed_it(self):
        """Pins that the new floor, not the old one, is doing the work."""
        result = self.result(self.finding())
        assert len(result.reportable_prs(0.8, 0.0)) == 1

    def test_majority_filled_score_is_not_high_confidence(self):
        assert self.finding().confidence is Confidence.LOW

    def test_a_modest_fill_is_still_reportable(self):
        """PGS000125 as actually observed: 8 of 80 filled, and genuinely fine."""
        good = self.finding(
            pgs_id="PGS000125",
            percentile=3.1,
            variants_total=80,
            variants_matched=80,
            variants_maf_filled=8,
        )
        assert good.measured_fraction == pytest.approx(0.9)
        assert good.confidence is Confidence.HIGH
        assert len(self.result(good).reportable_prs(0.8, 0.8)) == 1

    def test_unfilled_score_is_unaffected(self):
        plain = self.finding(
            variants_total=100, variants_matched=95, variants_maf_filled=0
        )
        assert plain.measured_fraction == pytest.approx(0.95)

    def test_missing_variant_counts_withhold(self):
        """Issue #57: "left to the weight-mass gate" meant "left to nothing".

        This finding has perfect weight-mass coverage and no counts at all, and
        used to pass both floors. A weight-mass figure cannot see a filled or
        assumed variant, so on its own it was never a second floor.
        """
        bare = PRSFinding(
            pgs_id="PGS1", score=1.0, percentile=90.0, weight_mass_coverage=1.0
        )
        assert bare.measured_fraction == 0.0
        assert self.result(bare).reportable_prs(0.8, 0.8) == []

    def test_filled_exceeding_matched_fails_safe(self):
        """A future just-prs counting fills outside `matched` must withhold, not pass."""
        odd = self.finding(variants_matched=10, variants_maf_filled=50)
        assert odd.measured_fraction == 0.0


class TestAssumedHomRefIsNotMeasured:
    """A site absent from the file is untyped, not homozygous reference.

    `variants_matched` is `observed_called + variants_assumed_hom_ref +
    variants_maf_filled`, and the scoring path has no `assume_homref_absent`
    switch, so subtracting here is the only correction available. Same
    misreading as issues #6 and #11, one layer down.
    """

    def finding(self, **overrides) -> PRSFinding:
        base = dict(
            pgs_id="PGS9",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            variants_total=1000,
            variants_matched=1000,
            variants_maf_filled=0,
            variants_assumed_hom_ref=0,
            weight_mass_coverage=1.0,
            effective_coverage=1.0,
        )
        return PRSFinding(**{**base, **overrides})

    def result(self, *findings) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            prs=list(findings),
        )

    def test_assumed_hom_ref_is_excluded_from_measured(self):
        f = self.finding(variants_assumed_hom_ref=600)
        assert f.measured_fraction == pytest.approx(0.4)

    def test_a_score_padded_with_assumptions_is_withheld(self):
        """The gap #5 left open: no fills at all, but 60% never read."""
        f = self.finding(variants_assumed_hom_ref=600)
        assert self.result(f).reportable_prs(0.8, 0.8) == []

    def test_subtracting_fills_alone_would_have_passed_it(self):
        """Pins that the assumed-hom-ref term, not the fill term, does the work."""
        f = self.finding(variants_assumed_hom_ref=600)
        without = (f.variants_matched - f.variants_maf_filled) / f.variants_total
        assert without == pytest.approx(1.0)
        assert f.measured_fraction == pytest.approx(0.4)

    def test_both_categories_subtract_together(self):
        f = self.finding(variants_maf_filled=200, variants_assumed_hom_ref=300)
        assert f.measured_fraction == pytest.approx(0.5)

    def test_proxied_variants_still_count_as_measured(self):
        """A proxy is read off this person's DNA in high LD; a fill is not."""
        f = self.finding(variants_proxied=400)
        assert f.measured_fraction == pytest.approx(1.0)
        assert len(self.result(f).reportable_prs(0.8, 0.8)) == 1

    def test_assumptions_exceeding_matched_fails_safe(self):
        f = self.finding(variants_matched=10, variants_assumed_hom_ref=50)
        assert f.measured_fraction == 0.0


class TestConfidenceCapMatchesTheReportGate:
    """Lowering the gate must surface more scores, not better-looking ones.

    The cap was a hardcoded 0.5 while the gate defaulted to 0.8 (issue #25), so
    a score between the two was invisible at defaults and came back badged
    `high` the moment someone lowered `min_measured_fraction` to see it.
    """

    def finding(self, **overrides) -> PRSFinding:
        base = dict(
            pgs_id="PGS25",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            variants_total=1000,
            variants_matched=1000,
            variants_maf_filled=350,
            variants_assumed_hom_ref=0,
            weight_mass_coverage=1.0,
            effective_coverage=1.0,
        )
        return PRSFinding(**{**base, **overrides})

    def result(self, *findings) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            prs=list(findings),
        )

    def test_score_below_the_floor_is_capped_even_at_full_weight_mass(self):
        f = self.finding()
        assert f.measured_fraction == pytest.approx(0.65)
        assert f.confidence is Confidence.LOW

    def test_lowering_the_gate_surfaces_it_without_promoting_it(self, monkeypatch):
        """Mirrors a real caller: lower the module-level settings singleton
        the way an env var would, then pass that same value into
        `reportable_prs` the way `report.py` does. If the confidence cap ever
        started tracking the live setting instead of the fixed constant, this
        is what would catch it -- a literal 0.5 passed only as a function
        argument would not."""
        from gene_analyser import config as config_module

        f = self.finding()
        result = self.result(f)
        assert (
            result.reportable_prs(0.8, config_module.settings.min_measured_fraction)
            == []
        )

        monkeypatch.setattr(config_module.settings, "min_measured_fraction", 0.5)
        surfaced = result.reportable_prs(
            0.8, config_module.settings.min_measured_fraction
        )
        assert len(surfaced) == 1
        assert surfaced[0].confidence is Confidence.LOW

    def test_the_cap_and_the_gate_default_are_one_number(self):
        assert Settings().min_measured_fraction == models.MIN_MEASURED_FRACTION
        assert Settings().min_ancestry_coverage == models.MIN_ANCESTRY_COVERAGE
        assert Settings().ancestry_consensus_panels == ()

    def test_ancestry_is_reliable_uses_coverage_floor(self):
        assert not models.AncestryResult(
            panel="1000g", superpopulation="EUR", confidence=1.0, coverage=0.5
        ).is_reliable
        assert models.AncestryResult(
            panel="1000g", superpopulation="EUR", confidence=0.0, coverage=0.8
        ).is_reliable

    def test_a_score_at_the_floor_is_not_capped(self):
        f = self.finding(variants_maf_filled=200, variants_assumed_hom_ref=0)
        assert f.measured_fraction == pytest.approx(0.8)
        assert f.confidence is Confidence.HIGH

    def test_the_cap_only_lowers_never_raises(self):
        f = self.finding(
            variants_maf_filled=0,
            variants_assumed_hom_ref=0,
            weight_mass_coverage=0.3,
            effective_coverage=0.3,
        )
        assert f.measured_fraction == pytest.approx(1.0)
        assert f.confidence is Confidence.UNRELIABLE


class TestUngradeableScoresAreWithheld:
    """Issue #57: a score nobody can grade must not be shown.

    A result that still arrives with `weight_mass_coverage=None` (or no
    variant counts) cannot be graded. The gate skipped the weight-mass floor
    when the figure was None, `measured_fraction` treated absent counts as
    fully measured, and `confidence` fell back to the raw variant match rate —
    so the scores with the least evidence behind them were the ones that
    sailed through with a badge.

    just-prs 0.7.7's `compute_prs_batch` does emit those numbers; this class
    still pins the None path, which must keep withholding whatever the
    source kind. `cli.run` still never sends a vendor export to the VCF
    scorer (#28) — see `TestRunRouting` in tests/test_cli.py.
    """

    def result(self, *findings) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            prs=list(findings),
        )

    def vcf_style(self, **overrides) -> PRSFinding:
        """What `to_prs_finding` produces from a plain VCF `PRSResult`."""
        base = dict(
            pgs_id="PGS000018",
            trait="Coronary artery disease",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            variants_total=100,
            variants_matched=95,
            match_rate=0.95,
        )
        return PRSFinding(**{**base, **overrides})

    def test_a_vcf_style_score_carries_no_diagnostics(self):
        f = self.vcf_style()
        assert f.weight_mass_coverage is None
        assert f.has_coverage_diagnostics is False

    def test_missing_weight_mass_is_withheld(self):
        assert self.result(self.vcf_style()).reportable_prs(0.8, 0.8) == []

    def test_missing_variant_counts_are_withheld(self):
        f = self.vcf_style(
            variants_total=0, variants_matched=0, weight_mass_coverage=1.0
        )
        assert self.result(f).reportable_prs(0.8, 0.8) == []

    def test_lowering_both_floors_does_not_surface_it(self):
        """The gate is on the evidence existing, not on where the bar sits.

        Lowering `min_measured_fraction` is a decision to see poorly-measured
        scores. It is not a decision to see ungradeable ones, and a
        `measured_fraction` of 0.0 would clear a floor of 0.0.
        """
        assert self.result(self.vcf_style()).reportable_prs(0.0, 0.0) == []

    def test_it_is_not_graded_on_its_match_rate(self):
        """95% of variants matched used to read as `high`."""
        assert self.vcf_style().confidence is Confidence.UNRELIABLE

    def test_a_fully_diagnosed_score_still_passes(self):
        """The fix withholds the ungradeable, not the merely imperfect."""
        f = self.vcf_style(weight_mass_coverage=0.95, variants_maf_filled=5)
        assert f.has_coverage_diagnostics is True
        assert len(self.result(f).reportable_prs(0.8, 0.8)) == 1
        assert f.confidence is Confidence.HIGH

    def test_it_is_counted_as_withheld_not_silently_dropped(self, settings):
        """A vanished score and a withheld one look identical to a reader
        unless the count moves."""
        from gene_analyser.report import build_context

        context = build_context(self.result(self.vcf_style()), settings)
        assert context["prs"] == []
        assert context["suppressed_prs"] == 1


class TestEffectiveCoverageAbsentIsNotZero:
    """Issue #90: the VCF scorer never reports `effective_coverage`.

    Coercing that absence to 0.0 wrote `"effective_coverage": 0.0` into
    prs.json beside an 86% weight-mass coverage, which reads as a score with
    no coverage at all sitting next to a healthy one. Nothing grades on the
    field (issue #57), so this is about what lands on disk: absent must be
    distinguishable from zero, the same distinction `ChromosomeImputationQC`
    draws (issue #47).
    """

    def vcf_result(self) -> SimpleNamespace:
        """A plain `PRSResult` shape: no array-scorer coverage fields."""
        return SimpleNamespace(
            pgs_id="PGS000018",
            score=1.0,
            variants_total=100,
            variants_matched=95,
            match_rate=0.95,
        )

    def test_unreported_coverage_stays_none(self):
        finding = prs.to_prs_finding(
            self.vcf_result(), origin=models.GenotypeOrigin.IMPUTED
        )
        assert finding.effective_coverage is None

    def test_none_lands_in_the_artifact_as_null_not_zero(self):
        """prs.json is written via `atomicio.write_models`, which dumps each
        finding with `model_dump(mode="json")`."""
        finding = prs.to_prs_finding(
            self.vcf_result(), origin=models.GenotypeOrigin.IMPUTED
        )
        assert finding.model_dump(mode="json")["effective_coverage"] is None

    def test_a_reported_figure_survives(self):
        result = self.vcf_result()
        result.effective_coverage = 0.73
        finding = prs.to_prs_finding(result, origin=models.GenotypeOrigin.MEASURED)
        assert finding.effective_coverage == pytest.approx(0.73)

    def test_an_old_artifact_with_zero_still_loads(self):
        """prs.json files written before this change carry 0.0, not null."""
        finding = PRSFinding(pgs_id="PGS1", score=1.0, effective_coverage=0.0)
        assert finding.effective_coverage == 0.0


class TestAScorelessResultIsRefused:
    """Issue #93: absent must never be indistinguishable from zero.

    just-prs declares `score` required, so a result arriving without one is a
    wiring error, not a data condition. The old `default=0.0` fabricated a
    real-looking score, and `apply_ancestry_percentiles` then graded the
    fabrication against a genuine reference distribution.
    """

    def result(self, **fields) -> SimpleNamespace:
        base = dict(pgs_id="PGS000018", variants_total=100, variants_matched=95)
        return SimpleNamespace(**{**base, **fields})

    def test_a_missing_score_raises_instead_of_scoring_zero(self):
        with pytest.raises(prs.ScoringError, match="score"):
            prs.to_prs_finding(self.result(), origin=models.GenotypeOrigin.IMPUTED)

    def test_a_none_score_raises_and_names_the_score(self):
        with pytest.raises(prs.ScoringError, match="PGS000018"):
            prs.to_prs_finding(
                self.result(score=None), origin=models.GenotypeOrigin.IMPUTED
            )

    def test_a_genuine_zero_score_is_a_value_not_an_absence(self):
        finding = prs.to_prs_finding(
            self.result(score=0.0), origin=models.GenotypeOrigin.IMPUTED
        )
        assert finding.score == 0.0


class TestAbsoluteRiskUnitsFollowTheFieldName:
    """Issue #94: the magnitude heuristic (raw <= 1.0 means fraction) misread
    percent-scale values below 1 -- a genuine 0.4% became 40%, a hundredfold
    overstatement for exactly the rare-disease risks where it matters most.

    just-prs's `AbsoluteRisk.absolute_risk` is documented as a probability
    ("0.18 = 18% lifetime risk"); only a field literally named `risk_percent`
    is already a percent, and no magnitude can tell the two apart.
    """

    def finding(self, **absolute_fields) -> PRSFinding:
        result = SimpleNamespace(
            pgs_id="PGS000018",
            score=1.0,
            absolute_risk=SimpleNamespace(**absolute_fields),
        )
        return prs.to_prs_finding(result, origin=models.GenotypeOrigin.IMPUTED)

    def test_a_probability_is_scaled_to_percent(self):
        assert self.finding(absolute_risk=0.18).absolute_risk_pct == pytest.approx(18.0)

    def test_a_rare_disease_probability_stays_small(self):
        assert self.finding(absolute_risk=0.004).absolute_risk_pct == pytest.approx(0.4)

    def test_a_percent_named_field_is_never_rescaled(self):
        """The core of #94: 0.4 in a field named risk_percent means 0.4%."""
        assert self.finding(risk_percent=0.4).absolute_risk_pct == pytest.approx(0.4)

    def test_one_means_certainty_as_a_probability_and_one_percent_as_a_percent(self):
        assert self.finding(absolute_risk=1.0).absolute_risk_pct == pytest.approx(100.0)
        assert self.finding(risk_percent=1.0).absolute_risk_pct == pytest.approx(1.0)

    def test_no_absolute_risk_stays_none(self):
        result = SimpleNamespace(pgs_id="PGS1", score=1.0)
        finding = prs.to_prs_finding(result, origin=models.GenotypeOrigin.IMPUTED)
        assert finding.absolute_risk_pct is None

    def test_just_prs_own_percent_named_field_is_read_as_an_alias(self):
        """`enrich.py` writes `absolute_risk_percent`, not `risk_percent` -- the
        name this pipeline reads must not shadow the alias."""
        assert self.finding(
            absolute_risk_percent=0.4
        ).absolute_risk_pct == pytest.approx(0.4)


class TestAbsoluteRiskIsDroppedWhenThePercentileIsRewritten:
    """Issue #45. just-prs derives an absolute risk from the z-score of the
    percentile it was computed for. `apply_ancestry_percentiles` replaces that
    percentile with one matched to the sample's own super-population, so a risk
    figure computed for the old percentile must not survive to be printed
    beside the new one -- the same reasoning that already clears `z_score`.
    """

    def _findings(self) -> list[PRSFinding]:
        return [
            PRSFinding(
                pgs_id="PGS_MATCHED", score=1.0, percentile=50.0, absolute_risk_pct=12.0
            ),
            PRSFinding(
                pgs_id="PGS_NO_MATCH",
                score=1.0,
                percentile=50.0,
                absolute_risk_pct=12.0,
            ),
        ]

    def test_matched_percentile_clears_the_stale_risk_figure(self, monkeypatch):
        import just_prs

        findings = self._findings()

        def fake_ancestry_percentile(
            *, prs_score, pgs_id, superpopulation, distributions_lf
        ):
            return 77.0 if pgs_id == "PGS_MATCHED" else None

        monkeypatch.setattr(just_prs, "ancestry_percentile", fake_ancestry_percentile)

        class Cat:
            def reference_distributions(self, panel="1000g"):
                return object()

        monkeypatch.setattr(prs, "_catalog", lambda _s: Cat())

        settings = Settings()
        ancestry = models.AncestryResult(
            panel="1000g", superpopulation="EUR", confidence=1.0, coverage=0.98
        )
        result = prs.apply_ancestry_percentiles(findings, ancestry, settings)

        matched = next(f for f in result if f.pgs_id == "PGS_MATCHED")
        unmatched = next(f for f in result if f.pgs_id == "PGS_NO_MATCH")
        assert matched.percentile == pytest.approx(77.0)
        assert matched.absolute_risk_pct is None
        assert unmatched.percentile == pytest.approx(50.0)
        assert unmatched.absolute_risk_pct == pytest.approx(12.0)

    def test_no_ancestry_clears_nothing(self):
        findings = self._findings()
        settings = Settings()
        result = prs.apply_ancestry_percentiles(findings, None, settings)
        assert all(f.absolute_risk_pct == pytest.approx(12.0) for f in result)


class TestTraitNamesAreFilledIn:
    """`compute_array_prs` returns no trait_reported, so the table read
    `PGS000125 (PGS000125)` on the default no-imputation path."""

    class Catalog:
        def __init__(self, rows: dict, raises: set[str] | None = None):
            self.rows = rows
            self.raises = raises or set()
            self.asked: list[str] = []

        def score_info_row(self, pgs_id: str):
            self.asked.append(pgs_id)
            if pgs_id in self.raises:
                raise RuntimeError("no metadata cached")
            return self.rows.get(pgs_id)

    def use(self, monkeypatch, catalog):
        monkeypatch.setattr(prs, "_catalog", lambda _settings: catalog)
        return catalog

    def finding(self, pgs_id="PGS000125", trait=None) -> PRSFinding:
        return PRSFinding(pgs_id=pgs_id, trait=trait, score=1.0)

    def test_missing_name_is_resolved(self, settings, monkeypatch):
        self.use(
            monkeypatch,
            self.Catalog({"PGS000125": {"trait_reported": "Type 2 diabetes (T2D)"}}),
        )
        out = prs.fill_trait_names([self.finding()], settings)
        assert out[0].trait == "Type 2 diabetes (T2D)"

    def test_existing_name_is_not_overwritten(self, settings, monkeypatch):
        catalog = self.use(
            monkeypatch, self.Catalog({"PGS1": {"trait_reported": "From catalogue"}})
        )
        out = prs.fill_trait_names(
            [self.finding("PGS1", trait="Already set")], settings
        )
        assert out[0].trait == "Already set"
        assert catalog.asked == []

    def test_a_failed_lookup_leaves_the_id_fallback(self, settings, monkeypatch):
        self.use(monkeypatch, self.Catalog({}, raises={"PGS000125"}))
        out = prs.fill_trait_names([self.finding()], settings)
        assert out[0].trait is None

    def test_an_unknown_id_leaves_the_id_fallback(self, settings, monkeypatch):
        self.use(monkeypatch, self.Catalog({}))
        assert prs.fill_trait_names([self.finding()], settings)[0].trait is None

    def test_one_bad_lookup_does_not_stop_the_others(self, settings, monkeypatch):
        self.use(
            monkeypatch,
            self.Catalog(
                {"PGS000011": {"trait_reported": "Coronary artery disease"}},
                raises={"PGS000125"},
            ),
        )
        out = prs.fill_trait_names(
            [self.finding("PGS000125"), self.finding("PGS000011")], settings
        )
        assert [f.trait for f in out] == [None, "Coronary artery disease"]

    def test_an_unopenable_catalogue_is_not_fatal(self, settings, monkeypatch):
        def boom(_settings):
            raise RuntimeError("catalogue missing")

        monkeypatch.setattr(prs, "_catalog", boom)
        assert prs.fill_trait_names([self.finding()], settings)[0].trait is None


class TestScoringEntryPointsNameTheirScores:
    """The helper being right is not enough — the callers must invoke it.

    `score_array` and `score_vcf` are monkeypatched everywhere else in the
    suite, so a dropped `fill_trait_names` call would not have been caught.
    """

    class Result:
        def __init__(self, pgs_id):
            self.pgs_id = pgs_id
            self.score = 1.0
            self.variants_total = 10
            self.variants_matched = 10
            self.trait_reported = None

    def catalog(self, monkeypatch):
        class Cat:
            def score_info_row(self, pgs_id):
                return {"trait_reported": f"Trait for {pgs_id}"}

        monkeypatch.setattr(prs, "_catalog", lambda _s: Cat())

    def test_score_array_names_its_findings(self, settings, monkeypatch, tmp_path):
        import just_prs

        self.catalog(monkeypatch)
        monkeypatch.setattr(
            just_prs, "ensure_scoring_file", lambda *a, **k: tmp_path / "s.txt"
        )
        monkeypatch.setattr(
            just_prs, "compute_array_prs", lambda **k: self.Result(k["pgs_id"])
        )
        out = prs.score_array(tmp_path / "a.txt", ["PGS000125"], settings)
        assert [f.trait for f in out] == ["Trait for PGS000125"]

    def test_score_vcf_names_its_findings(self, settings, monkeypatch, tmp_path):
        import just_prs

        self.catalog(monkeypatch)

        class Batch:
            results = [TestScoringEntryPointsNameTheirScores.Result("PGS000011")]
            failed_ids: list[str] = []

        monkeypatch.setattr(just_prs, "compute_prs_batch", lambda **k: Batch())
        out = prs.score_vcf(tmp_path / "v.vcf.gz", ["PGS000011"], settings)
        assert [f.trait for f in out] == ["Trait for PGS000011"]


class TestSequencedAbsenceSemantics:
    """Issue #292: a sequenced VCF is graded on both floors, not silenced.

    just-prs counts absent scoring loci with a known reference allele as
    `variants_assumed_hom_ref`. On an array that means untyped; on a
    whole-genome variant-only callset it means called-and-matched-reference.
    Crediting that category is gated on source kind *and* genotype input
    mode. MAF fills are never credited. A result with no coverage numbers
    is still withheld.
    """

    def batch_result(self, **overrides) -> SimpleNamespace:
        base = dict(
            pgs_id="PGS000001",
            trait_reported="CAD",
            score=1.0,
            percentile=90.0,
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=100,
            variants_assumed_hom_ref=60,
            variants_maf_filled=0,
            genotype_input_mode="variant_only",
        )
        return SimpleNamespace(**{**base, **overrides})

    def stub_batch(self, monkeypatch, result):
        import just_prs

        class Batch:
            results = [result]
            failed_ids: list[str] = []

        monkeypatch.setattr(just_prs, "compute_prs_batch", lambda **k: Batch())
        monkeypatch.setattr(prs, "fill_trait_names", lambda findings, _s: findings)

    def score(self, monkeypatch, tmp_path, settings, *, source_kind, result=None):
        result = result if result is not None else self.batch_result()
        self.stub_batch(monkeypatch, result)
        return prs.score_vcf(
            tmp_path / "v.vcf.gz",
            ["PGS000001"],
            settings,
            source_kind=source_kind,
        )

    def test_wgs_variant_only_credits_absent_homref(
        self, settings, monkeypatch, tmp_path
    ):
        out = self.score(monkeypatch, tmp_path, settings, source_kind=SourceKind.WGS)
        assert out[0].absent_is_homref is True
        assert out[0].measured_fraction == pytest.approx(1.0)
        assert out[0].passes_floors(0.8, 0.8) is True

    def test_unlabelled_vcf_keeps_array_subtraction(
        self, settings, monkeypatch, tmp_path
    ):
        out = self.score(monkeypatch, tmp_path, settings, source_kind=SourceKind.VCF)
        assert out[0].absent_is_homref is False
        assert out[0].measured_fraction == pytest.approx(0.4)
        assert out[0].passes_floors(0.8, 0.8) is False

    def test_exome_does_not_credit_off_target_absence(
        self, settings, monkeypatch, tmp_path
    ):
        out = self.score(monkeypatch, tmp_path, settings, source_kind=SourceKind.EXOME)
        assert out[0].absent_is_homref is False
        assert out[0].passes_floors(0.8, 0.8) is False

    def test_wgs_all_sites_does_not_credit_absence(
        self, settings, monkeypatch, tmp_path
    ):
        out = self.score(
            monkeypatch,
            tmp_path,
            settings,
            source_kind=SourceKind.WGS,
            result=self.batch_result(genotype_input_mode="all_sites"),
        )
        assert out[0].absent_is_homref is False
        assert out[0].measured_fraction == pytest.approx(0.4)
        assert out[0].passes_floors(0.8, 0.8) is False

    def test_maf_fills_are_never_credited(self, settings, monkeypatch, tmp_path):
        out = self.score(
            monkeypatch,
            tmp_path,
            settings,
            source_kind=SourceKind.WGS,
            result=self.batch_result(
                variants_assumed_hom_ref=0, variants_maf_filled=60
            ),
        )
        assert out[0].absent_is_homref is True
        assert out[0].measured_fraction == pytest.approx(0.4)
        assert out[0].passes_floors(0.8, 0.8) is False

    def test_missing_weight_mass_withholds_regardless_of_kind(
        self, settings, monkeypatch, tmp_path
    ):
        for kind in (SourceKind.WGS, SourceKind.EXOME, SourceKind.VCF):
            out = self.score(
                monkeypatch,
                tmp_path,
                settings,
                source_kind=kind,
                result=self.batch_result(weight_mass_coverage=None),
            )
            assert out[0].has_coverage_diagnostics is False
            assert out[0].passes_floors(0.8, 0.8) is False

    def test_score_array_still_subtracts_assumed_hom_ref(
        self, settings, monkeypatch, tmp_path
    ):
        import just_prs

        class Result:
            pgs_id = "PGS000001"
            score = 1.0
            percentile = 90.0
            variants_total = 100
            variants_matched = 100
            variants_assumed_hom_ref = 60
            variants_maf_filled = 0
            weight_mass_coverage = 0.95
            trait_reported = "CAD"

        monkeypatch.setattr(
            just_prs, "ensure_scoring_file", lambda *a, **k: tmp_path / "s.txt"
        )
        monkeypatch.setattr(just_prs, "compute_array_prs", lambda **k: Result())
        monkeypatch.setattr(prs, "fill_trait_names", lambda findings, _s: findings)
        out = prs.score_array(tmp_path / "a.txt", ["PGS000001"], settings)
        assert out[0].absent_is_homref is False
        assert out[0].measured_fraction == pytest.approx(0.4)
        assert out[0].passes_floors(0.8, 0.8) is False

    def test_old_prs_json_loads_absent_is_homref_false(self):
        f = PRSFinding.model_validate(
            {
                "pgs_id": "PGS1",
                "score": 1.0,
                "variants_total": 100,
                "variants_matched": 100,
            }
        )
        assert f.absent_is_homref is False


class TestAncestryMismatchConfidence:
    def test_mismatched_ancestry_caps_high_confidence_at_moderate(self):
        finding = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=95.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
            ancestry_match="mismatched",
        )
        assert finding.confidence is Confidence.MODERATE

    def test_matched_ancestry_preserves_high_confidence(self):
        finding = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=95.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
            ancestry_match="matched",
        )
        assert finding.confidence is Confidence.HIGH

    def test_multi_ancestry_preserves_high_confidence(self):
        finding = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=95.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
            ancestry_match="multi",
        )
        assert finding.confidence is Confidence.HIGH

    def test_unknown_ancestry_preserves_high_confidence(self):
        finding = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=95.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
            ancestry_match="unknown",
        )
        assert finding.confidence is Confidence.HIGH


def _pair_finding(
    pgs_id: str,
    *,
    coverage: float | None,
    score: float = 1.0,
    percentile: float | None = 50.0,
    variants_total: int = 100,
    variants_matched: int = 90,
) -> PRSFinding:
    return PRSFinding(
        pgs_id=pgs_id,
        score=score,
        percentile=percentile,
        weight_mass_coverage=coverage,
        variants_total=variants_total,
        variants_matched=variants_matched,
    )


class TestScoreArrayPair:
    """Issue #290: score the merged export, fall back per-score to the primary file."""

    def _stub(self, monkeypatch, by_path):
        calls: list[dict] = []

        def fake(path, ids, settings, **kwargs):
            calls.append({"path": path, "ids": list(ids), **kwargs})
            producer = by_path[path]
            return [f for f in (producer(i) for i in ids) if f is not None]

        monkeypatch.setattr(prs, "score_array", fake)
        return calls

    def test_every_merged_finding_passing_skips_the_second_pass(
        self, settings, monkeypatch, tmp_path
    ):
        merged = tmp_path / "merged.txt"
        primary = tmp_path / "primary.txt"
        calls = self._stub(
            monkeypatch,
            {
                merged: lambda i: _pair_finding(i, coverage=0.9, score=2.0),
                primary: lambda i: _pair_finding(i, coverage=0.5, score=1.0),
            },
        )
        out = prs.score_array_pair(
            merged,
            primary,
            ["PGS000001", "PGS000002"],
            settings,
            merged_build="GRCh37",
            primary_build="GRCh37",
        )
        assert len(calls) == 1
        assert calls[0]["path"] == merged
        assert calls[0]["array_format"] == "23andme"
        assert [f.score for f in out] == [2.0, 2.0]

    def test_a_floor_fail_on_merged_keeps_the_primary_finding(
        self, settings, monkeypatch, tmp_path
    ):
        merged = tmp_path / "merged.txt"
        primary = tmp_path / "primary.txt"
        self._stub(
            monkeypatch,
            {
                merged: lambda i: _pair_finding(i, coverage=0.5, score=2.0),
                primary: lambda i: _pair_finding(i, coverage=0.9, score=1.0),
            },
        )
        out = prs.score_array_pair(
            merged,
            primary,
            ["PGS000001"],
            settings,
            merged_build="GRCh37",
            primary_build="GRCh37",
        )
        assert len(out) == 1
        assert out[0].score == 1.0
        assert out[0].weight_mass_coverage == 0.9
        assert out[0].passes_floors(
            settings.min_weight_mass_coverage, settings.min_measured_fraction
        )

    def test_extra_sites_can_lift_a_withheld_score(
        self, settings, monkeypatch, tmp_path
    ):
        merged = tmp_path / "merged.txt"
        primary = tmp_path / "primary.txt"
        self._stub(
            monkeypatch,
            {
                merged: lambda i: _pair_finding(i, coverage=0.9, score=2.0),
                primary: lambda i: _pair_finding(i, coverage=0.5, score=1.0),
            },
        )
        out = prs.score_array_pair(
            merged,
            primary,
            ["PGS000001"],
            settings,
            merged_build="GRCh37",
            primary_build="GRCh37",
        )
        assert len(out) == 1
        assert out[0].score == 2.0
        assert out[0].passes_floors(
            settings.min_weight_mass_coverage, settings.min_measured_fraction
        )
        withheld = _pair_finding("PGS000001", coverage=0.5, score=1.0)
        assert not withheld.passes_floors(
            settings.min_weight_mass_coverage, settings.min_measured_fraction
        )

    def test_a_missing_merged_finding_is_retried_on_the_primary(
        self, settings, monkeypatch, tmp_path
    ):
        merged = tmp_path / "merged.txt"
        primary = tmp_path / "primary.txt"
        calls = self._stub(
            monkeypatch,
            {
                merged: lambda i: (
                    _pair_finding(i, coverage=0.9, score=2.0)
                    if i == "PGS000001"
                    else None
                ),
                primary: lambda i: _pair_finding(i, coverage=0.85, score=1.0),
            },
        )
        out = prs.score_array_pair(
            merged,
            primary,
            ["PGS000001", "PGS000002"],
            settings,
            merged_build="GRCh37",
            primary_build="GRCh37",
        )
        assert [c["ids"] for c in calls] == [["PGS000001", "PGS000002"], ["PGS000002"]]
        assert "array_format" not in calls[1]
        assert [f.pgs_id for f in out] == ["PGS000001", "PGS000002"]
        assert [f.score for f in out] == [2.0, 1.0]

    def test_a_score_failing_both_files_is_still_returned_and_withheld(
        self, settings, monkeypatch, tmp_path
    ):
        merged = tmp_path / "merged.txt"
        primary = tmp_path / "primary.txt"
        self._stub(
            monkeypatch,
            {
                merged: lambda i: _pair_finding(i, coverage=0.4, score=2.0),
                primary: lambda i: _pair_finding(i, coverage=0.5, score=1.0),
            },
        )
        out = prs.score_array_pair(
            merged,
            primary,
            ["PGS000001"],
            settings,
            merged_build="GRCh37",
            primary_build="GRCh37",
        )
        assert len(out) == 1
        assert out[0].score == 1.0
        assert out[0].weight_mass_coverage == 0.5
        assert not out[0].passes_floors(
            settings.min_weight_mass_coverage, settings.min_measured_fraction
        )
        result = AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            prs=out,
        )
        assert (
            result.reportable_prs(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            )
            == []
        )

    def test_score_array_forwards_array_format(self, settings, monkeypatch, tmp_path):
        import just_prs

        seen: dict = {}

        class Result:
            pgs_id = "PGS000125"
            score = 1.0
            variants_total = 10
            variants_matched = 10
            trait_reported = None

        monkeypatch.setattr(
            prs,
            "_catalog",
            lambda _s: type("C", (), {"score_info_row": lambda self, i: {}})(),
        )
        monkeypatch.setattr(
            just_prs, "ensure_scoring_file", lambda *a, **k: tmp_path / "s.txt"
        )

        def fake(**k):
            seen.update(k)
            return Result()

        monkeypatch.setattr(just_prs, "compute_array_prs", fake)
        prs.score_array(
            tmp_path / "a.txt",
            ["PGS000125"],
            settings,
            array_format="23andme",
        )
        assert seen["array_format"] == "23andme"

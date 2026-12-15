"""Tests for inheritance mode resolution (issue #243).

All tests are offline and synthetic: fixture CSVs created in tmp_path,
overrides validated in place, caches cleared between tests.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from gene_analyser.inheritance import (
    UNKNOWN,
    InheritanceOverrideError,
    _clear_caches,
    load,
    load_overrides,
    lookup,
)


@pytest.fixture(autouse=True)
def clean_caches():
    _clear_caches()
    yield
    _clear_caches()


def make_clingen_csv(
    path: Path, rows: list[dict[str, str]], columns: list[str] | None = None
) -> Path:
    """Write a synthetic ClinGen CSV with metadata preamble and +++ separator."""
    if columns is None:
        columns = ["GENE SYMBOL", "MOI", "CLASSIFICATION", "DISEASE LABEL"]
    lines = [
        "ClinGen Gene-Disease Validity Curations",
        "Downloaded: 2026-09-04",
        "Total curations: 42",
        "+++",
        ",".join(f'"{c}"' for c in columns),
    ]
    for r in rows:
        row_cells = [f'"{r.get(c, "")}"' for c in columns]
        lines.append(",".join(row_cells))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestClinGenParser:
    def test_parses_a_fixture_table(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [
                {"GENE SYMBOL": "RECGENE", "MOI": "AR", "CLASSIFICATION": "Definitive"},
                {"GENE SYMBOL": "DOMGENE", "MOI": "AD", "CLASSIFICATION": "Strong"},
                {"GENE SYMBOL": "XLGENE", "MOI": "XL", "CLASSIFICATION": "Definitive"},
            ],
        )
        table = load(csv_path)
        assert table["RECGENE"].mode == "AR"
        assert table["RECGENE"].source == "ClinGen gene-disease validity (Definitive)"
        assert table["RECGENE"].plain == "autosomal recessive"

        assert table["DOMGENE"].mode == "AD"
        assert table["DOMGENE"].source == "ClinGen gene-disease validity (Strong)"
        assert table["DOMGENE"].plain == "autosomal dominant"

        assert table["XLGENE"].mode == "XL"
        assert table["XLGENE"].plain == "X-linked"

    def test_two_modes_for_one_gene_is_mixed(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [
                {"GENE SYMBOL": "MIXGENE", "MOI": "AD", "CLASSIFICATION": "Definitive"},
                {"GENE SYMBOL": "MIXGENE", "MOI": "AR", "CLASSIFICATION": "Moderate"},
            ],
        )
        res = lookup("MIXGENE", table=csv_path)
        assert res.mode == "mixed"
        assert res.plain == "more than one inheritance mode reported"
        assert "Definitive" in res.source and "Moderate" in res.source

    def test_semidominant_is_mixed(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [
                {"GENE SYMBOL": "SDGENE", "MOI": "SD", "CLASSIFICATION": "Definitive"},
            ],
        )
        res = lookup("SDGENE", table=csv_path)
        assert res.mode == "mixed"
        assert res.plain == "more than one inheritance mode reported"

    def test_unrecognised_moi_is_unknown(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [
                {"GENE SYMBOL": "UDGENE", "MOI": "UD", "CLASSIFICATION": "Definitive"},
                {"GENE SYMBOL": "BLANKGENE", "MOI": "", "CLASSIFICATION": "Definitive"},
                {
                    "GENE SYMBOL": "FREEGENE",
                    "MOI": "Complex / Multifactorial",
                    "CLASSIFICATION": "Limited",
                },
            ],
        )
        for sym in ["UDGENE", "BLANKGENE", "FREEGENE"]:
            res = lookup(sym, table=csv_path)
            assert res.mode == "unknown"
            assert res.plain == "not recorded"

    def test_column_order_independence(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [
                {
                    "GENE SYMBOL": "GENEA",
                    "MOI": "AR",
                    "CLASSIFICATION": "Definitive",
                    "DISEASE LABEL": "Disease A",
                }
            ],
            columns=["DISEASE LABEL", "CLASSIFICATION", "MOI", "GENE SYMBOL"],
        )
        res = lookup("GENEA", table=csv_path)
        assert res.mode == "AR"
        assert res.plain == "autosomal recessive"

    def test_missing_table_returns_unknown_without_raising(self, tmp_path: Path):
        missing = tmp_path / "absent.csv"
        res = lookup("ANYGENE", table=missing)
        assert res == UNKNOWN
        assert res.mode == "unknown"
        assert res.source == ""
        assert res.plain == "not recorded"

    def test_malformed_table_returns_unknown_without_raising(self, tmp_path: Path):
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text(
            "just some random text without header\nfoo,bar\n", encoding="utf-8"
        )
        res = lookup("ANYGENE", table=bad_csv)
        assert res == UNKNOWN

    def test_caching_and_cache_clearing(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        make_clingen_csv(
            csv_path,
            [{"GENE SYMBOL": "TESTA", "MOI": "AR", "CLASSIFICATION": "Definitive"}],
        )
        res1 = lookup("TESTA", table=csv_path)
        assert res1.mode == "AR"

        time.sleep(0.05)
        make_clingen_csv(
            csv_path,
            [{"GENE SYMBOL": "TESTA", "MOI": "AD", "CLASSIFICATION": "Definitive"}],
        )
        res2 = lookup("TESTA", table=csv_path)
        assert res2.mode == "AD"


class TestOverrides:
    def test_bundled_overrides_validate(self):
        panel = load_overrides()
        assert panel.name == "Inheritance overrides"
        assert len(panel.genes) == 16
        genes_dict = {g.gene: g for g in panel.genes}
        assert "CFTR" in genes_dict
        assert genes_dict["CFTR"].inheritance == "AR"
        assert "G6PD" in genes_dict
        assert genes_dict["G6PD"].inheritance == "XL"

    def test_override_wins_over_table(self, tmp_path: Path):
        csv_path = tmp_path / "clingen.csv"
        # ClinGen table says CFTR is AD (hypothetical conflict)
        make_clingen_csv(
            csv_path,
            [{"GENE SYMBOL": "CFTR", "MOI": "AD", "CLASSIFICATION": "Definitive"}],
        )
        res = lookup("CFTR", table=csv_path)
        # Override wins: CFTR must be AR
        assert res.mode == "AR"
        assert "inheritance_overrides.yaml" in res.source

    def test_invalid_override_raises(self, tmp_path: Path):
        bad_yaml = tmp_path / "bad_overrides.yaml"
        bad_yaml.write_text(
            """
name: Bad overrides
version: '2026-09-04'
notes: test
genes:
  - gene: CFTR
    inheritance: INVALID_MODE
    citation: test citation
""",
            encoding="utf-8",
        )
        with pytest.raises(InheritanceOverrideError):
            load_overrides(bad_yaml)

    def test_gene_alias_resolution(self, tmp_path: Path):
        # GBA is alias for GBA1, which is in carrier panel / inheritance overrides as AR
        res_gba = lookup("GBA")
        assert res_gba.mode == "AR"

        res_gba1 = lookup("GBA1")
        assert res_gba1.mode == "AR"

    def test_empty_or_none_symbol_returns_unknown(self):
        assert lookup(None) == UNKNOWN
        assert lookup("") == UNKNOWN
        assert lookup("   ") == UNKNOWN

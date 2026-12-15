"""Tests for the local gnomAD allele-frequency lookup (issue #4).

Everything here is offline and synthetic: a tiny bgzipped, tabix-indexed TSV
built by `conftest.write_af_table`, never a real gnomAD download.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser.gnomad import (
    MT_LABEL,
    GnomadAF,
    GnomadMT,
    GroupFrequency,
    PopulationFrequency,
)

from .conftest import write_af_table, write_gnomad_mt_vcf


class TestLookup:
    def test_row_with_positive_af_returns_an_nhomalt_and_label(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
            source="gnomAD v4.1 exomes",
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit == PopulationFrequency(
            af=0.02, an=1_400_000, nhomalt=12, label="gnomAD v4.1 exomes"
        )

    def test_key_absent_from_table_returns_none(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            assert gnomad.lookup("1", 9999, "A", "G") is None

    def test_zero_af_row_returns_a_frequency_not_none(self, tmp_path: Path):
        """The truthiness guard, and the single most important test in the file.

        A row recording `af=0.0` means gnomAD surveyed the position and never
        saw the alt allele — a real, load-bearing value, not "no data".
        """
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert hit.af == 0.0

    def test_same_position_different_alt_returns_none(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            assert gnomad.lookup("1", 1000, "A", "T") is None

    def test_same_position_different_ref_returns_none(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            assert gnomad.lookup("1", 1000, "C", "G") is None

    def test_chr_prefixed_query_resolves_against_bare_table_chrom(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            assert gnomad.lookup("chr1", 1000, "A", "G") is not None
            assert gnomad.lookup("1", 1000, "A", "G") is not None

    def test_label_comes_from_the_source_header_line(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
            source="gnomAD v4.1 exomes",
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit.label == "gnomAD v4.1 exomes"

    def test_table_with_no_source_line_still_opens(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
            source=None,
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert hit.label  # some non-empty, non-hardcoded-version label

    def test_missing_nhomalt_reads_back_as_none_not_zero(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": None,
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit.nhomalt is None

    def test_row_with_group_columns_returns_group_frequencies(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.031,
                    "an": 1_400_000,
                    "nhomalt": 12,
                    "groups": {"afr": (0.0012, 38_400), "nfe": (0.031, 1_200_000)},
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert hit.groups["afr"] == GroupFrequency(af=0.0012, an=38_400)
        assert hit.groups["nfe"] == GroupFrequency(af=0.031, an=1_200_000)

    def test_v1_seven_column_table_still_loads_with_empty_groups(self, tmp_path: Path):
        """A table built before column 8 existed must not warn or crash."""
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                }
            ],
            version=1,
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert hit.af == 0.02
        assert hit.an == 1_400_000
        assert hit.nhomalt == 12
        assert hit.groups == {}

    def test_group_af_of_zero_is_a_value_not_missing(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                    "groups": {"afr": (0.0, 38_400)},
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert "afr" in hit.groups
        assert hit.groups["afr"].af == 0.0
        assert hit.groups["afr"].an == 38_400

    def test_malformed_group_column_degrades_to_empty_without_losing_af(
        self, tmp_path: Path
    ):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 12,
                    "af_groups": "not-a-triple|afr:oops:38400|",
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert hit.af == 0.02
        assert hit.an == 1_400_000
        assert hit.nhomalt == 12
        assert hit.groups == {}

    def test_group_absent_from_the_row_is_absent_from_the_dict(self, tmp_path: Path):
        table = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.031,
                    "an": 1_400_000,
                    "nhomalt": 12,
                    "groups": {"nfe": (0.031, 1_200_000)},
                }
            ],
        )
        with GnomadAF(table) as gnomad:
            hit = gnomad.lookup("1", 1000, "A", "G")
        assert hit is not None
        assert "nfe" in hit.groups
        assert "afr" not in hit.groups
        assert hit.groups.get("afr") is None  # absent, not 0.0


class TestMitochondrialLookup:
    """gnomAD v3.1 mitochondrial sites VCF lookup (issue #244).

    Offline and synthetic: a tiny bgzipped, tabix-indexed VCF built by
    `conftest.write_gnomad_mt_vcf`, never a real gnomAD download.
    """

    def test_fixture_parses_and_lookup_returns_af_hom_an_and_label(
        self, tmp_path: Path
    ):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.02,
                    "ac_hom": 12,
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            hit = mt.lookup(1000, "A", "G")
        assert hit is not None
        # VCF INFO Float is IEEE-754 binary32, so 0.02 is not exact.
        assert hit.af_hom == pytest.approx(0.02)
        assert hit.ac_hom == 12
        assert hit.an == 56_434
        assert hit.label == "gnomAD v3.1 mtDNA"
        assert hit.label == MT_LABEL

    def test_missing_position_returns_none(self, tmp_path: Path):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.02,
                    "ac_hom": 12,
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            assert mt.lookup(9999, "A", "G") is None

    def test_same_position_different_alt_returns_none(self, tmp_path: Path):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.02,
                    "ac_hom": 12,
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            assert mt.lookup(1000, "A", "T") is None

    def test_same_position_different_ref_returns_none(self, tmp_path: Path):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.02,
                    "ac_hom": 12,
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            assert mt.lookup(1000, "C", "G") is None

    def test_zero_af_hom_row_returns_a_frequency_not_none(self, tmp_path: Path):
        """The truthiness guard, same as the nuclear table's most important test.

        A row recording `af_hom=0.0` means gnomAD surveyed the position and
        never saw a homoplasmic carrier — a real, load-bearing value, not
        "no data".
        """
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.0,
                    "ac_hom": 0,
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            hit = mt.lookup(1000, "A", "G")
        assert hit is not None
        assert hit.af_hom == 0.0
        assert hit.ac_hom == 0
        assert hit.an == 56_434

    def test_mt_contig_rather_than_chrm_still_resolves(self, tmp_path: Path):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.02,
                    "ac_hom": 12,
                    "an": 56_434,
                }
            ],
            contig="MT",
        )
        with GnomadMT(vcf) as mt:
            assert mt.lookup(1000, "A", "G") is not None

    def test_multiallelic_row_returns_the_queried_alt(self, tmp_path: Path):
        vcf = write_gnomad_mt_vcf(
            tmp_path / "mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": ("G", "T"),
                    "af_hom": (0.01, 0.0),
                    "ac_hom": (10, 0),
                    "an": 56_434,
                }
            ],
        )
        with GnomadMT(vcf) as mt:
            first = mt.lookup(1000, "A", "G")
            second = mt.lookup(1000, "A", "T")
        assert first is not None
        assert first.af_hom == pytest.approx(0.01)
        assert first.ac_hom == 10
        assert second is not None
        assert second.af_hom == 0.0
        assert second.ac_hom == 0

"""Tests for preparing a VCF that PharmCAT will actually accept.

The ingested VCF looks fine: it is sorted, it indexes, and every stage in this
project reads it happily. PharmCAT's preprocessor still dies on it, with an
`hts_idx_push` unsorted-position error naming a position nowhere near the real
cause. These tests pin the two properties that turned out to matter.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from gene_analyser.pgx import _pharmcat_contig, _usable_by_pharmcat, prepare_input

HEADER = (
    "##fileformat=VCFv4.2\n"
    "##contig=<ID=1,length=248956422>\n"
    "##contig=<ID=MT,length=16569>\n"
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
)


def write_vcf(path: Path, rows) -> Path:
    body = "".join(
        f"{c}\t{p}\t{rsid}\t{ref}\t{alt}\t.\t.\t.\tGT\t0/1\n"
        for c, p, rsid, ref, alt in rows
    )
    path.write_text(HEADER + body)
    return path


def records(path: Path) -> list[list[str]]:
    with gzip.open(path, "rt") as fh:
        return [
            line.rstrip("\n").split("\t") for line in fh if not line.startswith("#")
        ]


def headers(path: Path) -> list[str]:
    with gzip.open(path, "rt") as fh:
        return [line.rstrip("\n") for line in fh if line.startswith("#")]


class TestUsability:
    @pytest.mark.parametrize("alt", ["<INS>", "<DEL>", "<DEL>,<INS>", "A,<DEL>"])
    def test_symbolic_alleles_are_rejected(self, alt):
        """A symbolic allele names no sequence, so it cannot be normalized."""
        assert not _usable_by_pharmcat("A", alt)

    def test_n_reference_is_rejected(self):
        assert not _usable_by_pharmcat("N", "G")

    @pytest.mark.parametrize(
        "ref,alt", [("A", "G"), ("A", "."), ("AT", "A"), ("C", "T,G")]
    )
    def test_ordinary_records_are_kept(self, ref, alt):
        assert _usable_by_pharmcat(ref, alt)

    def test_non_variant_sites_are_kept(self):
        """PharmCAT needs to know a position was assayed and found reference.

        Dropping ALT="." records would make absent-because-reference
        indistinguishable from absent-because-not-assayed, which is what makes
        the caller return a confident *1/*1 from missing data.
        """
        assert _usable_by_pharmcat("A", ".")


class TestContigNaming:
    def test_plain_chromosomes_gain_the_prefix(self):
        assert _pharmcat_contig("1") == "chr1"
        assert _pharmcat_contig("X") == "chrX"

    def test_mitochondrion_becomes_chrM(self):
        """GRCh38 calls it chrM; chrMT matches nothing in the reference."""
        assert _pharmcat_contig("MT") == "chrM"
        assert _pharmcat_contig("M") == "chrM"

    def test_already_prefixed_names_are_left_alone(self):
        assert _pharmcat_contig("chr1") == "chr1"
        assert _pharmcat_contig("chrM") == "chrM"


class TestPrepareInput:
    def test_symbolic_records_are_dropped_and_counted(self, tmp_path):
        src = write_vcf(
            tmp_path / "in.vcf",
            [
                ("1", 100, "rs1", "A", "G"),
                ("1", 200, "rs2", "A", "<DEL>"),
                ("1", 300, "rs3", "N", "G"),
                ("1", 400, "rs4", "C", "T"),
            ],
        )
        out, dropped = prepare_input(src, tmp_path / "ready.vcf.gz")
        assert dropped == 2
        assert [r[2] for r in records(out)] == ["rs1", "rs4"]

    def test_contigs_are_renamed_in_records_and_header(self, tmp_path):
        src = write_vcf(
            tmp_path / "in.vcf",
            [("1", 100, "rs1", "A", "G"), ("MT", 50, "rs2", "C", "T")],
        )
        out, _ = prepare_input(src, tmp_path / "ready.vcf.gz")
        assert [r[0] for r in records(out)] == ["chr1", "chrM"]
        contigs = [h for h in headers(out) if h.startswith("##contig")]
        assert any("ID=chr1," in c for c in contigs)
        assert any("ID=chrM," in c for c in contigs)

    def test_output_is_bgzipped_and_indexed(self, tmp_path):
        """A plain gzip file indexes as nothing; PharmCAT needs a real tabix index."""
        src = write_vcf(tmp_path / "in.vcf", [("1", 100, "rs1", "A", "G")])
        out, _ = prepare_input(src, tmp_path / "ready.vcf.gz")
        assert out.exists()
        assert out.with_suffix(out.suffix + ".tbi").exists()

    def test_clean_input_drops_nothing(self, tmp_path):
        src = write_vcf(
            tmp_path / "in.vcf",
            [("1", 100, "rs1", "A", "G"), ("1", 200, "rs2", "C", ".")],
        )
        _, dropped = prepare_input(src, tmp_path / "ready.vcf.gz")
        assert dropped == 0

    def test_no_intermediate_file_is_left_behind(self, tmp_path):
        src = write_vcf(tmp_path / "in.vcf", [("1", 100, "rs1", "A", "G")])
        prepare_input(src, tmp_path / "ready.vcf.gz")
        assert not (tmp_path / "ready.vcf").exists()

    def test_gzipped_source_is_accepted(self, tmp_path):
        plain = write_vcf(tmp_path / "in.vcf", [("1", 100, "rs1", "A", "<INS>")])
        gz = tmp_path / "in2.vcf.gz"
        with gzip.open(gz, "wt") as fh:
            fh.write(plain.read_text())
        _, dropped = prepare_input(gz, tmp_path / "ready.vcf.gz")
        assert dropped == 1

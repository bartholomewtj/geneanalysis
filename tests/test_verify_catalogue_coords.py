"""Tests for the reference-base check in verify_catalogue_coords (issue #63).

Synthetic and offline: a few hundred bases written to a gzipped FASTA in a
temp directory, no `resources/`, no ClinVar, no network. The offset arithmetic
is the fragile part -- it assumes one newline per wrapped line and a fixed wrap
width -- so it is worth pinning without an 857 MB download.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import verify_catalogue_coords as verify  # noqa: E402

SEQUENCE = ("ACGTACGTTG" * 40) + "N" * 10  # 410 bases, position 401-410 unknown


class _Coords:
    def __init__(self, chrom: str, pos: int, ref: str, alt: str) -> None:
        self.chrom = chrom
        self.pos = pos
        self.ref = ref
        self.alt = alt


class _Entry:
    def __init__(
        self, rsid: str, gene: str, chrom: str, pos: int, ref: str, alt: str
    ) -> None:
        self.id = rsid
        self.gene = gene
        self.canonical_chrom = chrom
        self.grch38 = _Coords(chrom, pos, ref, alt)


@pytest.fixture
def fasta(tmp_path, monkeypatch):
    """A one-chromosome FASTA wrapped at 60, the width Ensembl ships."""
    path = tmp_path / "Homo_sapiens.GRCh38.dna.chromosome.7.fa.gz"
    body = "\n".join(SEQUENCE[i : i + 60] for i in range(0, len(SEQUENCE), 60))
    with gzip.open(path, "wt") as handle:
        handle.write(f">7 dna:chromosome chromosome:GRCh38:7:1:{len(SEQUENCE)}:1 REF\n")
        handle.write(body + "\n")
    monkeypatch.setattr(verify, "FASTA", tmp_path)
    return tmp_path


def test_reads_the_base_at_each_position(fasta):
    positions = {1, 2, 60, 61, 62, 120, 121, 400}
    found = verify._reference_bases({"7": positions})
    assert found == {("7", pos): SEQUENCE[pos - 1] for pos in positions}


def test_reads_across_a_line_boundary(fasta):
    """The base after a wrap is the one that a missing newline would skip."""
    found = verify._reference_bases({"7": {60, 61}})
    assert found[("7", 60)] == SEQUENCE[59]
    assert found[("7", 61)] == SEQUENCE[60]


def test_missing_chromosome_is_skipped_not_fatal(fasta):
    assert verify._reference_bases({"22": {1}}) == {}


def test_wrong_wrap_width_is_reported_rather_than_silently_wrong(tmp_path, monkeypatch):
    path = tmp_path / "Homo_sapiens.GRCh38.dna.chromosome.7.fa.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(">7 dna:chromosome\n")
        # Ragged lines, so an offset computed from the first one lands on a newline.
        handle.write("ACGTA\nCGT\nACGTACGTACGTACGTACGT\n")
    monkeypatch.setattr(verify, "FASTA", tmp_path)
    with pytest.raises(SystemExit, match="not wrapped"):
        verify._reference_bases({"7": {1, 9}})


def test_position_past_the_end_is_reported(fasta):
    """A coordinate off the end of the chromosome must not read as a base."""
    with pytest.raises(SystemExit, match="past the end"):
        verify._reference_bases({"7": {len(SEQUENCE) + 100}})


def test_matching_ref_is_not_a_problem():
    entry = _Entry("rs1", "GENE", "7", 1, "A", "G")
    assert verify._compare_reference(entry, "A") is None


def test_swapped_pair_is_named_as_swapped():
    entry = _Entry("rs1746048", "CXCL12", "10", 44280376, "T", "C")
    severity, message = verify._compare_reference(entry, "C")
    assert severity == "FAIL"
    assert "swapped" in message


def test_other_strand_is_named_as_a_strand_problem():
    entry = _Entry("rs2282679", "GC", "4", 71742666, "A", "C")
    severity, message = verify._compare_reference(entry, "T")
    assert severity == "FAIL"
    assert "other strand" in message
    assert "swapped" not in message


def test_neither_allele_matching_is_reported_separately():
    entry = _Entry("rs1", "GENE", "7", 1, "A", "T")
    severity, message = verify._compare_reference(entry, "G")
    assert severity == "FAIL"
    assert "neither allele" in message


def test_indels_are_left_to_clinvar():
    """A deletion's REF is a span, so the single reference base says nothing."""
    entry = _Entry("rs113993960", "CFTR", "7", 117559590, "ATCT", "A")
    assert verify._compare_reference(entry, "G") is None


def test_missing_reference_coverage_message():
    msg = verify.missing_reference_coverage_message(0)
    assert msg is not None
    assert "0 catalogue positions" in msg
    assert verify.missing_reference_coverage_message(1) is None
    assert verify.missing_reference_coverage_message(50) is None

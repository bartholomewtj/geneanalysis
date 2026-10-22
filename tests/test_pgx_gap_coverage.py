"""Tests for the PGx gap variants coverage checker (scripts/check_pgx_gap_coverage.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from check_pgx_gap_coverage import (  # noqa: E402
    GAP_VARIANTS,
    GapResult,
    check_vcf,
    clears_floor,
    format_report,
    main,
)
from gene_analyser.config import Settings  # noqa: E402

from .conftest import (  # noqa: E402
    IMPUTED_INFO_LINES,
    write_text_vcf,
    write_vcf,
)


def test_all_three_present_imputed_above_floor(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 97_579_893,
                "ref": "G",
                "alt": "C",
                "id": "rs75017182",
                "gt": "0/0",
                "info": {"IMP": True, "DR2": 0.91},
            },
            {
                "chrom": "6",
                "pos": 18_130_687,
                "ref": "T",
                "alt": "C",
                "id": "rs1142345",
                "gt": "1/1",
                "info": {"IMP": True, "DR2": 0.88},
            },
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    assert len(results) == 3
    by_rsid = {r.variant.rsid: r for r in results}
    assert by_rsid["rs1800460"].matched_by == "id"
    assert by_rsid["rs1800460"].imputed is True
    assert by_rsid["rs1800460"].dr2 == pytest.approx(0.94)
    assert clears_floor(by_rsid["rs1800460"], Settings().min_dr2) is True
    assert by_rsid["rs1800460"].records_at_site == 1
    assert by_rsid["rs1800460"].note == ""

    assert by_rsid["rs1142345"].matched_by == "id"
    assert by_rsid["rs1142345"].imputed is True
    assert by_rsid["rs1142345"].dr2 == pytest.approx(0.88)
    assert clears_floor(by_rsid["rs1142345"], Settings().min_dr2) is True
    assert by_rsid["rs1142345"].records_at_site == 1
    assert by_rsid["rs1142345"].note == ""

    assert by_rsid["rs75017182"].matched_by == "id"
    assert by_rsid["rs75017182"].imputed is True
    assert by_rsid["rs75017182"].dr2 == pytest.approx(0.91)
    assert clears_floor(by_rsid["rs75017182"], Settings().min_dr2) is True
    assert by_rsid["rs75017182"].records_at_site == 1
    assert by_rsid["rs75017182"].note == ""


def test_absent_variant(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_130_687,
                "ref": "T",
                "alt": "C",
                "id": "rs1142345",
                "gt": "0/0",
                "info": {"IMP": True, "DR2": 0.88},
            },
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    rs75 = next(r for r in results if r.variant.rsid == "rs75017182")
    assert rs75.matched_by is None
    assert rs75.dr2 is None
    assert rs75.imputed is None
    assert rs75.records_at_site == 0
    assert clears_floor(rs75, Settings().min_dr2) is None

    report = format_report(results, Settings().min_dr2)
    assert "rs75017182" in report
    assert "no" in report


def test_measured_record_header_without_dr2_or_imp(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "genotyped.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
            },
        ],
        contigs=("1", "6"),
        info_lines=(),
    )
    results = check_vcf(vcf)
    rs18 = next(r for r in results if r.variant.rsid == "rs1800460")
    assert rs18.matched_by == "id"
    assert rs18.imputed is False
    assert rs18.dr2 is None
    assert clears_floor(rs18, Settings().min_dr2) is None

    report = format_report(results, Settings().min_dr2)
    assert "measured" in report
    assert "n/a (measured)" in report


def test_imputed_below_floor(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.42},
            },
        ],
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    rs18 = next(r for r in results if r.variant.rsid == "rs1800460")
    assert rs18.imputed is True
    assert rs18.dr2 == pytest.approx(0.42)
    assert clears_floor(rs18, Settings().min_dr2) is False

    report = format_report(results, Settings().min_dr2)
    assert "0.42" in report
    assert "1 below" in report


def test_imputed_with_no_dr2(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True},
            },
        ],
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    rs18 = next(r for r in results if r.variant.rsid == "rs1800460")
    assert rs18.imputed is True
    assert rs18.dr2 is None
    assert clears_floor(rs18, Settings().min_dr2) is None

    report = format_report(results, Settings().min_dr2)
    assert "1 with no DR2" in report


def test_matched_by_id_vs_by_position(tmp_path: Path):
    vcf_id = write_vcf(
        tmp_path / "with_id.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=("6",),
        info_lines=IMPUTED_INFO_LINES,
    )
    results_id = check_vcf(vcf_id, variants=GAP_VARIANTS[:1])
    assert results_id[0].matched_by == "id"

    vcf_pos = write_vcf(
        tmp_path / "no_id.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": ".",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=("6",),
        info_lines=IMPUTED_INFO_LINES,
    )
    results_pos = check_vcf(vcf_pos, variants=GAP_VARIANTS[:1])
    assert results_pos[0].matched_by == "position"


def test_different_variant_at_coordinate(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "different.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "A",
                "alt": "G",
                "id": ".",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=("6",),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf, variants=GAP_VARIANTS[:1])
    assert results[0].matched_by is None
    assert results[0].records_at_site == 1
    assert results[0].note == "a different variant sits at this coordinate"


@pytest.mark.parametrize(
    "contig_set",
    [
        ("1", "6"),
        ("chr1", "chr6"),
    ],
)
def test_contig_naming_conventions(tmp_path: Path, contig_set: tuple[str, str]):
    c1, c6 = contig_set
    vcf = write_vcf(
        tmp_path / f"contigs_{c1}.vcf.gz",
        [
            {
                "chrom": c1,
                "pos": 97_579_893,
                "ref": "G",
                "alt": "C",
                "id": "rs75017182",
                "gt": "0/0",
                "info": {"IMP": True, "DR2": 0.91},
            },
            {
                "chrom": c6,
                "pos": 18_130_687,
                "ref": "T",
                "alt": "C",
                "id": "rs1142345",
                "gt": "1/1",
                "info": {"IMP": True, "DR2": 0.88},
            },
            {
                "chrom": c6,
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        contigs=contig_set,
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    assert len(results) == 3
    assert all(r.matched_by == "id" for r in results)
    assert all(r.imputed is True for r in results)


def test_multiallelic_alt(tmp_path: Path):
    vcf = write_text_vcf(
        tmp_path / "multiallelic.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_130_687,
                "ref": "T",
                "alt": "C,G",
                "id": ".",
                "gt": "0/1",
            }
        ],
        contigs=("6",),
    )
    results = check_vcf(vcf, variants=GAP_VARIANTS[1:2])
    assert results[0].matched_by == "position"


def test_hom_ref_site_no_alt(tmp_path: Path):
    vcf = write_text_vcf(
        tmp_path / "homref.vcf.gz",
        [
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": ".",
                "id": ".",
                "gt": "0/0",
            }
        ],
        contigs=("6",),
    )
    results = check_vcf(vcf, variants=GAP_VARIANTS[:1])
    assert results[0].matched_by == "position"
    assert results[0].note == "allele check limited to REF"


def test_output_carries_no_genotype(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    vcf = write_vcf(
        tmp_path / "sample_vcf.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 97_579_893,
                "ref": "G",
                "alt": "C",
                "id": "rs75017182",
                "gt": "0/0",
                "info": {"IMP": True, "DR2": 0.91},
            },
            {
                "chrom": "6",
                "pos": 18_130_687,
                "ref": "T",
                "alt": "C",
                "id": "rs1142345",
                "gt": "1/1",
                "info": {"IMP": True, "DR2": 0.88},
            },
            {
                "chrom": "6",
                "pos": 18_138_997,
                "ref": "C",
                "alt": "T",
                "id": "rs1800460",
                "gt": "0/1",
                "info": {"IMP": True, "DR2": 0.94},
            },
        ],
        sample="SAMPLE",
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    results = check_vcf(vcf)
    report = format_report(results, Settings().min_dr2, filename=vcf.name)
    forbidden = ["0/1", "1/1", "0|1", "1|1", "0/0", "./.", "SAMPLE", "GT"]
    for word in forbidden:
        assert (
            word not in report
        ), f"Found forbidden genotype/sample token {word!r} in report"

    ret = main([str(vcf)])
    assert ret == 0
    captured = capsys.readouterr()
    for word in forbidden:
        assert (
            word not in captured.out
        ), f"Found forbidden genotype/sample token {word!r} in stdout"
        assert (
            word not in captured.err
        ), f"Found forbidden genotype/sample token {word!r} in stderr"


def test_sample_columns_never_read_source_guard():
    script_path = (
        Path(__file__).parent.parent / "scripts" / "check_pgx_gap_coverage.py"
    )
    text = script_path.read_text(encoding="utf-8")
    assert (
        ".samples" not in text
    ), "scripts/check_pgx_gap_coverage.py must never access .samples"


def test_floor_read_from_settings_not_hardcoded(
    monkeypatch: pytest.MonkeyPatch,
):
    script_path = (
        Path(__file__).parent.parent / "scripts" / "check_pgx_gap_coverage.py"
    )
    text = script_path.read_text(encoding="utf-8")
    assert (
        "0.8" not in text
    ), "scripts/check_pgx_gap_coverage.py must not contain hardcoded '0.8'"

    monkeypatch.setenv("GENE_ANALYSER_MIN_DR2", "0.95")
    settings = Settings()
    assert settings.min_dr2 == 0.95

    res = GapResult(
        variant=GAP_VARIANTS[0],
        matched_by="id",
        dr2=0.90,
        imputed=True,
        records_at_site=1,
        note="",
    )
    assert clears_floor(res, min_dr2=settings.min_dr2) is False

    res_cleared = GapResult(
        variant=GAP_VARIANTS[0],
        matched_by="id",
        dr2=0.96,
        imputed=True,
        records_at_site=1,
        note="",
    )
    assert clears_floor(res_cleared, min_dr2=settings.min_dr2) is True


def test_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture):
    good_vcf = write_vcf(
        tmp_path / "good.vcf.gz",
        [],
        contigs=("1", "6"),
        info_lines=IMPUTED_INFO_LINES,
    )
    assert main([str(good_vcf)]) == 0

    assert main(["/nope.vcf.gz"]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "/nope.vcf.gz" in captured.err

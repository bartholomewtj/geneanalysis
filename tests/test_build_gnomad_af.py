"""Tests for scripts/build_gnomad_af.py (issue #4's build half).

Everything here is offline and synthetic: tiny bgzipped, tabix-indexed VCFs
built with tests/conftest.py:write_vcf, fetched through `--url-template`
pointed at local paths. No test in this file reaches a network host, and
none passes --probe against anything but a local fixture.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from build_gnomad_af import (  # noqa: E402
    FIELD_NAMES,
    MIN_GROUP_AN,
    MIN_SURVEYED_AN,
    GnomadRecord,
    Key,
    Row,
    _choose_af,
    _fetch_chromosome_records,
    _finalize_table,
    _parse_stream_line,
    _read_part,
    _write_part,
    build,
    collect_pathogenic_keys,
    decide_row,
    merge_regions,
)

from gene_analyser.gnomad import GnomadAF, GroupFrequency  # noqa: E402

from .conftest import (  # noqa: E402
    CLINVAR_INFO_LINES,
    GNOMAD_GROUP_INFO_LINES,
    GNOMAD_INFO_LINES,
    GNOMAD_JOINT_INFO_LINES,
    write_vcf,
)


def _clinvar_vcf(path: Path, records: list[dict], *, contigs=("1", "MT")) -> Path:
    return write_vcf(
        path, records, sample=None, contigs=contigs, info_lines=CLINVAR_INFO_LINES
    )


def _gnomad_vcf(
    path: Path,
    records: list[dict],
    *,
    info_lines=GNOMAD_INFO_LINES,
    contigs=("1", "21"),
) -> Path:
    return write_vcf(path, records, sample=None, contigs=contigs, info_lines=info_lines)


class TestCollectPathogenicKeys:
    """Case 1: is_pathogenic filtering picks the right ClinVar records."""

    def test_picks_pathogenic_and_likely_pathogenic_only(self, tmp_path: Path):
        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "id": "2",
                    "info": {
                        "CLNSIG": "Likely_pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 3000,
                    "ref": "G",
                    "alt": "A",
                    "id": "3",
                    "info": {
                        "CLNSIG": "Pathogenic/Likely_pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 4000,
                    "ref": "T",
                    "alt": "C",
                    "id": "4",
                    "info": {
                        "CLNSIG": "Benign",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 5000,
                    "ref": "A",
                    "alt": "T",
                    "id": "5",
                    "info": {
                        "CLNSIG": "Uncertain_significance",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
        )
        keys = collect_pathogenic_keys(clinvar)
        assert {k.pos for k in keys} == {1000, 2000, 3000}
        assert Key("1", 4000, "T", "C") not in keys
        assert Key("1", 5000, "A", "T") not in keys

    def test_min_stars_filters_low_review_status(self, tmp_path: Path):
        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "no_assertion_criteria_provided",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "id": "2",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
        )
        keys = collect_pathogenic_keys(clinvar, min_stars=2)
        assert {k.pos for k in keys} == {2000}


class TestMtExcluded:
    """Case 7: MT keys produce no rows -- collect_pathogenic_keys skips MT entirely."""

    def test_mitochondrial_records_are_skipped(self, tmp_path: Path):
        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "MT",
                    "pos": 500,
                    "ref": "C",
                    "alt": "T",
                    "id": "2",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
        )
        keys = collect_pathogenic_keys(clinvar)
        assert len(keys) == 1
        assert keys[0].chrom == "1"


class TestMergeRegions:
    """Case 2: region merging and its span arithmetic."""

    def test_nearby_positions_merge_into_one_region(self):
        keys = [Key("1", 1000, "A", "G"), Key("1", 1050, "C", "T")]
        regions = merge_regions(keys, window=100, merge_gap=30_000)
        assert len(regions) == 1
        region = regions[0]
        assert region.start == 900
        assert region.end == 1150
        assert region.span == 251

    def test_distant_positions_stay_separate(self):
        keys = [Key("1", 1000, "A", "G"), Key("1", 41_000, "C", "T")]
        regions = merge_regions(keys, window=100, merge_gap=30_000)
        assert len(regions) == 2
        assert regions[0].start == 900 and regions[0].end == 1100
        assert regions[1].start == 40_900 and regions[1].end == 41_100


class TestDecideRow:
    """Case 3: the decision rule, tested directly over (key, records_in_window)."""

    KEY = Key("1", 1000, "A", "G")

    def test_exact_match_on_pass_record_wins(self):
        records = [
            GnomadRecord(
                pos=1000,
                ref="A",
                alt="G",
                filter_pass=True,
                af=0.02,
                an=1_400_000,
                nhomalt=5,
            )
        ]
        row = decide_row(self.KEY, records)
        assert row is not None
        assert row.af == 0.02
        assert row.an == 1_400_000
        assert row.nhomalt == 5

    def test_exact_match_on_non_pass_record_is_not_used_as_an_af(self):
        # The exact-position record fails QC, so its own af=0.05 must not be
        # written -- but it still counts as coverage evidence for the window
        # scan, so the surveyed-absent branch fires on its AN instead.
        records = [
            GnomadRecord(
                pos=1000,
                ref="A",
                alt="G",
                filter_pass=False,
                af=0.05,
                an=50_000,
                nhomalt=2,
            )
        ]
        row = decide_row(self.KEY, records)
        assert row is not None
        assert row.af == 0.0
        assert row.an == 50_000

    def test_no_exact_match_high_an_window_record_yields_zero_row(self):
        records = [
            GnomadRecord(
                pos=1030,
                ref="A",
                alt="C",
                filter_pass=True,
                af=0.001,
                an=50_000,
                nhomalt=0,
            )
        ]
        row = decide_row(self.KEY, records, min_surveyed_an=MIN_SURVEYED_AN)
        assert row is not None
        assert row.af == 0.0
        assert row.an == 50_000
        assert row.nhomalt == 0

    def test_no_exact_match_low_an_window_record_yields_no_row(self):
        records = [
            GnomadRecord(
                pos=1030,
                ref="A",
                alt="C",
                filter_pass=True,
                af=0.001,
                an=500,
                nhomalt=0,
            )
        ]
        row = decide_row(self.KEY, records, min_surveyed_an=MIN_SURVEYED_AN)
        assert row is None

    def test_empty_window_yields_no_row(self):
        assert decide_row(self.KEY, []) is None

    def test_exact_match_row_carries_group_frequencies(self):
        groups = {
            "afr": GroupFrequency(af=0.0012, an=38_400),
            "nfe": GroupFrequency(af=0.031, an=1_200_000),
        }
        records = [
            GnomadRecord(
                pos=1000,
                ref="A",
                alt="G",
                filter_pass=True,
                af=0.031,
                an=1_400_000,
                nhomalt=12,
                groups=groups,
            )
        ]
        row = decide_row(self.KEY, records)
        assert row is not None
        assert row.groups == groups

    def test_surveyed_absent_zero_row_records_no_groups(self):
        records = [
            GnomadRecord(
                pos=1030,
                ref="A",
                alt="C",
                filter_pass=True,
                af=0.001,
                an=50_000,
                nhomalt=0,
                groups={"nfe": GroupFrequency(af=0.001, an=50_000)},
            )
        ]
        row = decide_row(self.KEY, records, min_surveyed_an=MIN_SURVEYED_AN)
        assert row is not None
        assert row.af == 0.0
        assert row.groups == {}


class TestAfPreference:
    """Case 4: AF_grpmax preferred over AF; AF used when AF_grpmax is absent."""

    def test_grpmax_wins_when_both_present(self):
        assert _choose_af(0.05, 0.01) == 0.05

    def test_af_used_when_grpmax_absent(self):
        assert _choose_af(None, 0.01) == 0.01

    def test_none_when_neither_present(self):
        assert _choose_af(None, None) is None


class TestFieldNamingBySource:
    """Case 5: field names are looked up by --source, never assumed.

    A joint-shaped file declares only *_joint INFO keys. Reading it with
    --source joint finds real values; reading the identical file with
    --source exomes must find nothing, not silently misread the wrong field
    -- this is the failure mode that produces a plausible, empty, wrong table.
    """

    def _joint_vcf(self, tmp_path: Path) -> Path:
        return _gnomad_vcf(
            tmp_path / "gnomad.joint.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "filter": "PASS",
                    "info": {
                        "AF_joint": (0.02,),
                        "AN_joint": 1_400_000,
                        "AF_grpmax_joint": (0.03,),
                        "nhomalt_joint": (5,),
                    },
                },
            ],
            info_lines=GNOMAD_JOINT_INFO_LINES,
            contigs=("1",),
        )

    def test_joint_source_reads_joint_fields(self, tmp_path: Path):
        vcf = self._joint_vcf(tmp_path)
        records, _ = _fetch_chromosome_records(
            str(vcf), "gcs", "joint", "1", _whole_chrom_region()
        )
        assert len(records) == 1
        # pysam's INFO Float is 32-bit, so a literal 0.03 round-trips lossily.
        assert records[0].af == pytest.approx(0.03)
        assert records[0].an == 1_400_000

    def test_exomes_source_against_joint_file_finds_nothing(self, tmp_path: Path):
        vcf = self._joint_vcf(tmp_path)
        records, _ = _fetch_chromosome_records(
            str(vcf), "gcs", "exomes", "1", _whole_chrom_region()
        )
        assert len(records) == 1
        assert records[0].af is None
        assert records[0].an is None


def _whole_chrom_region():
    from build_gnomad_af import Region

    return [Region("1", 1, 5_000_000)]


class TestEndToEnd:
    """Case 6: a local synthetic build, and the round trip GnomadAF reads back."""

    def test_build_writes_a_table_gnomad_af_reads_back(self, tmp_path: Path):
        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    "chrom": "1",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "id": "2",
                    "info": {
                        "CLNSIG": "Likely_pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
                {
                    # No gnomAD coverage anywhere nearby -- must get no row.
                    "chrom": "1",
                    "pos": 9_000_000,
                    "ref": "G",
                    "alt": "A",
                    "id": "3",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
            contigs=("1",),
        )
        gnomad = _gnomad_vcf(
            tmp_path / "gnomad.exomes.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "filter": "PASS",
                    "info": {
                        "AF": (0.02,),
                        "AN": 1_400_000,
                        "AF_grpmax": (0.03,),
                        "nhomalt": (5,),
                    },
                },
                {
                    # Nothing exact at 2000, but a nearby high-AN record proves
                    # the region was surveyed -> a zero row.
                    "chrom": "1",
                    "pos": 2030,
                    "ref": "C",
                    "alt": "A",
                    "filter": "PASS",
                    "info": {
                        "AF": (0.001,),
                        "AN": 40_000,
                        "AF_grpmax": (0.001,),
                        "nhomalt": (0,),
                    },
                },
            ],
            contigs=("1",),
        )

        out_path = tmp_path / "out" / "gnomad.af.clinvar.grch38.tsv.gz"
        stats = build(
            clinvar_path=clinvar,
            out_path=out_path,
            sources=("exomes",),
            url_template=str(gnomad),
        )

        assert out_path.exists()
        assert Path(str(out_path) + ".tbi").exists()
        assert stats.keys_targeted == 3
        assert stats.exact_matches == 1
        assert stats.surveyed_absent == 1
        assert stats.no_row == 1

        with GnomadAF(out_path) as table:
            exact = table.lookup("1", 1000, "A", "G")
            assert exact is not None
            assert exact.af == pytest.approx(0.03)
            assert exact.an == 1_400_000
            assert exact.nhomalt == 5

            absent = table.lookup("1", 2000, "C", "T")
            assert absent is not None
            assert absent.af == 0.0
            assert absent.an == 40_000

            uncovered = table.lookup("1", 9_000_000, "G", "A")
            assert uncovered is None


class TestResume:
    """Case 8: a pre-existing part file is not refetched unless --force."""

    def _setup(self, tmp_path: Path):
        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
            contigs=("1",),
        )
        gnomad = _gnomad_vcf(
            tmp_path / "gnomad.exomes.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "filter": "PASS",
                    "info": {"AF": (0.02,), "AN": 1_400_000, "nhomalt": (5,)},
                },
            ],
            contigs=("1",),
        )
        out_path = tmp_path / "out" / "gnomad.af.clinvar.grch38.tsv.gz"
        parts_dir = out_path.parent / f"{out_path.stem}.parts"
        parts_dir.mkdir(parents=True)
        # A sentinel row that does not match what the real gnomAD fixture
        # would produce -- if the build refetches chr1, this value is gone.
        sentinel = parts_dir / "chr1.part"
        sentinel.write_text("1\t1000\tA\tG\t0.0\t99\t.\n")
        return clinvar, gnomad, out_path, parts_dir

    def test_existing_part_is_not_refetched(self, tmp_path: Path):
        clinvar, gnomad, out_path, parts_dir = self._setup(tmp_path)
        build(
            clinvar_path=clinvar,
            out_path=out_path,
            sources=("exomes",),
            url_template=str(gnomad),
        )

        rows = _read_part(parts_dir / "chr1.part")
        assert len(rows) == 1
        assert rows[0].an == 99  # the sentinel value, untouched

    def test_force_refetches_it(self, tmp_path: Path):
        clinvar, gnomad, out_path, parts_dir = self._setup(tmp_path)
        build(
            clinvar_path=clinvar,
            out_path=out_path,
            sources=("exomes",),
            url_template=str(gnomad),
            force=True,
        )

        rows = _read_part(parts_dir / "chr1.part")
        assert len(rows) == 1
        assert rows[0].an == 1_400_000  # refetched from the real fixture


class TestContinentalGroups:
    """Issue #289: per-group frequencies on the existing table."""

    def _vcf_with_groups(self, tmp_path: Path, info: dict) -> Path:
        return _gnomad_vcf(
            tmp_path / "gnomad.exomes.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "filter": "PASS",
                    "info": info,
                },
            ],
            info_lines=GNOMAD_INFO_LINES + GNOMAD_GROUP_INFO_LINES,
            contigs=("1",),
        )

    def test_group_below_min_group_an_is_omitted(self, tmp_path: Path):
        vcf = self._vcf_with_groups(
            tmp_path,
            {
                "AF": (0.02,),
                "AN": 1_400_000,
                "nhomalt": (5,),
                "AF_afr": (0.001,),
                "AN_afr": MIN_GROUP_AN - 1,
                "AF_nfe": (0.031,),
                "AN_nfe": MIN_GROUP_AN,
            },
        )
        records, _ = _fetch_chromosome_records(
            str(vcf), "gcs", "exomes", "1", _whole_chrom_region()
        )
        assert len(records) == 1
        assert "afr" not in records[0].groups
        assert "nfe" in records[0].groups
        assert records[0].groups["nfe"].an == MIN_GROUP_AN

    def test_group_with_no_af_field_is_omitted(self, tmp_path: Path):
        vcf = self._vcf_with_groups(
            tmp_path,
            {
                "AF": (0.02,),
                "AN": 1_400_000,
                "nhomalt": (5,),
                "AN_afr": 38_400,
                "AF_nfe": (0.031,),
                "AN_nfe": 1_200_000,
            },
        )
        records, _ = _fetch_chromosome_records(
            str(vcf), "gcs", "exomes", "1", _whole_chrom_region()
        )
        assert "afr" not in records[0].groups
        assert "nfe" in records[0].groups

    def test_written_and_read_part_round_trips_groups(self, tmp_path: Path):
        groups = {
            "afr": GroupFrequency(af=0.0012, an=38_400),
            "nfe": GroupFrequency(af=0.031, an=1_200_000),
        }
        row = Row("1", 1000, "A", "G", 0.031, 1_400_000, 12, groups=groups)
        path = tmp_path / "chr1.part"
        _write_part(path, [row])
        back = _read_part(path)
        assert len(back) == 1
        assert back[0].groups == groups
        assert back[0].af == 0.031
        assert back[0].an == 1_400_000

    def test_v1_part_file_reads_back_with_empty_groups(self, tmp_path: Path):
        path = tmp_path / "chr1.part"
        path.write_text("1\t1000\tA\tG\t0.02\t1400000\t5\n")
        rows = _read_part(path)
        assert len(rows) == 1
        assert rows[0].af == 0.02
        assert rows[0].an == 1_400_000
        assert rows[0].nhomalt == 5
        assert rows[0].groups == {}

    def test_stream_parser_reads_group_fields(self):
        line = (
            "chr1\t1000\t.\tA\tG\t.\tPASS\t"
            "AF=0.02;AN=1400000;AF_grpmax=0.03;nhomalt=5;"
            "AF_afr=0.0012;AN_afr=38400;"
            "AF_nfe=0.031;AN_nfe=1200000;"
            "AF_eas=0.0;AN_eas=100;"
            "AF_amr=0.0;AN_amr=19800"
        )
        recs = _parse_stream_line(line, FIELD_NAMES["exomes"])
        assert len(recs) == 1
        assert recs[0].groups["afr"].af == pytest.approx(0.0012)
        assert recs[0].groups["afr"].an == 38_400
        assert recs[0].groups["nfe"].af == pytest.approx(0.031)
        assert "eas" not in recs[0].groups  # AN below MIN_GROUP_AN
        assert recs[0].groups["amr"].af == 0.0  # zero is a value
        assert recs[0].groups["amr"].an == 19_800

    def test_finalize_header_is_version_2_with_af_groups_column(self, tmp_path: Path):
        import pysam

        clinvar = _clinvar_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                    },
                },
            ],
            contigs=("1",),
        )
        out_path = tmp_path / "out" / "gnomad.af.clinvar.grch38.tsv.gz"
        parts_dir = out_path.parent / f"{out_path.stem}.parts"
        parts_dir.mkdir(parents=True)
        (parts_dir / "chr1.part").write_text(
            "1\t1000\tA\tG\t0.02\t1400000\t5\tafr:0.001:38400\n"
        )
        _finalize_table(
            out_path,
            parts_dir,
            sources=("exomes",),
            clinvar_path=clinvar,
            min_surveyed_an=20_000,
            window=100,
        )
        with pysam.TabixFile(str(out_path)) as tf:
            header = [h.decode() if isinstance(h, bytes) else h for h in tf.header]
        assert "##gnomad_af_table_version=2" in header
        assert any(line.startswith("#chrom") and "af_groups" in line for line in header)
        assert any(line.startswith("##continental_groups=") for line in header)
        assert any(line.startswith("##min_group_an=") for line in header)

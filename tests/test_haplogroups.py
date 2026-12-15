"""Tests for stage 5b — mtDNA and Y-chromosome haplogroups."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gene_analyser import haplogroups as haplogroups_stage
from gene_analyser.config import MissingToolError, Settings
from gene_analyser.haplogroups import (
    HaplogroupError,
    MtCall,
    extract_mt_vcf,
    parse_haplogrep,
    parse_yhaplo,
    run_haplogrep,
    run_yhaplo,
    write_y_genos,
)
from gene_analyser.models import HaplogroupResult, Provenance
from tests.conftest import write_text_vcf, write_vcf


def _extended_tsv(
    remaining: str, aac: str, found: str = "263G 750G 1438G 4769G"
) -> str:
    """A Haplogrep 3 --extend-report row with the three QC columns filled."""
    return (
        '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\t"Range"\t"Not_Found_Polys"'
        '\t"Found_Polys"\t"Remaining_Polys"\t"AAC_In_Remainings"\t"Input_Sample"\n'
        f'"sample"\t"H2a2a1"\t"1"\t"0.9124"\t"1-16569"\t""\t"{found}"\t"{remaining}"\t"{aac}"\t"sample"\n'
    )


def test_extract_mt_vcf_filters_and_emits_valid_vcf(tmp_path: Path):
    """Filter input VCF to MT contigs <= 16569 with valid genotypes."""
    vcf = tmp_path / "input.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": (1, 1)},
            {"chrom": "chrM", "pos": 73, "ref": "A", "alt": "G", "gt": (1,)},
            {
                "chrom": "chrM",
                "pos": 263,
                "ref": "A",
                "alt": "G",
                "gt": (1, 1),
            },  # hom-alt coerced to 1
            {
                "chrom": "chrM",
                "pos": 16570,
                "ref": "A",
                "alt": "G",
                "gt": (1,),
            },  # beyond rCRS
        ],
        contigs=("1", "chrM"),
    )

    out_mt = tmp_path / "mt.vcf"
    count = extract_mt_vcf(vcf, out_mt, sample_id="TEST_SAMPLE")
    assert count == 2
    assert out_mt.exists()

    content = out_mt.read_text(encoding="utf-8")
    assert "##fileformat=VCFv4.2" in content
    assert "MT\t73\t.\tA\tG\t.\tPASS\t.\tGT\t1" in content
    assert "MT\t263\t.\tA\tG\t.\tPASS\t.\tGT\t1" in content
    assert "16570" not in content
    assert "\t1\t100\t" not in content


def test_extract_mt_vcf_no_mt_returns_zero(tmp_path: Path):
    """Input VCF without any mitochondrial contig returns 0 sites."""
    vcf = tmp_path / "autosomes_only.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": (1, 1)},
            {"chrom": "2", "pos": 200, "ref": "C", "alt": "T", "gt": (1, 1)},
        ],
        contigs=("1", "2"),
    )

    out_mt = tmp_path / "mt.vcf"
    count = extract_mt_vcf(vcf, out_mt, sample_id="TEST_SAMPLE")
    assert count == 0
    assert not out_mt.exists()


def test_extract_mt_vcf_skips_hets_and_symbolic(tmp_path: Path):
    """Heterozygous calls and symbolic ALTs are skipped for mtDNA."""
    vcf = tmp_path / "hets.vcf.gz"
    write_vcf(
        vcf,
        [
            {
                "chrom": "chrM",
                "pos": 73,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
            },  # het -> skip
            {
                "chrom": "chrM",
                "pos": 263,
                "ref": "A",
                "alt": "<NON_REF>",
                "gt": (1,),
            },  # symbolic -> skip
            {
                "chrom": "chrM",
                "pos": 750,
                "ref": "A",
                "alt": "G",
                "gt": (1,),
            },  # haploid alt -> keep
        ],
        contigs=("chrM",),
    )

    out_mt = tmp_path / "mt.vcf"
    count = extract_mt_vcf(vcf, out_mt, sample_id="TEST_SAMPLE")
    assert count == 1
    content = out_mt.read_text(encoding="utf-8")
    assert "MT\t750\t.\tA\tG\t.\tPASS\t.\tGT\t1" in content
    assert "\t73\t" not in content
    assert "\t263\t" not in content


def test_extract_mt_vcf_keeps_assayed_hom_ref_as_haploid_zero(tmp_path: Path):
    """An assayed hom-ref (ALT='.') is an observation: kept as ALT='.' GT=0.

    Mutation-test target: hard-coding GT=1 or dropping ALT='.' both fail here.
    """
    vcf = tmp_path / "homref.vcf.gz"
    write_text_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 73, "ref": "A", "alt": ".", "gt": "0"},
            {"chrom": "chrM", "pos": 263, "ref": "A", "alt": "G", "gt": "0/0"},
            {"chrom": "chrM", "pos": 750, "ref": "A", "alt": "G", "gt": "1/1"},
            {"chrom": "chrM", "pos": 1438, "ref": "A", "alt": ".", "gt": "./."},
        ],
        contigs=("chrM",),
    )
    out_mt = tmp_path / "mt.vcf"
    count = extract_mt_vcf(vcf, out_mt, sample_id="SAMPLE")
    assert count == 3
    content = out_mt.read_text(encoding="utf-8")
    assert "MT\t73\t.\tA\t.\t.\tPASS\t.\tGT\t0" in content
    assert "MT\t263\t.\tA\tG\t.\tPASS\t.\tGT\t0" in content
    assert "MT\t750\t.\tA\tG\t.\tPASS\t.\tGT\t1" in content
    assert "\t1438\t" not in content


def test_parse_haplogrep_csv_with_swapped_columns(tmp_path: Path):
    """The parser is header-driven: CSV with columns in another order still parses."""
    out = tmp_path / "haplogrep.csv"
    out.write_text(
        "Quality,Haplogroup,Rank,SampleID,Not_Found_Polys\n"
        '0.8123,U5b1,1,sample,"A73G T146C"\n',
        encoding="utf-8",
    )
    call = parse_haplogrep(out)
    assert call == MtCall(
        sample_id="sample", haplogroup="U5b1", quality="0.8123", rank="1"
    )


def test_run_haplogrep_argv(tmp_path: Path):
    """The classify command carries --chip, --tree and runs from the jar's folder."""
    jar = tmp_path / "jars" / "haplogrep3" / "haplogrep3.jar"
    jar.parent.mkdir(parents=True)
    jar.write_text("dummy")
    settings = Settings(haplogrep_jar=jar)
    mt_vcf = tmp_path / "mt.vcf"
    out = tmp_path / "haplogrep.txt"
    with (
        patch("gene_analyser.haplogroups.require_binary", return_value="java"),
        patch("gene_analyser.haplogroups.subprocess.run") as run,
    ):
        run.return_value = MagicMock(returncode=0, stderr="")
        run_haplogrep(mt_vcf, out, settings)
    argv = run.call_args.args[0]
    assert argv[:2] == ["java", f"-Xmx{settings.haplogrep_memory_gb}G"]
    assert argv[2:5] == ["-jar", str(jar), "classify"]
    assert argv[argv.index("--tree") + 1] == settings.haplogrep_tree
    assert argv[argv.index("--in") + 1] == str(mt_vcf)
    assert argv[argv.index("--out") + 1] == str(out)
    assert "--chip" in argv
    assert run.call_args.kwargs["cwd"] == jar.parent


def test_run_yhaplo_timeout_is_stage_error(tmp_path: Path):
    """A hung yhaplo degrades to HaplogroupError, the same as Haplogrep."""
    settings = Settings()
    with (
        patch("gene_analyser.haplogroups.require_binary", return_value="yhaplo"),
        patch(
            "gene_analyser.haplogroups.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="yhaplo", timeout=1),
        ),
    ):
        with pytest.raises(HaplogroupError, match="timed out"):
            run_yhaplo(
                tmp_path / "y.genos.txt", tmp_path / "out", settings, timeout_seconds=1
            )


def test_parse_haplogrep_tsv(tmp_path: Path):
    """Parse standard Haplogrep 3 TSV output."""
    tsv = tmp_path / "haplogrep.txt"
    tsv.write_text(
        '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\t"Range"\t"Not_Found_Polys"\t"Found_Polys"\t"Remaining_Polys"\t"AAC_In_Remainings"\t"Input_Sample"\n'
        '"sample"\t"H2a2a1"\t"1"\t"0.9124"\t"1-16569"\t""\t"263G 750G 1438G 4769G"\t""\t""\t"sample"\n',
        encoding="utf-8",
    )
    call = parse_haplogrep(tsv)
    assert call is not None
    assert call.haplogroup == "H2a2a1"
    assert call.quality == "0.9124"
    assert call.rank == "1"


def test_parse_haplogrep_empty_and_missing(tmp_path: Path):
    """Gracefully raise HaplogroupError on empty or malformed Haplogrep TSV files."""
    with pytest.raises(HaplogroupError):
        parse_haplogrep(tmp_path / "nonexistent.txt")

    empty_tsv = tmp_path / "empty.txt"
    empty_tsv.write_text("", encoding="utf-8")
    with pytest.raises(HaplogroupError):
        parse_haplogrep(empty_tsv)

    header_only = tmp_path / "header_only.txt"
    header_only.write_text(
        '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n', encoding="utf-8"
    )
    with pytest.raises(HaplogroupError):
        parse_haplogrep(header_only)


def test_parse_haplogrep_extended_columns_noisy(tmp_path: Path):
    """12 private mutations (5 amino-acid changing) parses to the counts and 'noisy'."""
    out = tmp_path / "haplogrep.txt"
    out.write_text(
        _extended_tsv(
            remaining=" ".join(f"1{m:03d}G" for m in range(12)),
            aac="3671G 4104A 5510T 8473C 9090G",
        ),
        encoding="utf-8",
    )
    call = parse_haplogrep(out)
    assert call.mt_found_polys == 4
    assert call.mt_private_mutations == 12
    assert call.mt_private_nonsynonymous == 5
    assert call.mt_qc_status == "noisy"


def test_parse_haplogrep_extended_columns_ok(tmp_path: Path):
    """Empty remaining/AAC cells parse to zero counts and 'ok' — never None."""
    out = tmp_path / "haplogrep.txt"
    out.write_text(_extended_tsv(remaining="", aac=""), encoding="utf-8")
    call = parse_haplogrep(out)
    assert call.mt_found_polys == 4
    assert call.mt_private_mutations == 0
    assert call.mt_private_nonsynonymous == 0
    assert call.mt_qc_status == "ok"


def test_parse_haplogrep_legacy_columns_not_run(tmp_path: Path):
    """A TSV without the extended columns parses without raising: counts stay
    unavailable and status is 'not_run'."""
    out = tmp_path / "haplogrep.txt"
    out.write_text(
        '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n'
        '"sample"\t"H2a2a1"\t"1"\t"0.9124"\n',
        encoding="utf-8",
    )
    call = parse_haplogrep(out)
    assert call.haplogroup == "H2a2a1"
    assert call.mt_found_polys is None
    assert call.mt_private_mutations is None
    assert call.mt_private_nonsynonymous is None
    assert call.mt_qc_status == "not_run"


def test_parse_haplogrep_floors_are_strict(tmp_path: Path):
    """Exactly the floor is 'ok'; one more is 'noisy'. Mutation-check target:
    a `>=` comparison on either floor fails here."""
    at_floor = tmp_path / "at_floor.txt"
    at_floor.write_text(
        _extended_tsv(remaining="713A 1438G 16189C", aac="3671G"), encoding="utf-8"
    )
    call = parse_haplogrep(at_floor)
    assert call.mt_qc_status == "ok"

    over_mutations = tmp_path / "over_mutations.txt"
    over_mutations.write_text(
        _extended_tsv(remaining="713A 1438G 16189C 16224C", aac="3671G"),
        encoding="utf-8",
    )
    assert parse_haplogrep(over_mutations).mt_qc_status == "noisy"

    over_aac = tmp_path / "over_aac.txt"
    over_aac.write_text(
        _extended_tsv(remaining="713A 1438G 16189C", aac="3671G 4104A"),
        encoding="utf-8",
    )
    assert parse_haplogrep(over_aac).mt_qc_status == "noisy"


def test_parse_haplogrep_floor_overrides(tmp_path: Path):
    """The floors are keyword arguments wired to Settings in `analyse`."""
    out = tmp_path / "haplogrep.txt"
    out.write_text(_extended_tsv(remaining="713A 1438G", aac=""), encoding="utf-8")
    assert parse_haplogrep(out, mt_private_mutation_floor=1).mt_qc_status == "noisy"
    assert parse_haplogrep(out, mt_private_mutation_floor=3).mt_qc_status == "ok"


def test_settings_mt_qc_defaults_are_literature_derived():
    """Issue #229 floors: 3 private mutations, 1 amino-acid changing. Not tuned
    on any analysed sample — change these only with literature in hand."""
    settings = Settings()
    assert settings.mt_private_mutation_floor == 3
    assert settings.mt_private_nonsynonymous_floor == 1
    assert haplogroups_stage.DEFAULT_MT_PRIVATE_MUTATION_FLOOR == 3
    assert haplogroups_stage.DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR == 1


def test_haplogroupresult_legacy_json_still_loads():
    """A haplogroups.json written before the QC fields existed validates with
    unavailable counts and a conservative 'not_run' status."""
    legacy = HaplogroupResult(mt_haplogroup="H2a2a1", mt_sites_used=12)
    loaded = HaplogroupResult.model_validate_json(legacy.model_dump_json())
    assert loaded.mt_haplogroup == "H2a2a1"
    assert loaded.mt_found_polys is None
    assert loaded.mt_private_mutations is None
    assert loaded.mt_private_nonsynonymous is None
    assert loaded.mt_qc_status == "not_run"


def test_analyse_passes_settings_floors_and_persists_status(tmp_path: Path):
    """`analyse` feeds the live Settings floors to the parser and copies the
    counts and status into HaplogroupResult."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(10)
        ],
        contigs=("chrM",),
    )
    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar
    settings.mt_private_mutation_floor = 2
    prov = Provenance(
        sample_id="s", source="23andMe", build_original=37, build_final=38, snp_count=10
    )

    def mock_hg(v, o, s):
        o.write_text(
            _extended_tsv(remaining="713A 1438G 16189C", aac="3671G"), encoding="utf-8"
        )

    with (
        patch("gene_analyser.haplogroups.run_haplogrep", side_effect=mock_hg),
        patch("shutil.which", return_value="/usr/bin/java"),
    ):
        result = haplogroups_stage.analyse(
            vcf, "s", settings, provenance=prov, work_dir=tmp_path / "w"
        )

    assert result.mt_haplogroup == "H2a2a1"
    assert result.mt_found_polys == 4
    assert result.mt_private_mutations == 3
    assert result.mt_private_nonsynonymous == 1
    assert result.mt_qc_status == "noisy"  # 3 > floor 2


def test_analyse_unavailable_paths_record_not_run(tmp_path: Path):
    """Every path where Haplogrep cannot produce a result leaves 'not_run'."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [{"chrom": "chrM", "pos": 73, "ref": "A", "alt": "G", "gt": (1,)}],
        contigs=("chrM",),
    )
    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar
    prov = Provenance(
        sample_id="s", source="23andMe", build_original=37, build_final=38, snp_count=1
    )

    with patch("shutil.which", return_value="/usr/bin/java"):
        result = haplogroups_stage.analyse(
            vcf, "s", settings, provenance=prov, work_dir=tmp_path / "w"
        )

    assert result.mt_reason == haplogroups_stage.MT_REASONS["uninformative"]
    assert result.mt_private_mutations is None
    assert result.mt_qc_status == "not_run"


def test_write_y_genos_from_vendor_export(tmp_path: Path):
    """Extract Y SNPs from raw vendor export to yhaplo format."""
    export = tmp_path / "23andme.txt"
    export.write_text(
        "# 23andMe export\n"
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs1001\t1\t1000\tAA\n"
        "rs2001\tY\t2655180\tA\n"
        "rs2002\tY\t2655644\tG\n"
        "rs2003\tY\t2655700\t--\n",  # uncalled
        encoding="utf-8",
    )

    out_genos = tmp_path / "sample.genos.txt"
    count = write_y_genos(export, out_genos, sample_id="sample")
    # the uncalled site keeps its column as "." (yhaplo's missing value)
    assert count == 3
    assert out_genos.exists()

    content = out_genos.read_text(encoding="utf-8")
    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert len(lines) == 2
    assert lines[0] == "ID\t2655180\t2655644\t2655700"
    assert lines[1] == "sample\tA\tG\t."


def test_write_y_genos_het_and_indel_become_missing(tmp_path: Path):
    """Het pairs and indel codes on the haploid Y are written as '.', not dropped."""
    export = tmp_path / "23andme.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs2001\tY\t2655180\tAG\n"
        "rs2002\tY\t2655644\tDD\n"
        "rs2003\tY\t2655700\tTT\n",
        encoding="utf-8",
    )
    out_genos = tmp_path / "sample.genos.txt"
    assert write_y_genos(export, out_genos, sample_id="s") == 3
    assert out_genos.read_text(encoding="utf-8").splitlines()[1] == "s\t.\t.\tT"


def test_write_y_genos_all_missing_returns_zero(tmp_path: Path):
    """Y rows that are all no-calls give yhaplo nothing: return 0, no file."""
    export = tmp_path / "23andme.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs2001\tY\t2655180\t--\n"
        "rs2002\tY\t2655644\t--\n",
        encoding="utf-8",
    )
    out_genos = tmp_path / "sample.genos.txt"
    assert write_y_genos(export, out_genos, sample_id="s") == 0
    assert not out_genos.exists()


def test_write_y_genos_no_y_variants(tmp_path: Path):
    """Return 0 when no Y variants exist (e.g. female sample)."""
    export = tmp_path / "female.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\n"
        "rs1001\t1\t1000\tAA\n"
        "rs1002\tX\t5000\tCC\n",
        encoding="utf-8",
    )
    out_genos = tmp_path / "female.genos.txt"
    count = write_y_genos(export, out_genos, sample_id="female")
    assert count == 0
    assert not out_genos.exists()


def test_parse_yhaplo_output(tmp_path: Path):
    """Extract representative-SNP short form from yhaplo output."""
    out_dir = tmp_path / "yhaplo_out"
    out_dir.mkdir()
    hap_file = out_dir / "haplogroups.sample.txt"
    hap_file.write_text(
        "sample\tR-M269\tR1b1a1b\tchrY:2655180\tA\n",
        encoding="utf-8",
    )
    assert parse_yhaplo(out_dir) == "R1b1a1b"


def test_parse_yhaplo_root_or_uninformative(tmp_path: Path):
    """Bare root or dot output from yhaplo is treated as uninformative (None)."""
    out_dir = tmp_path / "yhaplo_out"
    out_dir.mkdir()
    hap_file = out_dir / "haplogroups.sample.txt"
    hap_file.write_text("sample\tA\tA\tchrY:100\tA\n", encoding="utf-8")
    assert parse_yhaplo(out_dir) is None

    hap_file.write_text("sample\t.\t.\t.\t.\n", encoding="utf-8")
    assert parse_yhaplo(out_dir) is None


def test_parse_yhaplo_missing_dir(tmp_path: Path):
    """Missing or empty directory returns None."""
    assert parse_yhaplo(tmp_path / "missing") is None
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert parse_yhaplo(empty_dir) is None


def test_analyse_end_to_end_with_mocked_tools(tmp_path: Path):
    """Low MT site count (< MIN_MT_SITES) is uninformative and does not run Haplogrep."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 73, "ref": "A", "alt": "G", "gt": (1,)},
            {"chrom": "chrM", "pos": 263, "ref": "A", "alt": "G", "gt": (1,)},
        ],
        contigs=("chrM",),
    )

    export = tmp_path / "export.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\nrs2001\tY\t2655180\tA\n",
        encoding="utf-8",
    )

    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[str(export)],
        build_original=37,
        build_final=38,
        snp_count=3,
        inferred_sex="XY",
    )

    settings = Settings(data_dir=tmp_path / "data")
    jar = tmp_path / "data" / "jars" / "haplogrep3" / "haplogrep3.jar"
    jar.parent.mkdir(parents=True, exist_ok=True)
    jar.write_text("dummy jar")
    settings.haplogrep_jar = jar

    mock_haplogrep = MagicMock()

    def mock_run_yhaplo(genos, out_dir, s):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "haplogroups.sample.txt").write_text(
            "sample\tR-M269\tR1b1a1b\n",
            encoding="utf-8",
        )

    with (
        patch("gene_analyser.haplogroups.run_haplogrep", mock_haplogrep),
        patch("gene_analyser.haplogroups.run_yhaplo", side_effect=mock_run_yhaplo),
        patch("shutil.which", return_value="/usr/local/bin/yhaplo"),
    ):
        result = haplogroups_stage.analyse(
            vcf,
            "sample",
            settings,
            provenance=prov,
            array_path=export,
            work_dir=tmp_path / "work",
        )

    mock_haplogrep.assert_not_called()
    assert result.mt_haplogroup is None
    assert result.mt_reason == haplogroups_stage.MT_REASONS["uninformative"]
    assert result.mt_sites_used == 2
    assert result.y_haplogroup == "R1b1a1b"
    assert result.y_sites_used == 1


def test_analyse_end_to_end_above_mt_site_floor(tmp_path: Path):
    """With >= MIN_MT_SITES, Haplogrep is executed and results parsed."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(10)
        ],
        contigs=("chrM",),
    )

    export = tmp_path / "export.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\nrs2001\tY\t2655180\tA\n",
        encoding="utf-8",
    )

    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[str(export)],
        build_original=37,
        build_final=38,
        snp_count=11,
        inferred_sex="XY",
    )

    settings = Settings(data_dir=tmp_path / "data")
    jar = tmp_path / "data" / "jars" / "haplogrep3" / "haplogrep3.jar"
    jar.parent.mkdir(parents=True, exist_ok=True)
    jar.write_text("dummy jar")
    settings.haplogrep_jar = jar

    def mock_run_haplogrep(mt_vcf, out_path, s):
        out_path.write_text(
            '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n'
            '"sample"\t"H2a2a1"\t"1"\t"0.9500"\n',
            encoding="utf-8",
        )

    def mock_run_yhaplo(genos, out_dir, s):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "haplogroups.sample.txt").write_text(
            "sample\tR-M269\tR1b1a1b\n",
            encoding="utf-8",
        )

    with (
        patch(
            "gene_analyser.haplogroups.run_haplogrep", side_effect=mock_run_haplogrep
        ),
        patch("gene_analyser.haplogroups.run_yhaplo", side_effect=mock_run_yhaplo),
        patch("shutil.which", return_value="/usr/local/bin/yhaplo"),
    ):
        result = haplogroups_stage.analyse(
            vcf,
            "sample",
            settings,
            provenance=prov,
            array_path=export,
            work_dir=tmp_path / "work",
        )

    assert result.mt_haplogroup == "H2a2a1"
    assert result.mt_quality == "0.9500"
    assert result.mt_sites_used == 10
    assert result.y_haplogroup == "R1b1a1b"
    assert result.y_sites_used == 1


def test_analyse_mt_site_floor_threshold(tmp_path: Path):
    """Direct check: 9 sites is uninformative, 10 sites executes Haplogrep."""
    assert haplogroups_stage.MIN_MT_SITES == 10
    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar
    prov = Provenance(
        sample_id="s", source="23andMe", build_original=37, build_final=38, snp_count=10
    )

    # 9 sites:
    vcf9 = tmp_path / "mt9.vcf.gz"
    write_vcf(
        vcf9,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(9)
        ],
        contigs=("chrM",),
    )
    mock9 = MagicMock()
    with (
        patch("gene_analyser.haplogroups.run_haplogrep", mock9),
        patch("shutil.which", return_value="/usr/bin/java"),
    ):
        res9 = haplogroups_stage.analyse(
            vcf9, "s", settings, provenance=prov, work_dir=tmp_path / "w9"
        )
    mock9.assert_not_called()
    assert res9.mt_haplogroup is None
    assert res9.mt_reason == haplogroups_stage.MT_REASONS["uninformative"]
    assert res9.mt_sites_used == 9

    # 10 sites:
    vcf10 = tmp_path / "mt10.vcf.gz"
    write_vcf(
        vcf10,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(10)
        ],
        contigs=("chrM",),
    )

    def mock_hg(v, o, s):
        o.write_text(
            '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n"s"\t"H"\t"1"\t"0.9"\n'
        )

    with (
        patch("gene_analyser.haplogroups.run_haplogrep", side_effect=mock_hg),
        patch("shutil.which", return_value="/usr/bin/java"),
    ):
        res10 = haplogroups_stage.analyse(
            vcf10, "s", settings, provenance=prov, work_dir=tmp_path / "w10"
        )
    assert res10.mt_haplogroup == "H"
    assert res10.mt_sites_used == 10


def test_analyse_grch38_export_skips_y(tmp_path: Path):
    """A GRCh38 original export skips yhaplo because positions are GRCh37 only."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [{"chrom": "chrM", "pos": 73, "ref": "A", "alt": "G", "gt": (1,)}],
        contigs=("chrM",),
    )

    export = tmp_path / "export.txt"
    export.write_text("rs1\t1\t100\tAA\n", encoding="utf-8")

    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[str(export)],
        build_original=38,
        build_final=38,
        snp_count=1,
        inferred_sex="Male",
    )

    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar

    with (
        patch(
            "gene_analyser.haplogroups.run_haplogrep",
            side_effect=lambda v, o, s: o.write_text(
                '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n"sample"\t"H"\t"1"\t"0.9"\n'
            ),
        ),
        patch("shutil.which", return_value="/usr/local/bin/yhaplo"),
    ):
        result = haplogroups_stage.analyse(
            vcf,
            "sample",
            settings,
            provenance=prov,
            array_path=export,
            work_dir=tmp_path / "work",
        )

    assert result.y_haplogroup is None
    assert result.y_reason == haplogroups_stage.Y_REASONS["assembly"]


def _mt_only_setup(tmp_path: Path):
    """A VCF with >= MIN_MT_SITES MT sites and a settings object whose Haplogrep jar exists."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(10)
        ],
        contigs=("chrM",),
    )
    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar
    return vcf, settings


def _mock_haplogrep(v, o, s):
    o.write_text(
        '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n"sample"\t"H"\t"1"\t"0.9"\n'
    )


_Y_EXPORT = "# rsid\tchromosome\tposition\tgenotype\nrs2001\tY\t2655180\tA\n"


def _run_y_gate(
    tmp_path,
    *,
    inferred_sex,
    export_text,
    build_original=37,
    array_present=True,
    yhaplo=None,
    which=lambda b: "/usr/bin/" + b,
):
    """Run analyse with Haplogrep mocked and yhaplo replaced; return (result, yhaplo mock)."""
    vcf, settings = _mt_only_setup(tmp_path)
    export = tmp_path / "export.txt"
    if array_present:
        export.write_text(export_text, encoding="utf-8")
    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[str(export)],
        build_original=build_original,
        build_final=38,
        snp_count=2,
        inferred_sex=inferred_sex,
    )
    yhaplo_mock = MagicMock(side_effect=yhaplo) if yhaplo else MagicMock()
    with (
        patch("gene_analyser.haplogroups.run_haplogrep", side_effect=_mock_haplogrep),
        patch("gene_analyser.haplogroups.run_yhaplo", yhaplo_mock),
        patch("shutil.which", side_effect=which),
    ):
        result = haplogroups_stage.analyse(
            vcf,
            "sample",
            settings,
            provenance=prov,
            array_path=export if array_present else None,
            work_dir=tmp_path / "work",
        )
    return result, yhaplo_mock


@pytest.mark.parametrize("sex", ["Female", "XX", "f"])
def test_y_gate_female_with_y_rows_never_runs_yhaplo(tmp_path: Path, sex: str):
    """A non-male sample is 'not_male' even when the export carries Y-like rows."""
    result, yhaplo = _run_y_gate(tmp_path, inferred_sex=sex, export_text=_Y_EXPORT)
    assert result.y_haplogroup is None
    assert result.y_reason == haplogroups_stage.Y_REASONS["not_male"]
    assert result.y_sites_used == 0
    yhaplo.assert_not_called()
    assert result.mt_haplogroup == "H"  # the MT side is unaffected


@pytest.mark.parametrize("sex", [None, "", "unknown"])
def test_y_gate_sex_unknown(tmp_path: Path, sex):
    result, yhaplo = _run_y_gate(tmp_path, inferred_sex=sex, export_text=_Y_EXPORT)
    assert result.y_reason == haplogroups_stage.Y_REASONS["sex_unknown"]
    yhaplo.assert_not_called()


def test_y_gate_no_export(tmp_path: Path):
    result, yhaplo = _run_y_gate(
        tmp_path, inferred_sex="Male", export_text="", array_present=False
    )
    assert result.y_reason == haplogroups_stage.Y_REASONS["no_export"]
    yhaplo.assert_not_called()


def test_y_gate_assembly(tmp_path: Path):
    result, yhaplo = _run_y_gate(
        tmp_path, inferred_sex="Male", export_text=_Y_EXPORT, build_original=38
    )
    assert result.y_reason == haplogroups_stage.Y_REASONS["assembly"]
    yhaplo.assert_not_called()


def test_y_gate_no_y_calls(tmp_path: Path):
    """Male by inference, but the export has no usable Y genotype."""
    result, yhaplo = _run_y_gate(
        tmp_path,
        inferred_sex="Male",
        export_text="# rsid\tchromosome\tposition\tgenotype\nrs1\t1\t100\tAA\nrs2\tY\t2655180\t--\n",
    )
    assert result.y_reason == haplogroups_stage.Y_REASONS["no_y_calls"]
    yhaplo.assert_not_called()


def test_y_gate_tool_missing(tmp_path: Path):
    result, _ = _run_y_gate(
        tmp_path,
        inferred_sex="Male",
        export_text=_Y_EXPORT,
        yhaplo=MissingToolError("yhaplo not installed"),
        which=lambda b: "/usr/bin/java" if b == "java" else None,
    )
    assert result.y_reason == haplogroups_stage.Y_REASONS["tool_missing"]


def test_y_gate_tool_failed(tmp_path: Path):
    result, _ = _run_y_gate(
        tmp_path,
        inferred_sex="Male",
        export_text=_Y_EXPORT,
        yhaplo=HaplogroupError("yhaplo failed with returncode 1"),
    )
    assert result.y_reason == haplogroups_stage.Y_REASONS["tool_failed"]
    assert result.y_sites_used == 1


def test_y_gate_uninformative(tmp_path: Path):
    """yhaplo ran but placed the sample at the root: 'uninformative', not a call."""

    def root_call(genos, out_dir, s):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "haplogroups.sample.txt").write_text(
            "sample\tA\tA\n", encoding="utf-8"
        )

    result, _ = _run_y_gate(
        tmp_path, inferred_sex="Male", export_text=_Y_EXPORT, yhaplo=root_call
    )
    assert result.y_haplogroup is None
    assert result.y_reason == haplogroups_stage.Y_REASONS["uninformative"]


def test_y_gate_male_calls(tmp_path: Path):
    """The production `snps` value is "Male": that is the path that runs yhaplo."""

    def called(genos, out_dir, s):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "haplogroups.sample.txt").write_text(
            "sample\tR-M269\tR1b1a1b\n", encoding="utf-8"
        )

    result, yhaplo = _run_y_gate(
        tmp_path, inferred_sex="Male", export_text=_Y_EXPORT, yhaplo=called
    )
    yhaplo.assert_called_once()
    assert result.y_haplogroup == "R1b1a1b"
    assert result.y_reason is None


def test_analyse_missing_tools_records_reasons(tmp_path: Path):
    """When one tool is available and the other is missing, reasons are recorded."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [
            {"chrom": "chrM", "pos": 70 + i, "ref": "A", "alt": "G", "gt": (1,)}
            for i in range(10)
        ],
        contigs=("chrM",),
    )

    export = tmp_path / "export.txt"
    export.write_text(
        "# rsid\tchromosome\tposition\tgenotype\nrs2001\tY\t2655180\tA\n",
        encoding="utf-8",
    )

    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[str(export)],
        build_original=37,
        build_final=38,
        snp_count=2,
        inferred_sex="Male",
    )

    # Haplogrep jar exists, but yhaplo not installed
    settings = Settings()
    jar = tmp_path / "haplogrep3.jar"
    jar.write_text("dummy")
    settings.haplogrep_jar = jar

    with (
        patch(
            "gene_analyser.haplogroups.run_haplogrep",
            side_effect=lambda v, o, s: o.write_text(
                '"SampleID"\t"Haplogroup"\t"Rank"\t"Quality"\n"sample"\t"H"\t"1"\t"0.9"\n'
            ),
        ),
        patch(
            "shutil.which",
            side_effect=lambda b: "/usr/bin/java" if b == "java" else None,
        ),  # yhaplo not found
    ):
        result = haplogroups_stage.analyse(
            vcf,
            "sample",
            settings,
            provenance=prov,
            array_path=export,
            work_dir=tmp_path / "work",
        )

    assert result.mt_haplogroup == "H"
    assert result.y_haplogroup is None
    assert result.y_reason == haplogroups_stage.Y_REASONS["tool_missing"]


def test_analyse_both_missing_raises_missing_tool_error(tmp_path: Path):
    """When both tools are unavailable, analyse raises MissingToolError."""
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    write_vcf(
        vcf,
        [{"chrom": "chrM", "pos": 73, "ref": "A", "alt": "G", "gt": (1,)}],
        contigs=("chrM",),
    )

    prov = Provenance(
        sample_id="sample",
        source="23andMe",
        source_files=[],
        build_original=37,
        build_final=38,
        snp_count=1,
    )

    settings = Settings()
    settings.haplogrep_jar = tmp_path / "nonexistent.jar"

    with patch("shutil.which", return_value=None):
        with pytest.raises(MissingToolError) as exc_info:
            haplogroups_stage.analyse(
                vcf,
                "sample",
                settings,
                provenance=prov,
                work_dir=tmp_path / "work",
            )
        assert "Haplogrep 3" in str(exc_info.value)
        assert "yhaplo" in str(exc_info.value)

"""Tests for the pysam-free result loader (#33).

These drive the shipped `gene_analyser.results.load_result`, not a copy, on
fixture artifact directories. Missing stages stay empty; present artifacts
round-trip; stale `pgx.json` is dropped the same way as before.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from gene_analyser.models import (
    FILTER_RULE_ID,
    AncestryResult,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Provenance,
    PRSFinding,
    SourceKind,
)
from gene_analyser.results import (
    ResultError,
    load_profile,
    load_result,
    pgx_source,
    source_fingerprint,
)


def _write(path: Path, model) -> None:
    path.write_text(model.model_dump_json(), encoding="utf-8")


def _write_list(path: Path, items) -> None:
    path.write_text(
        json.dumps([item.model_dump(mode="json") for item in items]),
        encoding="utf-8",
    )


def test_old_provenance_json_defaults_source_kind_to_array(tmp_path: Path):
    provenance = Provenance(sample_id="s", source="23andMe")
    data = json.loads(provenance.model_dump_json())
    data.pop("source_kind", None)
    (tmp_path / "provenance.json").write_text(json.dumps(data), encoding="utf-8")

    result = load_result(tmp_path)

    assert result.provenance.source_kind is SourceKind.ARRAY


def test_missing_stages_stay_empty(tmp_path: Path):
    _write(tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe"))

    result = load_result(tmp_path)

    assert result.prs == []
    assert result.clinical == []
    assert result.pgx == []
    assert result.panel == []
    assert result.ancestry is None
    assert result.imputation is None
    assert result.haplogroups is None
    assert result.provenance.sample_id == "s"


def test_load_haplogroups(tmp_path: Path):
    from gene_analyser.models import HaplogroupResult

    _write(tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe"))
    _write(
        tmp_path / "haplogroups.json",
        HaplogroupResult(
            mt_haplogroup="H2a2a1",
            mt_quality="0.9124",
            mt_sites_used=4,
            y_haplogroup="R1b1a1b",
            y_sites_used=12,
        ),
    )
    result = load_result(tmp_path)
    assert result.haplogroups is not None
    assert result.haplogroups.mt_haplogroup == "H2a2a1"
    assert result.haplogroups.mt_quality == "0.9124"
    assert result.haplogroups.y_haplogroup == "R1b1a1b"


def test_present_artifacts_round_trip(tmp_path: Path):
    provenance = Provenance(
        sample_id="s",
        source="AncestryDNA",
        pharmcat_version="3.4.0",
        clinvar_file_date="2026-08-01",
        just_prs_version="0.7.7",
    )
    _write(tmp_path / "provenance.json", provenance)
    _write(
        tmp_path / "ancestry.json",
        AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.9,
            coverage=0.9,
            n_variants_used=1000,
        ),
    )
    _write(
        tmp_path / "imputation_qc.json",
        ImputationQC(panel="1000g", min_dr2=0.8, chromosomes=[]),
    )
    _write_list(
        tmp_path / "prs.json",
        [
            PRSFinding(
                pgs_id="PGS000001",
                trait="t",
                score=1.0,
                variants_total=10,
                variants_matched=10,
            )
        ],
    )
    _write_list(
        tmp_path / "clinical.json",
        [
            ClinicalFinding(
                chrom="1",
                pos=100,
                ref="A",
                alt="G",
                genotype="0/1",
                zygosity="heterozygous",
                clinical_significance="Pathogenic",
            )
        ],
    )
    _write_list(
        tmp_path / "pgx.json",
        [PgxFinding(gene="CYP2C19", diplotype="*1/*2", phenotype="Intermediate")],
    )
    _write_list(
        tmp_path / "panel.json",
        [
            PanelFinding(
                id="rs1800562",
                name="C282Y",
                category=Category.HEART_BLOOD,
                tier="supported",
                interpretation="no copies",
                status=PanelStatus.NOT_ON_CHIP,
                citation="ClinVar",
            )
        ],
    )

    result = load_result(tmp_path)

    assert result.provenance.pharmcat_version == "3.4.0"
    assert result.provenance.clinvar_file_date == "2026-08-01"
    assert result.provenance.just_prs_version == "0.7.7"
    assert result.ancestry is not None
    assert result.ancestry.superpopulation == "EUR"
    assert result.imputation is not None
    assert result.imputation.panel == "1000g"
    assert result.prs[0].pgs_id == "PGS000001"
    assert result.clinical[0].chrom == "1"
    assert result.pgx[0].gene == "CYP2C19"
    assert result.panel[0].id == "rs1800562"


def test_stale_pgx_is_dropped(tmp_path: Path):
    _write(tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe"))
    _write_list(
        tmp_path / "pgx.json",
        [PgxFinding(gene="CYP2C19", diplotype="*1/*1")],
    )
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    vcf.write_bytes(b"")
    now = 1_700_000_000_000_000_000
    os.utime(tmp_path / "pgx.json", ns=(now, now))
    os.utime(vcf, ns=(now + 1_000_000_000, now + 1_000_000_000))

    result = load_result(tmp_path)
    assert result.pgx == []


def test_fresh_pgx_is_kept(tmp_path: Path):
    _write(tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe"))
    vcf = tmp_path / "genotyped.grch38.vcf.gz"
    vcf.write_bytes(b"")
    _write_list(
        tmp_path / "pgx.json",
        [PgxFinding(gene="CYP2C19", diplotype="*1/*2")],
    )
    now = 1_700_000_000_000_000_000
    os.utime(vcf, ns=(now, now))
    os.utime(tmp_path / "pgx.json", ns=(now + 1_000_000_000, now + 1_000_000_000))

    result = load_result(tmp_path)
    assert len(result.pgx) == 1
    assert result.pgx[0].diplotype == "*1/*2"


def test_missing_provenance_is_an_error(tmp_path: Path):
    try:
        load_result(tmp_path)
    except ResultError as exc:
        assert "provenance" in str(exc).lower()
    else:
        raise AssertionError("expected ResultError for a missing provenance.json")


def test_update_provenance_records_versions(tmp_path: Path):
    from gene_analyser.config import Settings
    from gene_analyser.ingest import update_provenance

    settings = Settings(results_dir=tmp_path)
    out = settings.sample_dir("s")
    out.mkdir(parents=True)
    _write(out / "provenance.json", Provenance(sample_id="s", source="23andMe"))

    updated = update_provenance(
        "s",
        settings,
        pharmcat_version="3.4.0",
        clinvar_file_date="2026-08-01",
    )
    assert updated is not None
    assert updated.pharmcat_version == "3.4.0"
    assert updated.clinvar_file_date == "2026-08-01"

    reloaded = load_result(out)
    assert reloaded.provenance.pharmcat_version == "3.4.0"
    assert reloaded.provenance.clinvar_file_date == "2026-08-01"


def test_cli_load_result_still_wraps_the_shipped_loader(tmp_path: Path, monkeypatch):
    from gene_analyser import cli

    monkeypatch.setattr(cli.settings, "results_dir", tmp_path)
    out = cli.settings.sample_dir("s")
    out.mkdir(parents=True)
    _write(out / "provenance.json", Provenance(sample_id="s", source="23andMe"))

    result = cli.load_result("s", cli.settings)
    assert result.provenance.sample_id == "s"


def test_loader_does_not_import_clinvar_or_pysam():
    """Import the shipped loader in a clean interpreter.

    `cli.py` imports clinvar (and therefore pysam). The point of results.py is
    that assembling artifacts does not.
    """
    script = (
        "import sys\n"
        "import gene_analyser.results as results\n"
        "assert 'gene_analyser.clinvar' not in sys.modules\n"
        "assert 'pysam' not in sys.modules\n"
        "assert hasattr(results, 'load_result')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


class TestProfileLoading:
    def test_absent_default_profile_is_none(self, tmp_path: Path):
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        assert load_profile(tmp_path) is None
        result = load_result(tmp_path)
        assert result.profile is None

    def test_valid_profile_round_trips_medications_verbatim(self, tmp_path: Path):
        (tmp_path / "profile.json").write_text(
            json.dumps(
                {
                    "age": 40,
                    "sex_at_birth": "female",
                    "medications": ["Escitalopram 10mg", "sodium valproate"],
                }
            ),
            encoding="utf-8",
        )
        profile = load_profile(tmp_path)
        assert profile is not None
        assert profile.age == 40
        assert profile.sex_at_birth.value == "female"
        assert profile.medications == ["Escitalopram 10mg", "sodium valproate"]

    def test_malformed_json_is_a_result_error(self, tmp_path: Path):
        (tmp_path / "profile.json").write_text("{not json", encoding="utf-8")
        try:
            load_profile(tmp_path)
        except ResultError:
            pass
        else:
            raise AssertionError("expected ResultError for malformed JSON")

    def test_unknown_key_is_a_result_error(self, tmp_path: Path):
        """extra='forbid' guard: without it this would silently drop the typo'd
        key and leave an empty medication list."""
        (tmp_path / "profile.json").write_text(
            json.dumps({"medicaions": ["metformin"]}), encoding="utf-8"
        )
        try:
            load_profile(tmp_path)
        except ResultError:
            pass
        else:
            raise AssertionError("expected ResultError for an unknown key")

    def test_age_out_of_range_is_a_result_error(self, tmp_path: Path):
        (tmp_path / "profile.json").write_text(
            json.dumps({"age": 200}), encoding="utf-8"
        )
        try:
            load_profile(tmp_path)
        except ResultError:
            pass
        else:
            raise AssertionError("expected ResultError for age out of range")

    def test_explicit_missing_profile_path_is_a_result_error(self, tmp_path: Path):
        try:
            load_profile(tmp_path, tmp_path / "nope.json")
        except ResultError:
            pass
        else:
            raise AssertionError("expected ResultError for a missing explicit path")

    def test_explicit_profile_path_wins_over_default(self, tmp_path: Path):
        (tmp_path / "profile.json").write_text(
            json.dumps({"medications": ["default-med"]}), encoding="utf-8"
        )
        elsewhere = tmp_path / "elsewhere.json"
        elsewhere.write_text(
            json.dumps({"medications": ["explicit-med"]}), encoding="utf-8"
        )
        profile = load_profile(tmp_path, elsewhere)
        assert profile.medications == ["explicit-med"]


def test_results_module_source_has_no_clinvar_or_pysam_import():
    source = (
        Path(__file__).resolve().parents[1] / "src" / "gene_analyser" / "results.py"
    )
    text = source.read_text(encoding="utf-8")
    assert "import clinvar" not in text
    assert "from . import clinvar" not in text
    assert "import pysam" not in text
    assert "from pysam" not in text


class TestStaleImputedClinical:
    def _setup_findings(self, tmp_path: Path):
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        _write_list(
            tmp_path / "clinical.json",
            [
                ClinicalFinding(
                    chrom="1",
                    pos=100,
                    ref="A",
                    alt="G",
                    genotype="0/1",
                    zygosity="heterozygous",
                    clinical_significance="Pathogenic",
                    origin=GenotypeOrigin.MEASURED,
                ),
                ClinicalFinding(
                    chrom="1",
                    pos=200,
                    ref="C",
                    alt="T",
                    genotype="0/1",
                    zygosity="heterozygous",
                    clinical_significance="Pathogenic",
                    origin=GenotypeOrigin.IMPUTED,
                ),
            ],
        )

    def test_stale_by_fingerprint_mismatch_drops_imputed_clinical(self, tmp_path: Path):
        self._setup_findings(tmp_path)
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"some genotyped vcf content")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"some imputed vcf content")

        _write(
            tmp_path / "imputation_qc.json",
            ImputationQC(
                panel="1000g",
                min_dr2=0.8,
                source_fingerprint="mismatching_fingerprint",
                chromosomes=[
                    ChromosomeImputationQC(
                        chrom="1",
                        sites_retained=100,
                        source_fingerprint="mismatching_fingerprint",
                        filter_rule=FILTER_RULE_ID,
                    )
                ],
            ),
        )

        result = load_result(tmp_path)
        assert len(result.clinical) == 1
        assert result.clinical[0].origin is GenotypeOrigin.MEASURED
        assert result.clinical[0].pos == 100
        assert result.imputation_status == "stale"

    def test_stale_by_mtime_drops_imputed_clinical(self, tmp_path: Path):
        self._setup_findings(tmp_path)
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"content1")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"content2")

        now = 1_700_000_000_000_000_000
        os.utime(imputed, ns=(now, now))
        os.utime(genotyped, ns=(now + 1_000_000_000, now + 1_000_000_000))

        result = load_result(tmp_path)
        assert len(result.clinical) == 1
        assert result.clinical[0].origin is GenotypeOrigin.MEASURED
        assert result.clinical[0].pos == 100
        assert result.imputation_status == "stale"

    def test_stale_by_missing_or_differing_filter_rule_drops_imputed_clinical(
        self, tmp_path: Path
    ):
        self._setup_findings(tmp_path)
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"identical genotyped content")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"imputed content")
        fp = source_fingerprint(genotyped)

        # QC chromosome has matching fingerprint but filter_rule=None
        _write(
            tmp_path / "imputation_qc.json",
            ImputationQC(
                panel="1000g",
                min_dr2=0.8,
                source_fingerprint=fp,
                chromosomes=[
                    ChromosomeImputationQC(
                        chrom="1",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=None,
                    )
                ],
            ),
        )

        result = load_result(tmp_path)
        assert len(result.clinical) == 1
        assert result.clinical[0].origin is GenotypeOrigin.MEASURED
        assert result.clinical[0].pos == 100
        assert result.imputation_status == "stale"

    def test_fresh_imputed_clinical_is_kept(self, tmp_path: Path):
        self._setup_findings(tmp_path)
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"identical genotyped content")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"imputed content")
        fp = source_fingerprint(genotyped)

        _write(
            tmp_path / "imputation_qc.json",
            ImputationQC(
                panel="1000g",
                min_dr2=0.8,
                source_fingerprint=fp,
                chromosomes=[
                    ChromosomeImputationQC(
                        chrom="1",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=FILTER_RULE_ID,
                        from_cache=False,
                    )
                ],
            ),
        )

        result = load_result(tmp_path)
        assert len(result.clinical) == 2
        assert {c.origin for c in result.clinical} == {
            GenotypeOrigin.MEASURED,
            GenotypeOrigin.IMPUTED,
        }
        assert result.imputation_status is None


class TestImputationStatusMapping:
    def test_skipped_when_no_imputation_artifacts_exist(self, tmp_path: Path):
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        result = load_result(tmp_path)
        assert result.imputation_status == "skipped"

    def test_reused_when_all_chromosomes_are_from_cache(self, tmp_path: Path):
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"data")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"data")
        fp = source_fingerprint(genotyped)

        _write(
            tmp_path / "imputation_qc.json",
            ImputationQC(
                panel="1000g",
                min_dr2=0.8,
                source_fingerprint=fp,
                chromosomes=[
                    ChromosomeImputationQC(
                        chrom="1",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=FILTER_RULE_ID,
                        from_cache=True,
                    ),
                    ChromosomeImputationQC(
                        chrom="2",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=FILTER_RULE_ID,
                        from_cache=True,
                    ),
                ],
            ),
        )
        result = load_result(tmp_path)
        assert result.imputation_status == "reused"

    def test_none_when_any_chromosome_is_freshly_imputed(self, tmp_path: Path):
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"data")
        imputed = tmp_path / "imputed.grch38.vcf.gz"
        imputed.write_bytes(b"data")
        fp = source_fingerprint(genotyped)

        _write(
            tmp_path / "imputation_qc.json",
            ImputationQC(
                panel="1000g",
                min_dr2=0.8,
                source_fingerprint=fp,
                chromosomes=[
                    ChromosomeImputationQC(
                        chrom="1",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=FILTER_RULE_ID,
                        from_cache=True,
                    ),
                    ChromosomeImputationQC(
                        chrom="2",
                        sites_retained=100,
                        source_fingerprint=fp,
                        filter_rule=FILTER_RULE_ID,
                        from_cache=False,
                    ),
                ],
            ),
        )
        result = load_result(tmp_path)
        assert result.imputation_status is None


class TestPgxSource:
    def test_only_imputed_returns_none(self, tmp_path: Path):
        (tmp_path / "imputed.grch38.vcf.gz").write_bytes(b"")
        assert pgx_source(tmp_path) is None

    def test_both_returns_genotyped(self, tmp_path: Path):
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"")
        (tmp_path / "imputed.grch38.vcf.gz").write_bytes(b"")
        assert pgx_source(tmp_path) == genotyped

    def test_only_genotyped_returns_genotyped(self, tmp_path: Path):
        genotyped = tmp_path / "genotyped.grch38.vcf.gz"
        genotyped.write_bytes(b"")
        assert pgx_source(tmp_path) == genotyped

    def test_neither_returns_none(self, tmp_path: Path):
        assert pgx_source(tmp_path) is None


class TestMtSampleQc:
    """Mitochondrial sample-level QC at load time (issue #229).

    A noisy Haplogrep private-mutation count means the sample's MT reads look
    like the platform, not the person, so every measured MT finding is set
    aside in memory — including ones that already carry a per-variant
    artifact_reason, because the sample-level statement explains the whole
    class of MT calls at once (issue #244). clinical.json is never rewritten.
    """

    def _setup(self, tmp_path: Path, haplogroups: HaplogroupResult) -> None:
        _write(
            tmp_path / "provenance.json", Provenance(sample_id="s", source="23andMe")
        )
        _write(tmp_path / "haplogroups.json", haplogroups)
        _write_list(
            tmp_path / "clinical.json",
            [
                ClinicalFinding(
                    rsid="rsMT1",
                    chrom="MT",
                    pos=8993,
                    ref="T",
                    alt="C",
                    genotype="1",
                    zygosity="homoplasmic",
                    gene="MT-ATP6",
                    clinical_significance="Pathogenic",
                    review_status="reviewed_by_expert_panel",
                    review_stars=3,
                    conditions=["Mitochondrial disease"],
                    origin=GenotypeOrigin.MEASURED,
                )
            ],
        )

    @staticmethod
    def _noisy(**overrides) -> HaplogroupResult:
        fields = dict(
            mt_haplogroup="H1",
            mt_found_polys=20,
            mt_private_mutations=12,
            mt_private_nonsynonymous=5,
            mt_qc_status="noisy",
        )
        fields.update(overrides)
        return HaplogroupResult(**fields)

    def test_noisy_marks_measured_mt_finding(self, tmp_path: Path):
        self._setup(tmp_path, self._noisy())
        result = load_result(tmp_path)
        assert result.clinical[0].artifact_reason == (
            "This sample's mitochondrial reads carry 12 unexplained changes "
            "(5 amino-acid changing) against its haplogroup; that is the "
            "platform, not the person. Set aside."
        )

    def test_ok_leaves_mt_finding_alone(self, tmp_path: Path):
        self._setup(
            tmp_path,
            self._noisy(
                mt_found_polys=20,
                mt_private_mutations=1,
                mt_private_nonsynonymous=0,
                mt_qc_status="ok",
            ),
        )
        result = load_result(tmp_path)
        assert result.clinical[0].artifact_reason is None

    def test_not_run_leaves_mt_finding_alone(self, tmp_path: Path):
        from gene_analyser.models import HaplogroupResult

        self._setup(tmp_path, HaplogroupResult(mt_haplogroup="H1"))
        result = load_result(tmp_path)
        assert result.clinical[0].artifact_reason is None

    def test_imputed_mt_and_nuclear_untouched_measured_mt_reason_overwritten(
        self, tmp_path: Path
    ):
        self._setup(tmp_path, self._noisy())
        # Extend the fixture: an imputed MT call, a measured nuclear call, and
        # an MT call that already carries an artifact reason. The last one
        # now takes the noisy-sample reason — the sample-level statement
        # supersedes a per-variant one (issue #244).
        extra = [
            ClinicalFinding(
                rsid="rsMT2",
                chrom="chrM",
                pos=3243,
                ref="A",
                alt="G",
                genotype="0/1",
                zygosity="heterozygous",
                clinical_significance="Pathogenic",
                origin=GenotypeOrigin.IMPUTED,
                dr2=0.9,
            ),
            ClinicalFinding(
                rsid="rsN1",
                chrom="1",
                pos=100,
                ref="A",
                alt="G",
                genotype="1/1",
                zygosity="homozygous_alt",
                clinical_significance="Pathogenic",
                origin=GenotypeOrigin.MEASURED,
            ),
            ClinicalFinding(
                rsid="rsMT3",
                chrom="MT",
                pos=1000,
                ref="A",
                alt="G",
                genotype="1",
                zygosity="homoplasmic",
                clinical_significance="Likely_pathogenic",
                origin=GenotypeOrigin.MEASURED,
                artifact_reason="pre-existing reason",
            ),
        ]
        existing = [
            ClinicalFinding.model_validate(item)
            for item in json.loads(
                (tmp_path / "clinical.json").read_text(encoding="utf-8")
            )
        ]
        _write_list(tmp_path / "clinical.json", [*existing, *extra])
        result = load_result(tmp_path)
        by_rsid = {f.rsid: f for f in result.clinical}
        noisy_reason = (
            "This sample's mitochondrial reads carry 12 unexplained changes "
            "(5 amino-acid changing) against its haplogroup; that is the "
            "platform, not the person. Set aside."
        )
        # Measured MT findings are marked, including one that already had a
        # per-variant reason; imputed and nuclear are left alone.
        assert by_rsid["rsMT1"].artifact_reason == noisy_reason
        assert by_rsid["rsMT2"].artifact_reason is None  # imputed
        assert by_rsid["rsN1"].artifact_reason is None  # nuclear
        assert by_rsid["rsMT3"].artifact_reason == noisy_reason

    def test_noisy_sample_supersedes_a_per_variant_mt_frequency_reason(
        self, tmp_path: Path
    ):
        frequency_reason = (
            "Called as the only mitochondrial allele for a variant never "
            "seen homoplasmic in 56,434 genomes surveyed by gnomAD."
        )
        self._setup(tmp_path, self._noisy())
        existing = [
            ClinicalFinding.model_validate(item)
            for item in json.loads(
                (tmp_path / "clinical.json").read_text(encoding="utf-8")
            )
        ]
        existing[0] = existing[0].model_copy(
            update={"artifact_reason": frequency_reason}
        )
        _write_list(tmp_path / "clinical.json", existing)
        result = load_result(tmp_path)
        assert result.clinical[0].artifact_reason == (
            "This sample's mitochondrial reads carry 12 unexplained changes "
            "(5 amino-acid changing) against its haplogroup; that is the "
            "platform, not the person. Set aside."
        )

    def test_ok_sample_keeps_a_per_variant_mt_frequency_reason(self, tmp_path: Path):
        frequency_reason = (
            "Called as the only mitochondrial allele for a variant never "
            "seen homoplasmic in 56,434 genomes surveyed by gnomAD."
        )
        self._setup(
            tmp_path,
            self._noisy(
                mt_found_polys=20,
                mt_private_mutations=1,
                mt_private_nonsynonymous=0,
                mt_qc_status="ok",
            ),
        )
        existing = [
            ClinicalFinding.model_validate(item)
            for item in json.loads(
                (tmp_path / "clinical.json").read_text(encoding="utf-8")
            )
        ]
        existing[0] = existing[0].model_copy(
            update={"artifact_reason": frequency_reason}
        )
        _write_list(tmp_path / "clinical.json", existing)
        result = load_result(tmp_path)
        assert result.clinical[0].artifact_reason == frequency_reason

    def test_clinical_json_is_not_rewritten(self, tmp_path: Path):
        self._setup(tmp_path, self._noisy())
        path = tmp_path / "clinical.json"
        before = path.read_bytes()
        load_result(tmp_path)
        assert path.read_bytes() == before

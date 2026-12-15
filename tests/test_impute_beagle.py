"""Tests for `_run_beagle`'s contract with Beagle, which is all path handling.

Beagle itself is not run: it is a JAR that needs a reference panel and minutes
of CPU. What is tested is the part that was wrong — where the output is expected
to appear. Beagle treats `out=` as a *prefix* and appends `.vcf.gz` to it, and
the prefix this code passes ends in ".imputed", which `Path.with_suffix` reads
as an extension and replaces. So the code looked for `chr21.vcf.gz` while Beagle
wrote `chr21.imputed.vcf.gz`, and imputation failed after having succeeded.

It survived because nothing had run imputation end to end before.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pysam
import pytest

from gene_analyser import impute as impute_stage
from gene_analyser import results as results_stage
from gene_analyser.config import Settings
from gene_analyser.conform import ConformStats
from gene_analyser.impute import ImputationError, _run_beagle, filter_by_dr2
from gene_analyser.models import (
    FILTER_RULE_ID,
    ChromosomeImputationQC,
    ImputationQC,
)
from tests.conftest import write_vcf

CHROM = "21"


def write_beagle_output(path: Path, rows: list[str]) -> Path:
    """A VCF shaped exactly like Beagle's output, written as text.

    Written by hand rather than with pysam because the bug is in the header:
    Beagle emits `END=` on structural variants while declaring only AF, DR2 and
    IMP, and pysam cannot construct a record carrying an INFO key its header
    does not know about. Reproducing that needs the raw text.
    """
    lines = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID=chr{CHROM},length=46709983>",
        '##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency">',
        '##INFO=<ID=DR2,Number=A,Type=Float,Description="Dosage R-Squared">',
        '##INFO=<ID=IMP,Number=0,Type=Flag,Description="Imputed marker">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#"
        + "\t".join(
            [
                "CHROM",
                "POS",
                "ID",
                "REF",
                "ALT",
                "QUAL",
                "FILTER",
                "INFO",
                "FORMAT",
                "SAMPLE",
            ]
        ),
    ]
    plain = path.with_suffix("")
    plain.write_text("\n".join(lines + rows) + "\n")
    pysam.tabix_compress(str(plain), str(path), force=True)
    plain.unlink()
    pysam.tabix_index(str(path), preset="vcf", force=True)
    return path


def snv(pos: int, dr2: float) -> str:
    return f"chr{CHROM}\t{pos}\t.\tC\tT\t.\tPASS\tDR2={dr2};AF=0.5;IMP\tGT\t0|1"


def measured(pos: int, dr2: float, rsid: str = "rs3131972") -> str:
    """A directly genotyped marker as Beagle 5.4 actually writes it.

    The point of this helper is what it *omits*: no IMP flag, but a DR2 like
    every other Beagle output record. That combination is what #46 deleted.
    """
    return f"chr{CHROM}\t{pos}\t{rsid}\tC\tT\t.\tPASS\tDR2={dr2};AF=0.5\tGT\t0|1"


def structural(pos: int, dr2: float, alt: str = "<DEL>") -> str:
    """An SV as Beagle writes it: symbolic ALT plus an undeclared END."""
    return (
        f"chr{CHROM}\t{pos}\tHGSV_1\tT\t{alt}\t.\tPASS\t"
        f"DR2={dr2};AF=0.5;END={pos + 300};IMP\tGT\t0|1"
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings whose java binary, Beagle JAR and panel all exist on disk.

    `_run_beagle` checks all three before doing anything, so they have to be
    real files even though nothing executes them.
    """
    data = tmp_path / "data"
    (data / "panels" / "1000g").mkdir(parents=True)
    (data / "jars").mkdir(parents=True)
    (data / "jars" / "beagle.jar").write_bytes(b"not really a jar")
    (data / "panels" / "1000g" / f"chr{CHROM}.bref3").write_bytes(b"not really a panel")
    return Settings(
        data_dir=data,
        results_dir=tmp_path / "results",
        beagle_jar=data / "jars" / "beagle.jar",
    )


@pytest.fixture
def conformed(tmp_path: Path) -> Path:
    """A conformed VCF carrying the panel's `chr`-prefixed contig naming."""
    return write_vcf(
        tmp_path / "chr21.conformed.vcf.gz",
        [{"chrom": f"chr{CHROM}", "pos": 100, "ref": "A", "alt": "G", "gt": (0, 1)}],
        contigs=(f"chr{CHROM}",),
    )


@pytest.fixture
def fake_beagle(monkeypatch):
    """Stand in for Beagle, writing where the real one writes.

    The whole point is the filename, so this creates `<out=prefix>.vcf.gz` by
    reading the prefix out of the command line exactly as Beagle would.
    """
    written: list[Path] = []

    def run(cmd, **kwargs):
        prefix = next(a.split("=", 1)[1] for a in cmd if a.startswith("out="))
        target = Path(prefix + ".vcf.gz")
        target.write_bytes(b"")
        written.append(target)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(impute_stage.subprocess, "run", run)
    # Indexing an empty file would fail, and indexing is not what is under test.
    monkeypatch.setattr(impute_stage.pysam, "tabix_index", lambda *a, **k: None)
    monkeypatch.setattr(impute_stage, "require_binary", lambda *a, **k: "java")
    return written


class TestBeagleOutputPath:
    def test_returns_the_file_beagle_actually_wrote(
        self, conformed, settings, fake_beagle, tmp_path
    ):
        out_prefix = tmp_path / f"chr{CHROM}.imputed"
        result = _run_beagle(conformed, CHROM, out_prefix, settings)

        assert result == fake_beagle[0]
        assert result.name == f"chr{CHROM}.imputed.vcf.gz"
        assert result.exists()

    def test_the_prefix_dot_is_not_treated_as_an_extension(
        self, conformed, settings, fake_beagle, tmp_path
    ):
        """The regression itself, stated directly.

        `Path("chr21.imputed").with_suffix(".vcf.gz")` is `chr21.vcf.gz` — a
        file Beagle never writes. Nothing may resolve to that name.
        """
        out_prefix = tmp_path / f"chr{CHROM}.imputed"
        result = _run_beagle(conformed, CHROM, out_prefix, settings)

        assert result.name != f"chr{CHROM}.vcf.gz"
        assert not (tmp_path / f"chr{CHROM}.vcf.gz").exists()

    def test_a_prefix_without_a_dot_still_works(
        self, conformed, settings, fake_beagle, tmp_path
    ):
        """Appending must not depend on the prefix containing a dot."""
        result = _run_beagle(conformed, CHROM, tmp_path / "plainprefix", settings)
        assert result.name == "plainprefix.vcf.gz"

    def test_missing_output_still_raises(
        self, conformed, settings, monkeypatch, tmp_path
    ):
        """A silent Beagle must not be reported as success.

        Guards against 'fixing' the path check by removing it.
        """
        monkeypatch.setattr(
            impute_stage.subprocess,
            "run",
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        )
        monkeypatch.setattr(impute_stage, "require_binary", lambda *a, **k: "java")

        with pytest.raises(ImputationError, match="produced no output"):
            _run_beagle(conformed, CHROM, tmp_path / f"chr{CHROM}.imputed", settings)


class TestStructuralVariantsAreDropped:
    """The 1000G panel is the SNV+INDEL+SV release, so Beagle imputes symbolic

    alleles carrying an END that its own output header never declares. Writing
    one raised TypeError deep inside pysam and killed the stage after Beagle had
    already succeeded — 1,368 of 1,002,753 records on a real chr21.
    """

    def test_a_confident_structural_variant_does_not_crash_the_filter(self, tmp_path):
        """The crash needed DR2 above the floor: below it the record was

        dropped before anything tried to write it, which is why a low-confidence
        SV never triggered this.
        """
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [structural(5_051_386, 0.99)]
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.total == 1
        assert stats.kept == 0

    def test_snvs_are_kept_alongside(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz",
            [snv(100, 0.99), structural(200, 0.99), snv(300, 0.95)],
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.total == 3
        assert stats.kept == 2
        assert stats.mean_dr2 == pytest.approx(0.97)

    def test_the_written_file_contains_no_symbolic_alleles(self, tmp_path):
        out = tmp_path / "out.vcf.gz"
        write_beagle_output(
            tmp_path / "imputed.vcf.gz",
            [snv(100, 0.99), structural(200, 0.99), structural(300, 0.99, "<INS>")],
        )
        filter_by_dr2(tmp_path / "imputed.vcf.gz", out, 0.8)

        with pysam.VariantFile(str(out)) as vf:
            alts = [alt for rec in vf for alt in rec.alts]
        assert alts == ["T"]

    def test_a_breakend_is_dropped_too(self, tmp_path):
        """Breakends carry brackets rather than angle brackets, and describe a

        rearrangement just as symbolic alleles do.
        """
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz",
            [
                f"chr{CHROM}\t400\t.\tG\tG[chr2:123[\t.\tPASS\tDR2=0.99;AF=0.5;IMP\tGT\t0|1"
            ],
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)
        assert stats.kept == 0

    def test_low_confidence_sites_are_still_filtered(self, tmp_path):
        """The DR2 floor must keep working: dropping SVs is an addition to it,

        not a replacement for it.
        """
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [snv(100, 0.99), snv(200, 0.10)]
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.total == 2
        assert stats.kept == 1


class TestMeasuredSitesSurviveTheDR2Floor:
    """Issue #46. Beagle 5.4 writes DR2 on every marker it emits, including the

    ones it was given rather than inferred, so a DR2-based gate silently deleted
    directly measured genotypes. The filtered file must be strictly additive
    over the measured VCF: imputation may only add sites, never remove them.
    """

    def test_a_measured_site_below_the_floor_is_kept(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [measured(817_341, 0.30)]
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.kept == 1
        assert stats.kept_measured == 1
        assert stats.dropped_low_dr2 == 0

    def test_a_kept_measured_site_keeps_its_rsid(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [measured(817_341, 0.30)]
        )
        out = tmp_path / "out.vcf.gz"
        filter_by_dr2(src, out, 0.8)

        with pysam.VariantFile(str(out)) as vf:
            assert [rec.id for rec in vf] == ["rs3131972"]

    def test_an_imputed_site_below_the_floor_is_dropped_and_counted(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [measured(100, 0.30), snv(200, 0.10)]
        )
        out = tmp_path / "out.vcf.gz"
        stats = filter_by_dr2(src, out, 0.8)

        assert stats.total == 2
        assert stats.kept == 1
        assert stats.dropped_low_dr2 == 1

        with pysam.VariantFile(str(out)) as vf:
            positions = [rec.pos for rec in vf]
        assert positions == [100]

    def test_an_imp_site_with_no_dr2_is_dropped_and_counted_separately(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz",
            [f"chr{CHROM}\t500\t.\tC\tT\t.\tPASS\tAF=0.5;IMP\tGT\t0|1"],
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.kept == 0
        assert stats.dropped_no_dr2 == 1
        assert stats.dropped_low_dr2 == 0

    def test_mean_dr2_ignores_measured_sites(self, tmp_path):
        """The measured site's DR2 must be above the floor here.

        A low-DR2 measured site is dropped under the old buggy gate too, so it
        never reaches `dr2_sum` either way and the mean comes out identical
        under both implementations -- that data would not actually pin the
        bug. A measured site that clears the floor is the one the old code
        wrongly folded into the mean; only that case tells the two apart.
        """
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz",
            [measured(100, 0.99), snv(200, 0.90)],
        )
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)

        assert stats.mean_dr2 == pytest.approx(0.90)


class TestAncestryModelSitesAreExemptFromTheDR2Floor:
    """Issue #60. The DR2 floor is right for scoring and wrong for the ancestry
    model's coverage gate, which it made arithmetically unreachable: most of
    the model's sites are common variants that fall below the floor Beagle
    assigns them, even though they are exactly the easy case for imputation.
    """

    def test_a_low_dr2_imputed_site_at_a_model_position_survives(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(300, 0.10)])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({300})
        )
        assert stats.kept == 1

    def test_the_exemption_is_counted_separately(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(300, 0.10)])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({300})
        )
        assert stats.kept_ancestry_exempt == 1
        assert stats.kept_imputed == 0
        assert stats.dropped_low_dr2 == 0

    def test_a_non_model_low_dr2_site_still_drops(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [snv(300, 0.10), snv(301, 0.10)]
        )
        out = tmp_path / "out.vcf.gz"
        stats = filter_by_dr2(src, out, 0.8, ancestry_positions=frozenset({300}))

        assert stats.kept_ancestry_exempt == 1
        assert stats.dropped_low_dr2 == 1

        with pysam.VariantFile(str(out)) as vf:
            positions = [rec.pos for rec in vf]
        assert positions == [300]

    def test_a_measured_site_is_untouched_by_the_exemption(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [measured(100, 0.30)])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({100})
        )
        assert stats.kept_measured == 1
        assert stats.kept_ancestry_exempt == 0

    def test_a_model_site_above_the_floor_is_not_exempt(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(200, 0.99)])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({200})
        )
        assert stats.kept_imputed == 1
        assert stats.kept_ancestry_exempt == 0

    def test_an_imp_site_with_no_dr2_at_a_model_position_is_kept(self, tmp_path):
        row = f"chr{CHROM}\t500\t.\tC\tT\t.\tPASS\tAF=0.5;IMP\tGT\t0|1"

        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [row])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({500})
        )
        assert stats.kept_ancestry_exempt == 1
        assert stats.dropped_no_dr2 == 0

        src2 = write_beagle_output(tmp_path / "imputed2.vcf.gz", [row])
        off_model = filter_by_dr2(src2, tmp_path / "out2.vcf.gz", 0.8)
        assert off_model.dropped_no_dr2 == 1
        assert off_model.kept_ancestry_exempt == 0

    def test_mean_dr2_ignores_exempted_sites(self, tmp_path):
        src = write_beagle_output(
            tmp_path / "imputed.vcf.gz", [snv(200, 0.99), snv(300, 0.10)]
        )
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({300})
        )
        assert stats.mean_dr2 == pytest.approx(0.99)

    def test_a_symbolic_allele_at_a_model_position_is_still_dropped(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [structural(400, 0.10)])
        stats = filter_by_dr2(
            src, tmp_path / "out.vcf.gz", 0.8, ancestry_positions=frozenset({400})
        )
        assert stats.dropped_symbolic == 1
        assert stats.kept_ancestry_exempt == 0

    def test_without_positions_nothing_is_exempt(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(300, 0.10)])
        stats = filter_by_dr2(src, tmp_path / "out.vcf.gz", 0.8)
        assert stats.dropped_low_dr2 == 1


class TestFilteredFileLandsAtomically:
    """The filtered file is `impute()`'s resume marker (issue #39).

    A run interrupted mid-write used to leave a truncated file at the real
    path, which every later run accepted as a completed chromosome and
    concatenated into the genome. The file must only appear at its final name
    once it is complete and indexed.
    """

    def test_success_leaves_file_and_index(self, tmp_path):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(100, 0.99)])
        out = tmp_path / "chr21.filtered.vcf.gz"
        filter_by_dr2(src, out, 0.8)

        assert out.exists()
        assert out.with_name(out.name + ".tbi").exists()
        assert not out.with_name("chr21.filtered.partial.vcf.gz").exists()

    def test_failed_index_leaves_nothing_at_the_final_path(self, tmp_path, monkeypatch):
        src = write_beagle_output(tmp_path / "imputed.vcf.gz", [snv(100, 0.99)])
        out = tmp_path / "chr21.filtered.vcf.gz"

        def boom(*args, **kwargs):
            raise OSError("simulated index failure")

        monkeypatch.setattr(pysam, "tabix_index", boom)
        with pytest.raises(OSError):
            filter_by_dr2(src, out, 0.8)

        assert not out.exists()
        assert not out.with_name(out.name + ".tbi").exists()


class TestResumeKeepsRecordedCounters:
    """Issue #47. A chromosome skipped on resume because its filtered VCF

    already exists must contribute the counters it recorded when it was
    actually imputed -- never zeros. Before the fix, the resume branch built
    a fresh `ChromosomeImputationQC` and filled in only `sites_retained` by
    counting the cached file, so a resumed run's `imputation_qc.json` could
    not reconcile (`kept + dropped == total`) for any reused chromosome.
    """

    @pytest.fixture
    def imputable(self, monkeypatch, settings, tmp_path):
        """Make impute() runnable for chr21 without Beagle or a panel.

        conform_chromosome and _run_beagle are faked; filter_by_dr2 and the QC
        accounting under test are real.
        """
        calls = {"conform": 0, "beagle": 0}

        def fake_conform(sample_vcf, panel_vcf, chrom, out_vcf):
            calls["conform"] += 1
            stats = ConformStats(chrom=chrom)
            stats.total = 10
            stats.match = 7  # kept = 7
            stats.dropped_not_in_panel = 3
            return stats

        def fake_beagle(conformed, chrom, out_prefix, settings):
            calls["beagle"] += 1
            return write_beagle_output(
                Path(str(out_prefix) + ".vcf.gz"),
                [
                    measured(100, 0.30),
                    snv(200, 0.99),
                    snv(300, 0.10),
                    structural(400, 0.99),
                ],
            )

        monkeypatch.setattr(impute_stage, "conform_chromosome", fake_conform)
        monkeypatch.setattr(impute_stage, "_run_beagle", fake_beagle)
        monkeypatch.setattr(impute_stage, "require_file", lambda p, *a, **k: p)
        return calls

    @pytest.fixture
    def genotyped(self, tmp_path: Path) -> Path:
        return write_vcf(tmp_path / "genotyped.grch38.vcf.gz", [])

    def test_a_fresh_run_records_every_counter(self, imputable, genotyped, settings):
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.sites_input == 10
        assert c.sites_conformed == 7
        assert c.sites_dropped_conform == 3
        assert c.sites_imputed == 4
        assert c.sites_retained == 2
        assert c.dropped_low_dr2 == 1
        assert c.dropped_symbolic == 1
        assert c.dropped_no_dr2 == 0
        assert c.from_cache is False

    def test_a_resumed_chromosome_reports_the_original_counters(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert imputable["beagle"] == 1  # proves the second run really resumed
        assert c.from_cache is True
        assert c.sites_input == 10
        assert c.sites_conformed == 7
        assert c.sites_dropped_conform == 3
        assert c.sites_imputed == 4
        assert c.sites_retained == 2
        assert c.dropped_low_dr2 == 1
        assert c.dropped_symbolic == 1
        assert c.dropped_no_dr2 == 0

    def test_the_written_artifact_reconciles_after_a_resume(
        self, imputable, genotyped, settings
    ):
        """The done-criterion: read the artifact from disk, not the returned

        object, because the artifact is what issue #47 is about.
        """
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        qc_path = settings.sample_dir("s") / "imputation_qc.json"
        qc = ImputationQC.model_validate_json(qc_path.read_text())
        entry = qc.chromosomes[0]

        assert entry.reconciles is True
        assert entry.sites_input == 10

    def test_a_cache_with_no_sidecar_reports_unknown_not_zero(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        sidecar = settings.sample_dir("s") / "imputation" / "chr21.qc.json"
        sidecar.unlink()

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.sites_input is None
        assert c.reconciles is None
        assert c.sites_retained == 2  # recovered by counting the cached VCF
        assert c.from_cache is True

    def test_a_corrupt_sidecar_does_not_kill_the_resume(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        sidecar = settings.sample_dir("s") / "imputation" / "chr21.qc.json"
        sidecar.write_text("{ not json")

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.sites_input is None
        assert c.reconciles is None
        assert c.sites_retained == 2


class TestImputeWiresTheAncestrySites:
    """Issue #60. `impute()` must fetch the ancestry model's positions once and

    pass the right chromosome's slice into `filter_by_dr2`, without letting a
    missing model stop imputation.
    """

    @pytest.fixture
    def imputable(self, monkeypatch, settings, tmp_path):
        calls = {"conform": 0, "beagle": 0}

        def fake_conform(sample_vcf, panel_vcf, chrom, out_vcf):
            calls["conform"] += 1
            stats = ConformStats(chrom=chrom)
            stats.total = 10
            stats.match = 7
            stats.dropped_not_in_panel = 3
            return stats

        def fake_beagle(conformed, chrom, out_prefix, settings):
            calls["beagle"] += 1
            return write_beagle_output(
                Path(str(out_prefix) + ".vcf.gz"),
                [
                    measured(100, 0.30),
                    snv(200, 0.99),
                    snv(300, 0.10),
                    structural(400, 0.99),
                ],
            )

        monkeypatch.setattr(impute_stage, "conform_chromosome", fake_conform)
        monkeypatch.setattr(impute_stage, "_run_beagle", fake_beagle)
        monkeypatch.setattr(impute_stage, "require_file", lambda p, *a, **k: p)
        return calls

    @pytest.fixture
    def genotyped(self, tmp_path: Path) -> Path:
        return write_vcf(tmp_path / "genotyped.grch38.vcf.gz", [])

    def test_exempted_sites_reach_the_qc(
        self, imputable, genotyped, settings, monkeypatch
    ):
        monkeypatch.setattr(
            impute_stage.prs,
            "ancestry_model_positions",
            lambda settings, **kw: {"21": frozenset({300})},
        )
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.sites_ancestry_exempt == 1
        assert c.dropped_low_dr2 == 0
        assert c.sites_retained == 3

    def test_the_artifact_still_reconciles_with_exemptions(
        self, imputable, genotyped, settings, monkeypatch
    ):
        monkeypatch.setattr(
            impute_stage.prs,
            "ancestry_model_positions",
            lambda settings, **kw: {"21": frozenset({300})},
        )
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        qc_path = settings.sample_dir("s") / "imputation_qc.json"
        qc = ImputationQC.model_validate_json(qc_path.read_text())
        assert qc.chromosomes[0].reconciles is True

    def test_an_unavailable_model_does_not_stop_imputation(
        self, imputable, genotyped, settings, monkeypatch
    ):
        monkeypatch.setattr(
            impute_stage.prs, "ancestry_model_positions", lambda settings, **kw: None
        )
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.sites_retained == 2
        assert c.sites_ancestry_exempt == 0

    def test_positions_for_another_chromosome_are_not_applied(
        self, imputable, genotyped, settings, monkeypatch
    ):
        monkeypatch.setattr(
            impute_stage.prs,
            "ancestry_model_positions",
            lambda settings, **kw: {"22": frozenset({300})},
        )
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        c = qc.chromosomes[0]

        assert c.dropped_low_dr2 == 1
        assert c.sites_ancestry_exempt == 0


class TestCacheIsKeyedOnTheGenotypedVCF:
    """Issue #62. A cached chromosome is only reusable for the input it was
    built from. Keyed on existence alone, a re-`ingest` left every cached
    chromosome in place and the merged genome silently mixed old and new data.
    """

    @pytest.fixture
    def imputable(self, monkeypatch, settings, tmp_path):
        """Make impute() runnable for chr21/chr22 without Beagle or a panel.

        Writes each chromosome's fake Beagle output on its own contig (using
        `chrom` rather than the module-level `CHROM` constant that the other
        fixtures share), so a run that merges chr21 and chr22 together
        produces a genuinely sorted, mergeable output.
        """
        calls = {"conform": 0, "beagle": 0}

        def write_chrom_output(chrom: str, out_prefix: Path) -> Path:
            path = Path(str(out_prefix) + ".vcf.gz")
            lines = [
                "##fileformat=VCFv4.2",
                f"##contig=<ID=chr{chrom},length=46709983>",
                '##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency">',
                '##INFO=<ID=DR2,Number=A,Type=Float,Description="Dosage R-Squared">',
                '##INFO=<ID=IMP,Number=0,Type=Flag,Description="Imputed marker">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#"
                + "\t".join(
                    [
                        "CHROM",
                        "POS",
                        "ID",
                        "REF",
                        "ALT",
                        "QUAL",
                        "FILTER",
                        "INFO",
                        "FORMAT",
                        "SAMPLE",
                    ]
                ),
                f"chr{chrom}\t100\trs1\tC\tT\t.\tPASS\tDR2=0.30;AF=0.5\tGT\t0|1",
                f"chr{chrom}\t200\t.\tC\tT\t.\tPASS\tDR2=0.99;AF=0.5;IMP\tGT\t0|1",
            ]
            plain = path.with_suffix("")
            plain.write_text("\n".join(lines) + "\n")
            pysam.tabix_compress(str(plain), str(path), force=True)
            plain.unlink()
            pysam.tabix_index(str(path), preset="vcf", force=True)
            return path

        def fake_conform(sample_vcf, panel_vcf, chrom, out_vcf):
            calls["conform"] += 1
            stats = ConformStats(chrom=chrom)
            stats.total = 10
            stats.match = 7
            stats.dropped_not_in_panel = 3
            return stats

        def fake_beagle(conformed, chrom, out_prefix, settings):
            calls["beagle"] += 1
            return write_chrom_output(chrom, out_prefix)

        monkeypatch.setattr(impute_stage, "conform_chromosome", fake_conform)
        monkeypatch.setattr(impute_stage, "_run_beagle", fake_beagle)
        monkeypatch.setattr(impute_stage, "require_file", lambda p, *a, **k: p)
        return calls

    @pytest.fixture
    def genotyped(self, tmp_path: Path) -> Path:
        return write_vcf(
            tmp_path / "genotyped.grch38.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )

    def test_a_cache_from_a_different_genotyped_vcf_is_reimputed(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        assert imputable["beagle"] == 1

        write_vcf(
            genotyped,
            [{"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 1)}],
        )

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        assert imputable["beagle"] == 2
        assert qc.chromosomes[0].from_cache is False

    def test_an_unchanged_genotyped_vcf_still_resumes(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        assert imputable["beagle"] == 1
        assert qc.chromosomes[0].from_cache is True

    def test_rewriting_identical_content_still_resumes(
        self, imputable, genotyped, settings
    ):
        """Pins the choice of a content hash over size+mtime: bgzip output for
        identical input is byte-identical, so the cache must survive a rewrite.
        """
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        write_vcf(
            genotyped,
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        assert imputable["beagle"] == 1
        assert qc.chromosomes[0].from_cache is True

    def test_a_sidecar_without_a_fingerprint_still_resumes(
        self, imputable, genotyped, settings, caplog
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        sidecar = settings.sample_dir("s") / "imputation" / "chr21.qc.json"
        recorded = ChromosomeImputationQC.model_validate_json(sidecar.read_text())
        recorded.source_fingerprint = None
        sidecar.write_text(recorded.model_dump_json(indent=2))

        with caplog.at_level(logging.WARNING, logger="gene_analyser.impute"):
            _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        assert imputable["beagle"] == 1
        assert qc.chromosomes[0].from_cache is True
        assert "no recorded source" in caplog.text

    def test_the_qc_records_the_source_fingerprint(
        self, imputable, genotyped, settings
    ):
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        expected = impute_stage.source_fingerprint(genotyped)

        assert qc.source_fingerprint == expected
        assert qc.chromosomes[0].source_fingerprint == expected
        assert qc.chromosomes[0].filter_rule == FILTER_RULE_ID

        sidecar = settings.sample_dir("s") / "imputation" / "chr21.qc.json"
        recorded = ChromosomeImputationQC.model_validate_json(sidecar.read_text())
        assert recorded.source_fingerprint == expected
        assert recorded.filter_rule == FILTER_RULE_ID

    def test_sidecar_missing_filter_id_is_stale_for_clinical(
        self, imputable, genotyped, settings
    ):
        out = settings.sample_dir("s")
        dest_genotyped = out / "genotyped.grch38.vcf.gz"
        dest_genotyped.parent.mkdir(parents=True, exist_ok=True)
        dest_genotyped.write_bytes(genotyped.read_bytes())
        imputed_vcf, qc = impute_stage.impute(
            dest_genotyped, "s", settings, chromosomes=("21",)
        )

        # Stamped QC: usable for both ancestry and clinical
        assert results_stage.stale_imputed_reason(out, clinical=False) is None
        assert results_stage.stale_imputed_reason(out, clinical=True) is None

        # Rewrite QC with filter_rule=None
        qc.chromosomes[0].filter_rule = None
        (out / "imputation_qc.json").write_text(qc.model_dump_json())

        # Now clinical=True rejects it, but clinical=False still accepts it
        reason_clinical = results_stage.stale_imputed_reason(out, clinical=True)
        assert reason_clinical is not None
        assert "retention rule" in reason_clinical
        assert results_stage.stale_imputed_reason(out, clinical=False) is None

    def test_a_stale_carried_chromosome_is_merged_but_marks_the_run_inconsistent(
        self, imputable, genotyped, settings
    ):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        write_vcf(
            genotyped,
            [{"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 1)}],
        )

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("22",))

        assert qc.source_consistent is False
        assert {c.chrom for c in qc.chromosomes} >= {"21", "22"}

    def test_a_consistent_run_stays_consistent(self, imputable, genotyped, settings):
        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))
        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("22",))

        assert qc.source_consistent is True

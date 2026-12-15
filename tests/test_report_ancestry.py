"""Tests for haplogroups, mitochondrial sample QC, and family cross-check reporting."""

from __future__ import annotations

from gene_analyser import relatives
from gene_analyser.models import (
    AnalysisResult,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    Provenance,
)
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.report import (
    QUALITY_VERDICT_OK,
    build_context,
    render,
    render_markdown,
)

from ._report_helpers import full_result as full_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings
from .conftest import (
    write_text_vcf,
    write_vcf,
)


class TestHaplogroupsReport:
    def test_haplogroups_renders_in_ancestry_section(self, full_result, settings):
        from gene_analyser.models import HaplogroupResult

        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H2a2a1",
            mt_quality="0.9124",
            mt_sites_used=12,
            mt_tool="Haplogrep",
            mt_tool_version="3.3.2",
            mt_tree="phylotree-rcrs@17.2",
            y_haplogroup="R1b1a1b",
            y_sites_used=12,
            y_tool="yhaplo",
            y_tool_version="2.1.18",
        )
        html = render(full_result, settings)
        assert '<details class="report-section" id="ancestry"' in html
        ancestry_start = html.index('<details class="report-section" id="ancestry"')
        ancestry_end = html.index("</details>", ancestry_start)
        ancestry_inner = html[ancestry_start:ancestry_end]
        assert "Haplogroups — for interest only" in ancestry_inner
        assert (
            "Maternal line (mtDNA): <strong>H2a2a1</strong>, from 12 mitochondrial site(s)."
            in ancestry_inner
        )
        assert "Haplogrep quality" not in html
        assert "0.9124" not in html
        assert (
            "Paternal line (Y): <strong>R1b1a1b</strong> — from 12 Y site(s)."
            in ancestry_inner
        )
        assert (
            "Called with Haplogrep 3.3.2 (phylotree-rcrs@17.2) and yhaplo 2.1.18."
            in ancestry_inner
        )

    def test_haplogroups_renders_degraded_reasons(self, full_result, settings):
        from gene_analyser.models import HaplogroupResult

        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup=None,
            mt_reason="no mitochondrial variants observed",
            y_haplogroup=None,
            y_reason="input export was GRCh38; yhaplo requires GRCh37",
        )
        html = render(full_result, settings)
        assert "Haplogroups — for interest only" in html
        assert (
            "Maternal line (mtDNA): not determined — no mitochondrial variants observed"
            in html
        )
        assert (
            "Paternal line (Y): not determined — input export was GRCh38; yhaplo requires GRCh37"
            in html
        )

    def test_haplogroups_none_does_not_render_block(self, full_result, settings):
        full_result.haplogroups = None
        html = render(full_result, settings)
        assert "Haplogroups — for interest only" not in html
        assert "Haplogroups" not in html

    def test_private_mutation_count_renders_beside_haplogroup(
        self, full_result, settings
    ):
        from gene_analyser.models import HaplogroupResult

        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H2a2a1",
            mt_sites_used=12,
            mt_found_polys=20,
            mt_private_mutations=12,
            mt_private_nonsynonymous=5,
            mt_qc_status="noisy",
            mt_tool="Haplogrep",
        )
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "12 unexplained changes (5 amino-acid changing)" in html
        assert "Noisy" in html
        assert "12 unexplained changes (5 amino-acid changing)" in md
        assert "Noisy" in md

    def test_private_mutation_count_absent_when_unavailable(
        self, full_result, settings
    ):
        """A legacy HaplogroupResult never renders invented counts."""
        from gene_analyser.models import HaplogroupResult

        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H2a2a1", mt_sites_used=12, mt_tool="Haplogrep"
        )
        html = render(full_result, settings)
        assert "unexplained change" not in html


class TestMtSampleQcReport:
    """Mitochondrial sample QC in the report (issue #229).

    A noisy sample's MT finding goes to the artifact table and nowhere else;
    an unchecked one keeps its card but carries the not-quality-checked caveat.
    """

    MT_TEXT = (
        "This sample's mitochondrial reads carry 12 unexplained changes "
        "(5 amino-acid changing) against its haplogroup; that is the "
        "platform, not the person. Set aside."
    )
    UNAVAILABLE = (
        "Mitochondrial calls could not be quality-checked because the "
        "haplogroups stage did not run."
    )

    @staticmethod
    def _mt_finding(**kwargs):
        data = dict(
            rsid="rsMT8993",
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
        data.update(kwargs)
        return ClinicalFinding(**data)

    def test_noisy_finding_renders_in_artifact_table_not_look_into_this(
        self, full_result, settings
    ):
        from gene_analyser.models import HaplogroupResult

        full_result.clinical = [self._mt_finding(artifact_reason=self.MT_TEXT)]
        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H1",
            mt_private_mutations=12,
            mt_private_nonsynonymous=5,
            mt_qc_status="noisy",
        )
        ctx = build_context(full_result, settings)
        assert [f.rsid for f in ctx["artifact_clinical"]] == ["rsMT8993"]
        assert ctx["gp_handoff"] == []
        assert not any(
            r.finding_ref == "rsMT8993"
            for r in ctx["genetic_recommendations"]
            if r.category in (RecCategory.CONFIRMATORY, RecCategory.FAMILY)
        )
        html = render(full_result, settings)
        acting = html[
            html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")
        ]
        assert "rsMT8993" not in acting
        assert "Set aside as probable genotyping artifacts" in html
        md = render_markdown(full_result, settings)
        assert "Set aside as probable genotyping artifacts" in md
        assert "rsMT8993" in md

    def test_not_run_adds_caveat_to_mt_card_and_about_this_file(
        self, full_result, settings
    ):
        from gene_analyser.models import HaplogroupResult

        full_result.clinical = [
            self._mt_finding(rsid="rsMT1"),
            self._mt_finding(
                rsid="rsN1",
                chrom="1",
                pos=100,
                ref="A",
                alt="G",
                genotype="1/1",
                zygosity="homozygous_alt",
                gene="NUCG",
            ),
        ]
        full_result.haplogroups = HaplogroupResult(mt_haplogroup="H1")
        ctx = build_context(full_result, settings)
        mt_recs = [
            r for r in ctx["genetic_recommendations"] if r.finding_ref == "rsMT1"
        ]
        nuclear_recs = [
            r for r in ctx["genetic_recommendations"] if r.finding_ref == "rsN1"
        ]
        assert mt_recs and nuclear_recs
        assert all(self.UNAVAILABLE in r.caveats for r in mt_recs)
        assert all(self.UNAVAILABLE not in r.caveats for r in nuclear_recs)
        assert ctx["mt_qc_unavailable"] is True
        for html in (
            render(full_result, settings),
            render_markdown(full_result, settings),
        ):
            assert self.UNAVAILABLE in html  # card caveat
            assert "About this file" in html

    def test_absent_haplogroups_also_counts_as_unavailable(self, full_result, settings):
        full_result.clinical = [self._mt_finding()]
        full_result.haplogroups = None
        html = render(full_result, settings)
        assert self.UNAVAILABLE in html

    def test_ok_status_gets_no_unavailable_caveat(self, full_result, settings):
        from gene_analyser.models import HaplogroupResult

        full_result.clinical = [self._mt_finding()]
        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H1",
            mt_private_mutations=1,
            mt_private_nonsynonymous=0,
            mt_qc_status="ok",
        )
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert self.UNAVAILABLE not in html
        assert self.UNAVAILABLE not in md


class TestFamilyCrossChecks:
    """Issue #248: family cross-checks against a second local sample."""

    NOISY_REASON = (
        "This sample's mitochondrial reads carry 12 unexplained changes "
        "(5 amino-acid changing) against its haplogroup; that is the "
        "platform, not the person. Set aside."
    )

    @staticmethod
    def _mt_finding(**kwargs):
        data = dict(
            rsid="rsMT8993",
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
        data.update(kwargs)
        return ClinicalFinding(**data)

    @staticmethod
    def _relative_result(
        sample_id: str,
        *,
        inferred_sex: str | None = "female",
        mt_haplogroup: str | None = "H2a2",
    ) -> AnalysisResult:
        haplogroups = None
        if mt_haplogroup is not None:
            haplogroups = HaplogroupResult(
                mt_haplogroup=mt_haplogroup, mt_qc_status="ok"
            )
        return AnalysisResult(
            provenance=Provenance(
                sample_id=sample_id,
                source="23andMe",
                inferred_sex=inferred_sex,
            ),
            haplogroups=haplogroups,
        )

    def _prepare_child(self, full_result: AnalysisResult) -> AnalysisResult:
        full_result.clinical = [
            self._mt_finding(),
            full_result.clinical[0],  # measured BRCA1 het
        ]
        full_result.haplogroups = HaplogroupResult(
            mt_haplogroup="H2a2a1", mt_qc_status="ok"
        )
        return full_result

    def test_homoplasmic_call_absent_in_mother_is_set_aside(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "MT", "pos": 8993, "ref": "T", "alt": "C", "gt": (0,)},
            ],
            contigs=("MT",),
        )
        loaded = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("relative-xyz"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        mt = next(f for f in out.clinical if f.rsid == "rsMT8993")
        assert mt.artifact_reason == relatives.MATERNAL_ARTIFACT_REASON
        html = render(out, settings)
        md = render_markdown(out, settings)
        assert relatives.MATERNAL_ARTIFACT_REASON in html
        assert relatives.MATERNAL_ARTIFACT_REASON in md

    def test_maternal_reason_wins_over_an_existing_one(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        child.clinical = [
            self._mt_finding(artifact_reason=self.NOISY_REASON),
            child.clinical[1],
        ]
        vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "MT", "pos": 8993, "ref": "T", "alt": "C", "gt": (0,)},
            ],
            contigs=("MT",),
        )
        loaded = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("relative-xyz"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        mt = next(f for f in out.clinical if f.rsid == "rsMT8993")
        assert mt.artifact_reason == relatives.MATERNAL_ARTIFACT_REASON
        assert self.NOISY_REASON not in (mt.artifact_reason or "")

    def test_shared_heterozygous_call_gains_the_shared_line(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "MT", "pos": 8993, "ref": "T", "alt": "C", "gt": (0,)},
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)},
            ],
            contigs=("1", "MT"),
        )
        loaded = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("relative-xyz"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        shared = "also present in mother; a shared call is unlikely to be a misread"
        html = render(out, settings)
        md = render_markdown(out, settings)
        assert shared in html
        assert shared in md

    def test_sibling_non_carrier_gains_no_inference(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        vcf = write_vcf(
            tmp_path / "sib.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 0)},
            ],
            contigs=("1",),
        )
        loaded = relatives.LoadedRelative(
            relation="sibling",
            result=self._relative_result("relative-xyz", inferred_sex="male"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        html = render(out, settings)
        md = render_markdown(out, settings)
        assert "not present in sibling" in html
        assert "not present in sibling" in md
        assert relatives.BOTH_PARENTS_ABSENT_LINE not in html
        assert relatives.BOTH_PARENTS_ABSENT_LINE not in md

    def test_absent_in_both_parents_only_with_both(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        mother_vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 0)},
            ],
            contigs=("1",),
        )
        father_vcf = write_vcf(
            tmp_path / "father.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 0)},
            ],
            contigs=("1",),
        )
        mother = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("rel-mother"),
            genotyped=mother_vcf,
        )
        father = relatives.LoadedRelative(
            relation="father",
            result=self._relative_result("rel-father", inferred_sex="male"),
            genotyped=father_vcf,
        )
        both = relatives.cross_check(child, [mother, father])
        html_both = render(both, settings)
        md_both = render_markdown(both, settings)
        assert relatives.BOTH_PARENTS_ABSENT_LINE in html_both
        assert relatives.BOTH_PARENTS_ABSENT_LINE in md_both

        only_mother = relatives.cross_check(child, [mother])
        html_one = render(only_mother, settings)
        md_one = render_markdown(only_mother, settings)
        assert relatives.BOTH_PARENTS_ABSENT_LINE not in html_one
        assert relatives.BOTH_PARENTS_ABSENT_LINE not in md_one

    def test_sex_mismatch_for_a_claimed_father_is_a_data_quality_item(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        vcf = write_vcf(tmp_path / "claimed-father.vcf.gz", [], contigs=("1",))
        loaded = relatives.LoadedRelative(
            relation="father",
            result=self._relative_result(
                "relative-xyz", inferred_sex="female", mt_haplogroup=None
            ),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        title = "The sample given as the father does not look male"
        html = render(out, settings)
        md = render_markdown(out, settings)
        acting = html[
            html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")
        ]
        assert title in acting
        md_acting = md[md.index("## Look into this") : md.index("## Worth knowing")]
        assert title in md_acting
        ctx = build_context(out, settings)
        assert ctx["quality_verdict"] != QUALITY_VERDICT_OK
        assert title in ctx["quality_verdict"]

    def test_haplogroup_mismatch_blocks_the_mitochondrial_comparison(
        self, full_result, settings, tmp_path
    ):
        child = self._prepare_child(full_result)
        vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "MT", "pos": 8993, "ref": "T", "alt": "C", "gt": (0,)},
            ],
            contigs=("MT",),
        )
        loaded = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("relative-xyz", mt_haplogroup="U5b2"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        mt = next(f for f in out.clinical if f.rsid == "rsMT8993")
        assert mt.artifact_reason is None
        html = render(out, settings)
        md = render_markdown(out, settings)
        assert relatives.MT_LINE_MISMATCH in html
        assert relatives.MT_LINE_MISMATCH in md
        assert relatives.MATERNAL_ARTIFACT_REASON not in html
        assert relatives.MATERNAL_ARTIFACT_REASON not in md

    def test_relative_sample_id_never_renders(self, full_result, settings, tmp_path):
        child = self._prepare_child(full_result)
        vcf = write_vcf(
            tmp_path / "mother.vcf.gz",
            [
                {"chrom": "MT", "pos": 8993, "ref": "T", "alt": "C", "gt": (0,)},
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)},
            ],
            contigs=("1", "MT"),
        )
        loaded = relatives.LoadedRelative(
            relation="mother",
            result=self._relative_result("relative-xyz"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        html = render(out, settings)
        md = render_markdown(out, settings)
        assert "relative-xyz" not in html
        assert "relative-xyz" not in md

    def test_mt_lines_consistent_prefix_rule(self):
        assert relatives.mt_lines_consistent("H2a2a1", "H2a2") is True
        assert relatives.mt_lines_consistent("h2a2", "H2A2A1") is True
        assert relatives.mt_lines_consistent("H2a2a1", "H2a2a1") is True
        assert relatives.mt_lines_consistent("H2a2a1", "U5b2") is False
        assert relatives.mt_lines_consistent(None, "H2a2") is None
        assert relatives.mt_lines_consistent("H2a2", "") is None

    def test_alt_dot_row_is_absent_not_missing(self, full_result, tmp_path):
        child = self._prepare_child(full_result)
        vcf = write_text_vcf(
            tmp_path / "sib.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": ".", "gt": "0/0"}],
            contigs=("1",),
        )
        loaded = relatives.LoadedRelative(
            relation="sibling",
            result=self._relative_result("relative-xyz"),
            genotyped=vcf,
        )
        out = relatives.cross_check(child, [loaded])
        het = next(
            row for row in out.family.checks[0].het_calls if row.ref == "rs80357906"
        )
        assert het.status == "absent"
        assert het.line == "not present in sibling"

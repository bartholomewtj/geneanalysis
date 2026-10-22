"""Tests for report rendering.

The report is where a hedged, well-qualified result can quietly become an
overconfident claim, so these tests assert on what the reader is actually told:
that imputed findings are separated from measured ones, that low-coverage scores
are withheld, and that the medical disclaimer is unconditional.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gene_analyser import pgx
from gene_analyser import recommend
from gene_analyser import relatives
from gene_analyser import report as report_module
from gene_analyser.catalogue import validate as validate_catalogue
from gene_analyser.config import Settings
from .rich_fixture import (
    html_section_ids,
    html_section_slices,
    report_settings,
    rich_result,
    shared_caveat_counts,
)
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    CarrierCoverage,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    Confidence,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    LimitedEvidence,
    LimitedNote,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    PRSFinding,
    Profile,
    Provenance,
    SexAtBirth,
    SourceKind,
    TOPIC_LABELS,
)
from gene_analyser.recommend import (
    GRADE_RANK,
    Actionability,
    Category as RecCategory,
    EvidenceGrade,
    Recommendation,
)
from .conftest import write_text_vcf, write_vcf
from gene_analyser.report import (
    ANCESTRY_REPORT_HEADING,
    CARRIER_REPORT_HEADING,
    GP_TEST_MT,
    GP_TEST_NUCLEAR,
    HAPLOGROUP_SECTION,
    QUALITY_VERDICT_OK,
    REPORT_BODY_ORDER,
    SUPERPOP_TO_GNOMAD_GROUP,
    SYNTHETIC_BANNER,
    build_context,
    plain_condition,
    plain_significance,
    population_frequency_text,
    render,
    render_card,
    render_gp_card,
    render_markdown,
    short_gap_reason,
    write,
    write_all,
    write_card,
    write_gp_card,
)


def _story_finding(**kwargs):
    data = dict(id="rs-story", name="Story SNP", gene="GENE", category=Category.NUTRITION,
                tier="preliminary", genotype="0/1", interpretation="A genotype", status=PanelStatus.MEASURED,
                citation="Paper 2020", function="Gene function", story="Paper finding", headline="Headline")
    data.update(kwargs)
    return PanelFinding(**data)


def _assert_no_external_requests(html: str) -> None:
    """Genomic data is sensitive; the report must not phone home.

    Inline scripts are permitted only when they contain no URLs or CDN references
    and have no external `src`.
    """
    for marker in ("http://", "https://", "//cdn"):
        assert marker not in html, f"report references external resource: {marker}"
    assert not re.search(r"<script[^>]*\bsrc\b", html, re.IGNORECASE), (
        "report includes external script tag"
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


@pytest.fixture
def provenance() -> Provenance:
    return Provenance(
        sample_id="testsample",
        source="23andMe",
        source_files=["genome.txt"],
        build_original=37,
        build_detected=True,
        snp_count=638_000,
        chip="GSA v3",
        inferred_sex="Female",
    )


@pytest.fixture
def wgs_provenance() -> Provenance:
    return Provenance(
        sample_id="wgs-sample",
        source="vcf",
        source_files=["sample.vcf.gz"],
        source_kind=SourceKind.WGS,
        build_original=38,
        build_detected=False,
        snp_count=4_000_000,
        inferred_sex="Female",
    )


@pytest.fixture
def wgs_result(wgs_provenance: Provenance) -> AnalysisResult:
    return AnalysisResult(
        provenance=wgs_provenance,
        imputation=None,
        clinical=[
            ClinicalFinding(
                chrom="1",
                pos=1000,
                ref="A",
                alt="G",
                rsid="rsWGS0001",
                genotype="0/1",
                zygosity="heterozygous",
                gene="BRCA1",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                conditions=["Hereditary breast ovarian cancer syndrome"],
                origin=GenotypeOrigin.MEASURED,
            ),
        ],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            ),
        ],
        panel=[
            PanelFinding(
                id="rs-wgs-panel",
                name="A measured site",
                gene="GENE",
                category=Category.NUTRITION,
                tier="preliminary",
                genotype="0/1",
                interpretation="A genotype at this site.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            ),
        ],
    )


@pytest.fixture
def full_result(provenance: Provenance) -> AnalysisResult:
    return AnalysisResult(
        provenance=provenance,
        imputation=ImputationQC(
            panel="1000g",
            min_dr2=0.8,
            chromosomes=[
                ChromosomeImputationQC(
                    chrom="1",
                    sites_input=50_000,
                    sites_conformed=49_000,
                    sites_dropped_conform=1_000,
                    sites_imputed=3_000_000,
                    sites_retained=1_200_000,
                    mean_dr2=0.94,
                )
            ],
        ),
        ancestry=AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.98,
            probabilities={"EUR": 0.98, "SAS": 0.01},
            mixture={"EUR": 0.95, "SAS": 0.05},
            coverage=0.85,
            n_variants_used=4000,
        ),
        prs=[
            PRSFinding(
                pgs_id="PGS000004",
                trait="Breast cancer",
                score=1.23,
                percentile=92.0,
                weight_mass_coverage=0.95,
                effective_coverage=0.95,
                variants_total=313,
                variants_matched=300,
                match_rate=0.96,
                coverage_tier="reliable",
            ),
            PRSFinding(
                pgs_id="PGS000765",
                trait="Poorly covered trait",
                score=0.5,
                percentile=55.0,
                weight_mass_coverage=0.30,
                effective_coverage=0.30,
                variants_total=1000,
                variants_matched=300,
                coverage_tier="unreliable",
            ),
        ],
        clinical=[
            ClinicalFinding(
                chrom="1",
                pos=1000,
                ref="A",
                alt="G",
                rsid="rs80357906",
                genotype="0/1",
                zygosity="heterozygous",
                gene="BRCA1",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                conditions=["Hereditary breast ovarian cancer syndrome"],
                origin=GenotypeOrigin.MEASURED,
            ),
            ClinicalFinding(
                chrom="2",
                pos=5000,
                ref="C",
                alt="T",
                rsid="rs999999",
                genotype="0/1",
                zygosity="heterozygous",
                gene="MYGENE",
                clinical_significance="Likely_pathogenic",
                review_status="criteria_provided,_multiple_submitters,_no_conflicts",
                review_stars=2,
                conditions=["Hereditary breast ovarian cancer syndrome"],
                origin=GenotypeOrigin.IMPUTED,
                dr2=0.88,
            ),
        ],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
                recommendations=["Reduce the starting dose to 25 mg daily and monitor."],
            ),
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="CYP2D6 activity depends on gene deletions...",
                drugs=["codeine", "tramadol"],
            ),
        ],
    )


HEADING = "Limited evidence (single submitter) - shown because you asked"


def _limited_clinical():
    return ClinicalFinding(
        chrom="1", pos=4444, ref="A", alt="G", rsid="rs4444444",
        genotype="0/1", zygosity="heterozygous", gene="LIMGENE",
        clinical_significance="Pathogenic",
        review_status="criteria_provided,_single_submitter", review_stars=1,
        origin=GenotypeOrigin.MEASURED, evidence_tier="limited",
    )


class TestLimitedClinicalBlock:
    def test_block_absent_when_no_limited_findings(self, full_result, settings):
        assert HEADING not in render(full_result, settings)
        assert HEADING not in render_markdown(full_result, settings)

    def test_block_present_and_collapsed_when_limited_findings_exist(self, full_result, settings):
        result = full_result.model_copy(update={"clinical": [*full_result.clinical, _limited_clinical()]})
        html = render(result, settings)
        assert HEADING in html
        start = html.index(HEADING)
        appendix_start = html.rfind('<details class="report-section" id="appendix"', 0, start)
        assert appendix_start != -1
        assert " open" not in html[appendix_start:start]
        end = html.index("</details>", start)
        fragment = html[start:end]
        assert "rs4444444" in fragment and "1★" in fragment and "measured" in fragment

    def test_limited_row_is_not_in_evidence_tables(self, full_result, settings):
        result = full_result.model_copy(update={"clinical": [*full_result.clinical, _limited_clinical()]})
        context = build_context(result, settings)
        assert context["limited_clinical"][0].rsid == "rs4444444"
        assert all("rs4444444" not in {f.rsid for f in context[k]} for k in ("measured_clinical", "imputed_clinical", "artifact_clinical"))
        assert all("rs4444444" not in {f.rsid for f in s["measured_clinical"] + s["imputed_clinical"]} for s in context["categories"])

    def test_recommendations_and_counts_ignore_limited(self, full_result, settings):
        plain = build_context(full_result, settings)
        result = full_result.model_copy(update={"clinical": [*full_result.clinical, _limited_clinical()]})
        limited = build_context(result, settings)
        for key in ("actionable_count", "grade_counts", "suppressed_prs", "briefing", "recommendations", "worth_acting_on"):
            assert limited[key] == plain[key]

    def test_markdown_renders_the_block_only_when_nonempty(self, full_result, settings):
        result = full_result.model_copy(update={"clinical": [*full_result.clinical, _limited_clinical()]})
        assert HEADING in render_markdown(result, settings)
        assert "<details>" in render_markdown(result, settings)
        assert "rs4444444" in render_markdown(result, settings)

    def test_limited_artifact_is_counted_not_listed(self, full_result, settings):
        finding = _limited_clinical().model_copy(update={"artifact_reason": "synthetic artifact"})
        listed = _limited_clinical().model_copy(update={"rsid": "rs-listed"})
        result = full_result.model_copy(update={"clinical": [*full_result.clinical, listed, finding]})
        context = build_context(result, settings)
        assert context["limited_artifact_clinical"] == [finding]
        assert context["limited_clinical"] == [listed]
        assert context["artifact_clinical"] == []
        html = render(result, settings)
        assert "rs4444444" not in html
        assert "set aside" in html


class TestImputedPanel:
    def _imputed(self):
        return _story_finding(
            id="rs-imputed", name="Imputed catalogue tag", status=PanelStatus.IMPUTED,
            dr2=0.95, story="Imputed story", function="Imputed function",
        )

    def test_imputed_panel_findings_get_their_own_bucket(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(), self._imputed()]})
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if self._imputed().category is s["category"])
        assert section["panel_imputed"] == [result.panel[1]]
        assert result.panel[1] not in section["panel"]
        assert not section["panel_typical"] or result.panel[1] not in section["panel_typical"]
        assert ctx["catalogue_checked"] == 1
        assert ctx["catalogue_imputed"] == 1

    def test_imputed_panel_finding_is_not_in_genotype_unmeasured(self, full_result, settings):
        ctx = build_context(full_result.model_copy(update={"panel": [self._imputed()]}), settings)
        assert self._imputed().id not in {f.id for f in ctx["genotype_unmeasured"]}

    def test_imputed_panel_finding_does_not_become_a_card(self, full_result, settings):
        ctx = build_context(full_result.model_copy(update={"panel": [self._imputed()]}), settings)
        assert not ctx["genotype_cards"]

    def test_a_section_with_only_imputed_catalogue_rows_is_not_empty(self, full_result, settings):
        ctx = build_context(full_result.model_copy(update={"panel": [self._imputed()]}), settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.NUTRITION)
        assert section["empty"] is False

    def test_section_with_only_not_on_chip_is_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs123",
            name="Metabolism SNP",
            gene="MET1",
            category=Category.METABOLISM,
            tier="supported",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.METABOLISM)
        assert section["empty"] is True

    def test_section_with_named_not_on_chip_is_not_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs123",
            name="Metabolism SNP",
            gene="MET1",
            category=Category.METABOLISM,
            tier="supported",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
            named=True,
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.METABOLISM)
        assert section["empty"] is False
        html = render(result, settings)
        assert "Metabolism" in html
        assert "Could not be checked on this input:" in html
        assert "Metabolism SNP" in html

    def test_section_with_unmeasured_curiosity_is_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs-curiosity-unmeasured",
            name="Curiosity Unmeasured",
            gene="CUR1",
            category=Category.BRAIN_NERVOUS,
            tier="curiosity",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.BRAIN_NERVOUS)
        assert section["empty"] is True

    def test_section_with_measured_curiosity_is_not_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs-curiosity-measured",
            name="Curiosity Measured",
            gene="CUR2",
            category=Category.BRAIN_NERVOUS,
            tier="curiosity",
            genotype="0/1",
            interpretation="Measured curiosity",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.BRAIN_NERVOUS)
        assert section["empty"] is False

    def test_haplogroups_sets_fitness_section_not_empty(self, provenance, settings):
        from gene_analyser.models import HaplogroupResult

        result = AnalysisResult(
            provenance=provenance,
            haplogroups=HaplogroupResult(
                mt_haplogroup="H1",
                mt_sites_used=10,
                mt_tool="Haplogrep",
                y_haplogroup="R1b",
                y_sites_used=10,
                y_tool="yhaplo",
            ),
        )
        ctx = build_context(result, settings)
        section = next(s for s in ctx["categories"] if s["category"] is Category.FITNESS_TRAITS)
        assert section["empty"] is False
        html = render(result, settings)
        assert "Haplogroups — for interest only" in html

    def test_medications_empty_flag_with_uncallable_or_callable_pgx(self, provenance, settings):
        uncallable_only = AnalysisResult(
            provenance=provenance,
            pgx=[PgxFinding(gene="CYP2D6", uncallable_reason="Structural variation", drugs=["codeine"])],
        )
        ctx1 = build_context(uncallable_only, settings)
        meds1 = next(s for s in ctx1["categories"] if s["category"] is Category.MEDICATIONS)
        assert meds1["empty"] is False

        callable_pgx = AnalysisResult(
            provenance=provenance,
            pgx=[PgxFinding(gene="CYP2C19", diplotype="*1/*2", phenotype="Intermediate metabolizer", drugs=["clopidogrel"])],
        )
        ctx2 = build_context(callable_pgx, settings)
        meds2 = next(s for s in ctx2["categories"] if s["category"] is Category.MEDICATIONS)
        assert meds2["empty"] is False

        tagged_pgx = AnalysisResult(
            provenance=provenance,
            pgx=[PgxFinding(gene="HLA-B*57:01", diplotype="Non-carrier", phenotype="Normal risk", drugs=["abacavir"], is_tagged=True)],
        )
        ctx3 = build_context(tagged_pgx, settings)
        meds3 = next(s for s in ctx3["categories"] if s["category"] is Category.MEDICATIONS)
        assert meds3["empty"] is False

    def test_no_recommendation_comes_from_an_imputed_catalogue_row(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [self._imputed()],
                "clinical": [],
                "pgx": [],
                "prs": [],
                "provenance": full_result.provenance.model_copy(update={"build_detected": False}),
            }
        )
        ctx = build_context(result, settings)
        assert ctx["recommendations"] == []

    def test_html_imputed_block_only_when_nonempty(self, full_result, settings):
        empty = render(full_result.model_copy(update={"panel": []}), settings)
        present = render(full_result.model_copy(update={"panel": [self._imputed()]}), settings)
        assert "Catalogue — imputed, lower confidence" not in empty
        assert "Catalogue — imputed, lower confidence" in present


class TestArchivedPanelCollapse:
    def test_not_on_chip_is_not_a_finding_row(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-unmeasured",
                name="UnmeasuredTagSNP",
                gene="GENEX",
                category=Category.NUTRITION,
                tier="supported",
                genotype="0/0",
                interpretation="Not assayed",
                status=PanelStatus.NOT_ON_CHIP,
                citation="Paper 2020",
            )
        ]
        html = render(full_result, settings)
        assert "UnmeasuredTagSNP" not in html
        assert "<code>not_on_chip</code>" not in html
        assert "1 catalogue entry not measured on this chip." in html
        assert "<h2>Nutrition</h2>" not in html

    def test_exception_is_lead_table_row(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-exception",
                name="ExceptionSNP",
                gene="F5",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/1",
                interpretation="Heterozygous carrier of Factor V Leiden.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            )
        ]
        html = render(full_result, settings)
        assert "ExceptionSNP" in html
        typical_details = [
            m.group(0) for m in re.finditer(r'<details class="rec-more">[\s\S]*?</details>', html)
            if "typical genotype" in m.group(0)
        ]
        assert not any("ExceptionSNP" in d for d in typical_details)
        assert "supported" in html

    def test_typical_measured_is_inside_details(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-typical",
                name="TypicalSNP",
                gene="LPA",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/0",
                interpretation="No copies of the raising allele.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            )
        ]
        html = render(full_result, settings)
        assert "TypicalSNP" in html
        typical_details = [
            m.group(0) for m in re.finditer(r'<details class="rec-more">[\s\S]*?</details>', html)
            if "typical genotype" in m.group(0)
        ]
        assert len(typical_details) == 1
        assert "TypicalSNP" in typical_details[0]


class TestCarrierCoverage:
    def _row(self, **kwargs):
        data = dict(gene="CFTR", condition="Cystic fibrosis", inheritance="AR",
                    callable=True, note="coverage", sites_total=2, assayed=1,
                    imputed=0, not_covered=1, findings=0)
        data.update(kwargs)
        return CarrierCoverage(**data)

    def test_context_exposes_carrier_coverage(self, full_result, settings):
        row = self._row()
        context = build_context(full_result.model_copy(update={"carrier_coverage": [row]}), settings)
        assert context["carrier_coverage"] == [row]

    def test_html_renders_coverage_table_without_clear_language(self, full_result, settings):
        row = self._row()
        html = render(full_result.model_copy(update={"carrier_coverage": [row]}), settings)
        assert "Carrier screening: what this array could see" in html
        assert "These are the pathogenic variants ClinVar lists" in html
        assert "Finding nothing at the <strong>assayed</strong> sites says only that those sites were checked" in html
        assert "Imputed counts are inferred, not tested." in html
        assert "Sites this run could read" not in html
        assert "Assayed / imputed / not covered" in html
        table = html.split('id="carrier-coverage"', 1)[1]
        assert "clear" not in table.lower() and "negative" not in table.lower()

    def test_uncallable_row_and_viewer_render(self, full_result, settings):
        row = self._row(gene="SMN1", condition="Spinal muscular atrophy",
                        callable=False, sites_total=None, assayed=None,
                        imputed=None, not_covered=None,
                        note="copy number is not measured")
        result = full_result.model_copy(update={"carrier_coverage": [row]})
        html = render(result, settings)
        assert "cannot be called from an array" in html
        from fastapi.testclient import TestClient
        from gene_analyser.viewer import create_app
        viewer_html = TestClient(create_app("demo", loader=lambda _: result)).get("/").text
        assert "Carrier screening: what this array could see" in viewer_html
        assert "cannot be called from an array" in viewer_html

    def test_landing_lead_does_not_contain_coverage_table(self, full_result, settings):
        html = render(full_result.model_copy(update={"carrier_coverage": [self._row()]}), settings)
        lead = html.split('<main', 1)[1].split('id="carrier-coverage"', 1)[0]
        assert "Carrier screening: what this array could see" not in lead


class TestRendering:
    def test_limited_defaults_false(self, full_result, settings):
        assert build_context(full_result, settings)["limited"] is False
        assert build_context(full_result, settings, limited=True)["limited"] is True

    def test_genotype_cards_and_rows_partition_measured_panel(self, full_result, settings):
        noteworthy_story = _story_finding(id="rs-card", genotype="1/1", noteworthy_genotypes=["1/1"])
        typical_story = _story_finding(id="rs-story")
        no_story = _story_finding(id="rs-row", function=None, story=None, headline=None)
        result = full_result.model_copy(update={"panel": [noteworthy_story, typical_story, no_story]})
        context = build_context(result, settings)
        cards = {c["finding"].id for c in context["genotype_cards"]}
        rows = {f.id for f in context["genotype_rows"]}
        assert cards == {"rs-card"}
        assert rows == {"rs-row"}
        assert "rs-story" not in cards
        assert "rs-story" not in rows

    def test_entry_without_a_story_keeps_the_table(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(), _story_finding(id="rs-plain", name="Plain SNP", function=None, story=None, headline=None)]})
        context = build_context(result, settings)
        assert "rs-plain" in {f.id for f in context["genotype_rows"]}
        assert "rs-plain" not in {c["finding"].id for c in context["genotype_cards"]}
        html = render(result, settings)
        assert "Plain SNP" in html
        assert "<details" in html and "typical genotype" in html
        assert "Also checked, usual result" in html
        assert "Story SNP" in html
        md = render_markdown(result, settings)
        assert "Plain SNP" not in md
        assert "typical genotype" in md
        assert "Also checked, usual result: Story SNP." in md

    def test_snp_card_renders_function_genotype_finding_citation(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(function="Gene function text", story="Paper finding text", citation="Somebody 1999", genotype="1/1", noteworthy_genotypes=["1/1"])]})
        html = render(result, settings)
        for text in ("Gene function text", "1/1", "Paper finding text", "Somebody 1999"):
            assert text in html
        assert "An association, not an instruction." in html
        assert 'class="snp-card"' in html
        assert "<strong>Your genotype.</strong>" in html
        assert "<strong>What this means for you.</strong>" in html
        assert "<strong>What the gene does.</strong>" in html
        assert "<strong>What the paper found.</strong>" in html
        genotype_line = html[html.index("snp-genotype"):html.index("snp-for-you")]
        assert "A genotype" not in genotype_line
        assert "A genotype" in html[html.index("snp-for-you"):]

    def test_markdown_card_splits_genotype_and_meaning(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(interpretation="A genotype", genotype="1/1", noteworthy_genotypes=["1/1"])]})
        md = render_markdown(result, settings)
        assert "- Your genotype: `1/1`" in md
        assert "- What this means for you: A genotype" in md
        assert "`1/1` — A genotype" not in md

    def test_card_prefers_for_you_over_interpretation(self, full_result, settings):
        finding = _story_finding(
            genotype="1/1",
            noteworthy_genotypes=["1/1"],
            interpretation="Lab sentence.",
            for_you="You have a slightly higher chance of example trait than people without this variant in the studies this is based on. Not a diagnosis.",
        )
        result = full_result.model_copy(update={"panel": [finding]})
        html = render(result, settings)
        md = render_markdown(result, settings)
        for text in (html, md):
            assert "slightly higher chance of example trait" in text
            start = text.index("What this means for you")
            chunk = text[start:start + 280]
            assert "Lab sentence." not in chunk

    def test_for_you_lives_on_the_card_not_as_a_lead_section(self, full_result, settings):
        assert 'id="for-you"' not in render(full_result, settings)
        result = full_result.model_copy(update={"panel": [_story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])]})
        html = render(result, settings)
        md = render_markdown(result, settings)
        assert html.index('id="chapter-nutrition"') < html.index("What this means for you")
        assert md.index("### GENE") < md.index("What this means for you")
        assert md.index("## Nutrition") < md.index("What this means for you")
        landing = report_module.template_environment().get_template("landing.html.j2").render(
            **build_context(result, settings)
        )
        assert 'id="for-you"' not in landing
        assert 'class="snp-for-you"' in landing

    def test_snp_cards_carry_a_search_attribute(self, full_result, settings):
        """The landing search box matches SNP cards through data-search."""
        result = full_result.model_copy(update={"panel": [
            _story_finding(id="rs111", gene="GENEA", name="Alpha SNP", story="alphastory sentinel", genotype="1/1", noteworthy_genotypes=["1/1"]),
            _story_finding(id="rs222", gene="GENEB", name="Beta SNP", story="betastory sentinel", genotype="1/1", noteworthy_genotypes=["1/1"]),
        ]})
        html = render(result, settings)
        cards = re.findall(r'<article class="snp-card"[^>]*>', html)
        assert len(cards) == 2
        joined = "\n".join(cards)
        for token in ("rs111", "genea", "alpha snp", "alphastory",
                      "rs222", "geneb", "beta snp", "betastory"):
            assert token in joined, token
        alpha = next(c for c in cards if "rs111" in c)
        assert "betastory" not in alpha

    def test_markdown_card_escapes_catalogue_text(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(story="Effect | size and an _emphasis_ marker", genotype="1/1", noteworthy_genotypes=["1/1"])]})
        md = render_markdown(result, settings)
        assert r"\|" in md and r"\_" in md
        assert "Effect | size" not in md
        assert "an _emphasis_ marker" not in md

    def test_limited_text_never_renders(self, full_result, settings):
        limited = LimitedEvidence(notes=[LimitedNote(text="zzqq-sentinel-phrase", citation="Somebody 2001")])
        result = full_result.model_copy(update={"panel": [_story_finding(limited=limited, genotype="1/1", noteworthy_genotypes=["1/1"])]})
        for text in (render(result, settings), render_markdown(result, settings)):
            assert "zzqq-sentinel-phrase" not in text
        ctx = build_context(result, settings, limited=True)
        html = report_module.template_environment().get_template("report.html.j2").render(**ctx)
        md = report_module._environment(autoescape=False).get_template("report.md.j2").render(**ctx)
        assert "zzqq-sentinel-phrase" in html and "zzqq-sentinel-phrase" in md
        assert "Somebody 2001" in html and "Somebody 2001" in md
        assert 'class="snp-limited"' in html
        assert "grain of salt" in html and "grain of salt" in md

    def test_limited_block_only_appears_inside_the_card(self, full_result, settings):
        limited = LimitedEvidence(notes=[LimitedNote(text="card-only-sentinel", citation="Paper")])
        result = full_result.model_copy(update={"panel": [_story_finding(limited=limited, genotype="1/1", noteworthy_genotypes=["1/1"])]})
        context = build_context(result, settings, limited=True)
        html = report_module.template_environment().get_template("report.html.j2").render(**context)
        start = html.index('<details class="report-section" id="chapter-nutrition"')
        end = html.index("</details>", start)
        assert start < html.index("card-only-sentinel") < end
        assert "card-only-sentinel" not in html[:start]

    def test_limited_does_not_change_recommendations(self, full_result, settings):
        plain = build_context(full_result, settings)
        opted = build_context(full_result, settings, limited=True)
        for key in ("recommendations", "worth_acting_on", "quality_actions", "medication_actions", "other_actions"):
            assert plain[key] == opted[key]

    def test_limited_without_a_story_never_renders(self, full_result, settings):
        finding = _story_finding(function=None, story=None, headline=None, limited=LimitedEvidence(notes=[LimitedNote(text="hidden-sentinel", citation="Paper")]))
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings, limited=True)
        html = report_module.template_environment().get_template("report.html.j2").render(**context)
        assert "hidden-sentinel" not in html

    def test_markdown_limited_text_is_escaped(self, full_result, settings):
        finding = _story_finding(limited=LimitedEvidence(notes=[LimitedNote(text="limited | note _text_", citation="Paper")]), genotype="1/1", noteworthy_genotypes=["1/1"])
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings, limited=True)
        md = report_module._environment(autoescape=False).get_template("report.md.j2").render(**context)
        assert r"limited \| note \_text\_" in md
        assert "limited | note _text_" not in md

    def test_topic_packs_cover_the_allow_list(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(topics=["fitness"], genotype="1/1", noteworthy_genotypes=["1/1"])]})
        packs = build_context(result, settings)["topic_packs"]
        assert [p["key"] for p in packs] == list(TOPIC_LABELS)
        assert [p["label"] for p in packs] == list(TOPIC_LABELS.values())
        for pack in packs:
            if pack["key"] == "fitness":
                assert [c["finding"].id for c in pack["cards"]] == ["rs-story"]
            else:
                assert pack["cards"] == []

    def test_cards_are_noteworthy_first(self, full_result, settings):
        result = full_result.model_copy(update={"panel": [_story_finding(id="ordinary", genotype="0/1"), _story_finding(id="notable", genotype="1/1", noteworthy_genotypes=["1/1"])]})
        ctx = build_context(result, settings)
        cards = ctx["genotype_cards"]
        assert [c["finding"].id for c in cards] == ["notable"]
        assert cards[0]["noteworthy"]
        section = next(s for s in ctx["categories"] if s["category"] is Category.NUTRITION)
        assert [f.id for f in section["also_checked"]] == ["ordinary"]

    def test_real_pilot_entry_renders_as_card(self, full_result, settings):
        entry = next(e for e in validate_catalogue() if e.id == "rs1815739")
        finding = PanelFinding(
            id=entry.id, name=entry.name, gene=entry.gene, category=entry.category,
            tier=entry.tier, genotype="1/1", interpretation=entry.genotypes["1/1"],
            status=PanelStatus.MEASURED, citation=entry.citation, function=entry.function,
            headline=entry.headline, story=entry.story, topics=entry.topics,
            noteworthy_genotypes=entry.noteworthy_genotypes,
        )
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings)
        assert context["genotype_cards"][0]["finding"].id == "rs1815739"
        assert not context["genotype_rows"]
        assert entry.story in render(result, settings)
        assert entry.story in render_markdown(result, settings)

    def test_mthfr_compound_common_call_is_not_headlined(self):
        entry = next(e for e in validate_catalogue() if e.id == "mthfr_compound")
        finding = PanelFinding(
            id=entry.id, name=entry.name, gene=entry.gene, category=entry.category,
            tier=entry.tier, genotype="AG+GT", interpretation=entry.genotypes["AG+GT"],
            status=PanelStatus.MEASURED, citation=entry.citation,
            function=entry.function, headline=entry.headline, story=entry.story,
            topics=entry.topics, noteworthy_genotypes=entry.noteworthy_genotypes,
        )
        from gene_analyser.report import is_noteworthy_catalogue
        assert not is_noteworthy_catalogue(finding)

    def test_real_pilot_topic_packs_and_empty_taste(self, full_result, settings):
        pilot = [e for e in validate_catalogue() if e.story and e.noteworthy_genotypes]
        findings = [PanelFinding(
            id=e.id, name=e.name, gene=e.gene, category=e.category, tier=e.tier,
            genotype=e.noteworthy_genotypes[0], interpretation=e.genotypes[e.noteworthy_genotypes[0]],
            status=PanelStatus.MEASURED, citation=e.citation, function=e.function,
            headline=e.headline, story=e.story, topics=e.topics,
            noteworthy_genotypes=e.noteworthy_genotypes,
        ) for e in pilot]
        context = build_context(full_result.model_copy(update={"panel": findings}), settings)
        packs = {p["key"]: p for p in context["topic_packs"]}
        for key in ("apoe", "vitamin_d_iron", "caffeine_alcohol", "fitness", "weight_blood_sugar"):
            assert packs[key]["cards"]
        assert not packs["taste"]["cards"]

    def test_explicit_noteworthy_list_beats_the_text_rule(self):
        """The explicit noteworthy genotype list wins in both directions (#147)."""
        from gene_analyser.report import is_noteworthy_catalogue
        assert not is_noteworthy_catalogue(_story_finding(genotype="0/1", noteworthy_genotypes=["1/1"], interpretation="small effect"))
        assert is_noteworthy_catalogue(_story_finding(genotype="0/1", noteworthy_genotypes=["0/1"], interpretation="small effect"))

    def test_produces_standalone_html(self, full_result, settings):
        html = render(full_result, settings)
        assert html.startswith("<!doctype html>")
        assert "</html>" in html

    def test_makes_no_external_requests(self, full_result, settings):
        """Genomic data is sensitive; the report must not phone home."""
        html = render(full_result, settings)
        _assert_no_external_requests(html)

    def test_inline_script_without_urls_is_allowed(self):
        _assert_no_external_requests("<script>var q = 1;</script>")

    def test_inline_script_with_https_is_rejected(self):
        with pytest.raises(AssertionError):
            _assert_no_external_requests('<script>fetch("https://example.com")</script>')

    def test_script_with_src_is_rejected(self):
        with pytest.raises(AssertionError):
            _assert_no_external_requests('<script src="app.js"></script>')

    def test_includes_sample_and_source(self, full_result, settings):
        html = render(full_result, settings)
        assert "testsample" in html
        assert "23andMe" in html

    def test_hemizygous_call_renders_as_hemizygous_not_homozygous(
        self, full_result, settings
    ):
        """Issue #58: the old two-way Heterozygous/Homozygous template choice
        would print the wrong word for a single-copy call."""
        full_result.clinical.append(
            ClinicalFinding(
                chrom="X",
                pos=9000,
                ref="A",
                alt="G",
                rsid="rs1234567",
                genotype="1",
                zygosity="hemizygous",
                gene="XGENE",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                origin=GenotypeOrigin.MEASURED,
            )
        )
        html = render(full_result, settings)
        assert "Hemizygous" in html
        row = html.split("rs1234567", 1)[1].split("</tr>", 1)[0]
        assert "Homozygous" not in row


class TestDisclaimer:
    def test_states_it_is_not_a_medical_test(self, full_result, settings):
        html = render(full_result, settings)
        assert "not a medical test" in html.lower()

    def test_disclaimer_present_even_with_no_findings(self, provenance, settings):
        """An empty report must not read as reassurance."""
        html = render(AnalysisResult(provenance=provenance), settings)
        assert "not a medical test" in html.lower()
        assert "not a clean bill of health" in html.lower()


class TestSyntheticBanner:
    """The banner that says a report was built from the fake demo export.

    It has two jobs. On the page it stops anyone who opens a committed demo
    artifact from reading it as somebody's results. In the repository it is
    what `scripts/hooks/pre-commit` keys the docs/demo/ exemption on, so a
    silently missing banner would make the committed artifacts uncommittable.
    """

    def test_absent_by_default(self, full_result, settings):
        """The flag is off for a real export, and nothing should hint otherwise."""
        assert full_result.provenance.synthetic is False
        for text in (
            render(full_result, settings),
            render_markdown(full_result, settings),
            render_card(full_result, settings),
            render_gp_card(full_result, settings),
        ):
            assert SYNTHETIC_BANNER not in text

    @pytest.mark.parametrize(
        "renderer", [render, render_markdown, render_card, render_gp_card], ids=["html", "md", "card", "gp_card"]
    )
    def test_present_in_every_output_when_synthetic(
        self, full_result, settings, renderer
    ):
        """All three committed artifacts carry it, not just the HTML report.

        The card is the one that matters most: it is designed to be printed and
        handed to a prescriber, so it is the artifact most likely to be read
        away from any context explaining what it is.
        """
        full_result.provenance.synthetic = True
        assert SYNTHETIC_BANNER in renderer(full_result, settings)

    def test_banner_survives_an_otherwise_empty_report(self, provenance, settings):
        """A demo whose sections are all empty is still a demo."""
        provenance.synthetic = True
        empty = AnalysisResult(provenance=provenance)
        assert SYNTHETIC_BANNER in render(empty, settings)
        assert SYNTHETIC_BANNER in render_markdown(empty, settings)

    def test_markdown_banner_is_its_own_blockquote(self, full_result, settings):
        """`trim_blocks` eats the newline after every {% raw %}{% if %}{% endraw %} tag, so the
        blank lines around this block have to be written explicitly. Without
        them the banner and the medical disclaimer render as one merged
        blockquote, which reads as a single run-on warning.
        """
        full_result.provenance.synthetic = True
        md = render_markdown(full_result, settings)
        assert "real genome.\n\n> **This is not a medical test." in md

    def test_markdown_heading_keeps_its_blank_line_without_the_banner(
        self, full_result, settings
    ):
        """The non-synthetic path must be byte-identical to what it was."""
        md = render_markdown(full_result, settings)
        assert md.startswith("# Genetic analysis — testsample\n\n> **This is not")

    def test_banner_precedes_the_heading_in_html(self, full_result, settings):
        """Placement is the point: someone who reads one thing reads this one."""
        full_result.provenance.synthetic = True
        html = render(full_result, settings)
        assert html.index(SYNTHETIC_BANNER) < html.index("<h1>Genetic analysis</h1>")

    def test_gp_banner_precedes_the_heading_in_html(self, full_result, settings):
        """Placement is the point: someone who reads one thing reads this one."""
        full_result.provenance.synthetic = True
        html = render_gp_card(full_result, settings)
        assert html.index(SYNTHETIC_BANNER) < html.index("<h1>Carrier and confirmatory findings</h1>")

    def test_hook_greps_the_same_sentence(self):
        """The hook cannot import Python, so it carries a copy of the string.

        If this fails, the committed demo artifacts under docs/demo/ can no
        longer be committed -- the exemption is looking for wording no template
        produces any more.
        """
        hook = (
            Path(__file__).parent.parent / "scripts" / "hooks" / "pre-commit"
        )
        if not hook.exists():
            pytest.skip("scripts/ not present in this mount")
        assert SYNTHETIC_BANNER in hook.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "renderer", [render, render_markdown, render_card, render_gp_card], ids=["html", "md", "card", "gp_card"]
    )
    def test_synthetic_names_source_files_not_hardcoded_path(
        self, full_result, settings, renderer
    ):
        """Synthetic banner interpolates provenance.source_files."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = ["genome.txt"]
        text = renderer(full_result, settings)
        assert "genome.txt" in text
        assert "examples/demo-sample.txt" not in text
        assert "demo-sample.txt" not in text

    @pytest.mark.parametrize(
        "renderer", [render, render_markdown, render_card, render_gp_card], ids=["html", "md", "card", "gp_card"]
    )
    def test_synthetic_constructed_preview_label(
        self, full_result, settings, renderer
    ):
        """Constructed preview uses its descriptive label and not demo-sample.txt."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = ["constructed preview (not a pipeline run)"]
        text = renderer(full_result, settings)
        assert "constructed preview (not a pipeline run)" in text
        assert "examples/demo-sample.txt" not in text
        assert "demo-sample.txt" not in text

    @pytest.mark.parametrize(
        "renderer", [render, render_markdown, render_card, render_gp_card], ids=["html", "md", "card", "gp_card"]
    )
    def test_synthetic_empty_source_files(
        self, full_result, settings, renderer
    ):
        """Empty source_files renders generic synthetic text without naming a file."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = []
        text = renderer(full_result, settings)
        assert SYNTHETIC_BANNER in text
        assert "This is synthetic demo data." in text
        assert "demo-sample.txt" not in text
        assert "examples/demo-sample.txt" not in text

    def test_readme_demo_table_contains_no_cyp2c19_poor_metaboliser(self):
        """The demo table must not contradict the pipeline demo PGx artifacts."""
        readme = Path(__file__).parent.parent / "README.md"
        if not readme.exists():
            pytest.skip("README.md not present in this mount")
        content = readme.read_text(encoding="utf-8")
        assert "poor-metaboliser" not in content.lower()
        assert "poor-metabolizer" not in content.lower()


class TestPRSGating:
    def test_well_covered_score_is_shown(self, full_result, settings):
        assert "Breast cancer" in render(full_result, settings)

    def test_low_coverage_score_is_withheld(self, full_result, settings):
        """A percentile from 30% of a score's weight is not a percentile.

        The score is still named -- once, in the withheld table (issue #70
        item 4) -- but never as a scored row, so its percentile (55.0) does
        not appear.
        """
        html = render(full_result, settings)
        assert html.count("Poorly covered trait") == 1

    def test_withheld_scores_are_named_with_a_reason(self, full_result, settings):
        """A refusal is shown like a finding: name and the floor it failed,
        not a count in a footnote (issue #70 item 4)."""
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text in (html, markdown):
            assert "Scores withheld" in text
            withheld = text[text.index("Scores withheld") :]
            assert "PGS000765" in withheld
            assert "only 30% of the score" in withheld

    def test_withheld_reason_names_the_first_failed_floor(self, full_result, settings):
        from gene_analyser.report import withheld_reason

        low_weight, = [p for p in full_result.prs if p.pgs_id == "PGS000765"]
        assert "effect-weight" in withheld_reason(low_weight, settings)
        filled = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=90.0,
            weight_mass_coverage=1.0,
            variants_total=100,
            variants_matched=100,
            variants_maf_filled=80,
        )
        assert "population averages" in withheld_reason(filled, settings)
        ungradeable = PRSFinding(pgs_id="PGS000002", score=1.0, percentile=90.0)
        assert "cannot be graded" in withheld_reason(ungradeable, settings)

    def test_withheld_reason_names_assumed_homref_when_that_dominates(self, settings):
        from gene_analyser.report import withheld_reason

        assumed = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=90.0,
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=100,
            variants_assumed_hom_ref=60,
            variants_maf_filled=0,
        )
        reason = withheld_reason(assumed, settings)
        assert "two reference copies" in reason
        assert "cannot confirm" in reason
        assert "population averages" not in reason

        filled = PRSFinding(
            pgs_id="PGS000001",
            score=1.0,
            percentile=90.0,
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=100,
            variants_assumed_hom_ref=10,
            variants_maf_filled=50,
        )
        fill_reason = withheld_reason(filled, settings)
        assert "population averages" in fill_reason
        assert "two reference copies" not in fill_reason

    def test_ungradeable_score_is_withheld_and_counted(self, full_result, settings):
        """A score with no coverage figures is not rendered as a finding, and
        the withheld list names it (issue #57, #70)."""
        from gene_analyser.report import build_context

        before = build_context(full_result, settings)["suppressed_prs"]
        full_result.prs.append(
            PRSFinding(
                pgs_id="PGS999999",
                trait="Ungradeable trait",
                score=2.0,
                percentile=99.0,
                variants_total=100,
                variants_matched=95,
                match_rate=0.95,
                effective_coverage=0.95,
            )
        )
        html = render(full_result, settings)
        withheld = html[html.index("Scores withheld") :]
        assert html.count("Ungradeable trait") == 1
        assert "PGS999999" in withheld
        assert "cannot be graded" in withheld
        assert build_context(full_result, settings)["suppressed_prs"] == before + 1

    def test_percentile_records_reference_population(self, full_result, settings):
        full_result.prs[0].ancestry_used = "EUR"
        assert "vs EUR" in render(full_result, settings)


class TestPRSSexApplicability:
    """Sex-specific traits are not ranked for the wrong sex, and every
    computed score is accounted for as shown or withheld (issue #231)."""

    @staticmethod
    def _covered_score(pgs_id: str, trait: str, percentile: float) -> PRSFinding:
        """A fully covered, ancestry-matched score above both floors."""
        return PRSFinding(
            pgs_id=pgs_id,
            trait=trait,
            score=1.23,
            percentile=percentile,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=313,
            variants_matched=300,
            match_rate=0.96,
            variants_maf_filled=0,
            variants_assumed_hom_ref=0,
            coverage_tier="reliable",
            ancestry_used="EUR",
        )

    @staticmethod
    def _sex_result(inferred_sex, profile=None, extra_prs=()):
        provenance = Provenance(
            sample_id="testsample",
            source="23andMe",
            source_files=["genome.txt"],
            build_original=37,
            build_detected=True,
            snp_count=638_000,
            inferred_sex=inferred_sex,
        )
        prs = [
            TestPRSSexApplicability._covered_score("PGS000101", "Ovarian cancer", 92.0),
            TestPRSSexApplicability._covered_score(
                "PGS000102", "Type 2 diabetes", 15.0
            ),
            *extra_prs,
        ]
        return AnalysisResult(provenance=provenance, profile=profile, prs=prs)

    def test_male_sample_withholds_ovarian_shows_t2d(self, settings):
        result = self._sex_result(inferred_sex="Male")
        ctx = build_context(result, settings)
        shown_ids = {p.pgs_id for p in ctx["prs"]}
        assert shown_ids == {"PGS000102"}
        withheld = {p.pgs_id: reason for p, reason in ctx["withheld_prs"]}
        assert withheld["PGS000101"] == (
            "not applicable to the sample's sex (trait: female-only)"
        )
        assert len(ctx["prs"]) + len(ctx["withheld_prs"]) == len(result.prs)
        assert ctx["suppressed_prs"] == len(ctx["withheld_prs"])

    def test_male_sample_withholds_ovarian_recommendation(self, settings):
        """`reportable_prs` feeds `recommend.from_prs`, so the wrong-sex score
        must not resurface as a polygenic recommendation."""
        result = self._sex_result(inferred_sex="Male")
        titles = [r.title for r in recommend.build(result, settings)]
        assert not any("ovarian" in title.casefold() for title in titles)

    def test_unknown_sex_shows_both(self, settings):
        """Unknown sex withholds nothing: filtering on a guess is worse than
        showing a score that may not apply."""
        result = self._sex_result(inferred_sex=None)
        ctx = build_context(result, settings)
        assert {p.pgs_id for p in ctx["prs"]} == {"PGS000101", "PGS000102"}
        assert ctx["withheld_prs"] == []

    def test_profile_sex_overrides_inferred_sex(self, settings):
        """The profile's explicit answer wins over the chip inference."""
        result = self._sex_result(
            inferred_sex="Male", profile=Profile(sex_at_birth=SexAtBirth.FEMALE)
        )
        ctx = build_context(result, settings)
        assert {p.pgs_id for p in ctx["prs"]} == {"PGS000101", "PGS000102"}
        assert ctx["withheld_prs"] == []

    def test_profile_intersex_does_not_fall_through_to_inference(self, settings):
        """An explicit non-binary profile answer resolves to unknown and must
        not be overridden by the chip inference (see sex_applicability)."""
        result = self._sex_result(
            inferred_sex="Male", profile=Profile(sex_at_birth=SexAtBirth.UNDISCLOSED)
        )
        ctx = build_context(result, settings)
        assert {p.pgs_id for p in ctx["prs"]} == {"PGS000101", "PGS000102"}

    def test_female_sample_withholds_prostate(self, settings):
        result = self._sex_result(
            inferred_sex="Female",
            extra_prs=(self._covered_score("PGS000103", "Prostate cancer", 97.0),),
        )
        ctx = build_context(result, settings)
        withheld = {p.pgs_id: reason for p, reason in ctx["withheld_prs"]}
        assert withheld["PGS000103"] == (
            "not applicable to the sample's sex (trait: male-only)"
        )

    def test_unlabelled_breast_cancer_stays_shown_for_male(self, settings):
        """Only the keyword table decides, and plain "Breast cancer" is not
        sex-labelled -- it must remain shown for both sexes."""
        result = self._sex_result(
            inferred_sex="Male",
            extra_prs=(self._covered_score("PGS000104", "Breast cancer", 88.0),),
        )
        ctx = build_context(result, settings)
        assert {p.pgs_id for p in ctx["prs"]} == {"PGS000102", "PGS000104"}

    def test_female_labelled_breast_cancer_is_restricted(self, settings):
        result = self._sex_result(
            inferred_sex="Male",
            extra_prs=(
                self._covered_score("PGS000105", "Breast cancer (female)", 88.0),
            ),
        )
        ctx = build_context(result, settings)
        withheld = {p.pgs_id for p, _ in ctx["withheld_prs"]}
        assert "PGS000105" in withheld

    @pytest.mark.parametrize(
        ("trait", "expected"),
        [
            ("Ovarian cancer", "female"),
            ("ENDOMETRIAL cancer", "female"),
            ("Uterine fibroids", "female"),
            ("Cervical cancer", "female"),
            ("Gestational diabetes", "female"),
            ("Pregnancy complications", "female"),
            ("Age at menopause", "female"),
            ("PCOS", "female"),
            ("Polycystic ovary syndrome", "female"),
            ("Breast cancer (female)", "female"),
            ("Female breast cancer", "female"),
            ("Prostate cancer", "male"),
            ("Testicular cancer", "male"),
            ("Male-pattern baldness", "male"),
            ("Male pattern baldness", "male"),
            ("Breast cancer", None),
            ("Type 2 diabetes", None),
            ("Colorectal cancer", None),
            (None, None),
            ("", None),
        ],
    )
    def test_trait_required_sex_keyword_table(self, trait, expected):
        from gene_analyser.sex_applicability import trait_required_sex

        assert trait_required_sex(trait) == expected


class TestPRSWithheldAccounting:
    """Every computed score is either shown or withheld, with a reason."""

    def test_no_percentile_score_is_withheld_with_reason(self, full_result, settings):
        """A score above both coverage floors but with no percentile (no
        reference distribution for the inferred ancestry) must appear in the
        withheld table, not vanish between shown and withheld (issue #231)."""
        full_result.prs.append(
            PRSFinding(
                pgs_id="PGS000778",
                trait="Poorly matched ancestry trait",
                score=1.1,
                percentile=None,
                weight_mass_coverage=0.95,
                effective_coverage=0.95,
                variants_total=313,
                variants_matched=300,
                match_rate=0.96,
                coverage_tier="reliable",
            )
        )
        ctx = build_context(full_result, settings)
        assert all(p.pgs_id != "PGS000778" for p in ctx["prs"])
        withheld = {p.pgs_id: reason for p, reason in ctx["withheld_prs"]}
        assert withheld["PGS000778"] == (
            "no reference distribution for the inferred ancestry, "
            "so no percentile can be given"
        )
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text in (html, markdown):
            withheld_text = text[text.index("Scores withheld") :]
            assert "PGS000778" in withheld_text
            assert "no reference distribution" in withheld_text

    def test_shown_plus_withheld_equals_every_score(self, full_result, settings):
        """The partition invariant: shown + withheld == len(result.prs), always."""
        full_result.prs.extend(
            [
                PRSFinding(
                    pgs_id="PGS000779",
                    trait="Ovarian cancer",
                    score=1.0,
                    percentile=91.0,
                    weight_mass_coverage=0.95,
                    variants_total=313,
                    variants_matched=300,
                ),
                PRSFinding(
                    pgs_id="PGS000780",
                    trait="No percentile trait",
                    score=1.0,
                    percentile=None,
                    weight_mass_coverage=0.95,
                    variants_total=313,
                    variants_matched=300,
                ),
                PRSFinding(pgs_id="PGS000781", score=1.0, percentile=50.0),
            ]
        )
        ctx = build_context(full_result, settings)
        shown_ids = {p.pgs_id for p in ctx["prs"]}
        withheld_ids = {p.pgs_id for p, _ in ctx["withheld_prs"]}
        assert not shown_ids & withheld_ids
        assert shown_ids | withheld_ids == {p.pgs_id for p in full_result.prs}
        assert len(ctx["prs"]) + len(ctx["withheld_prs"]) == len(full_result.prs)
        assert ctx["suppressed_prs"] == len(ctx["withheld_prs"])


class TestUnmatchedPercentiles:
    """A percentile with no reference population behind it must say so.

    On the array path without a prior `ingest`, just-prs returns a percentile
    computed by `percentile_method="theoretical"` and leaves `ancestry` unset.
    Rendered like a matched percentile, "3rd percentile" reads as a fact about
    the reader; the same score sits at a very different percentile in a
    different population.
    """

    def test_unmatched_percentile_is_labelled(self, full_result, settings):
        full_result.prs[0].ancestry_used = None
        full_result.prs[0].percentile = 3.1
        html = render(full_result, settings)
        assert "unmatched" in html.lower()

    def test_matched_percentile_is_not_labelled(self, full_result, settings):
        full_result.prs[0].ancestry_used = "EUR"
        full_result.prs[0].percentile = 3.1
        html = render(full_result, settings)
        assert "theoretical distribution" not in html.lower()
        assert 'class="bar unmatched"' not in html

    def test_unmatched_bar_is_visually_distinct(self, full_result, settings):
        """The bar carries the meaning at a glance, so the marker cannot be text only."""
        full_result.prs[0].ancestry_used = None
        full_result.prs[0].percentile = 3.1
        assert 'class="bar unmatched"' in render(full_result, settings)

    def test_explanation_appears_only_when_relevant(self, full_result, settings):
        for finding in full_result.prs:
            finding.ancestry_used = "EUR"
        assert "theoretical distribution" not in render(full_result, settings).lower()

    def test_absent_percentile_does_not_trigger_the_warning(self, full_result, settings):
        """No percentile at all is already honest; it needs no caveat."""
        for finding in full_result.prs:
            finding.ancestry_used = None
            finding.percentile = None
        assert "theoretical distribution" not in render(full_result, settings).lower()


class TestAbsoluteRiskIsShownOnlyWhenSupplied:
    """Issue #45. A percentile is a rank, not a risk.

    The PGS Catalog supplies no absolute-risk figure, so `absolute_risk_pct` is
    empty on every real score today -- these tests exercise the rendering path
    with a synthetic figure rather than proving one exists.
    """

    def test_figure_and_label_render_when_present(self, full_result, settings):
        full_result.prs[0].absolute_risk_pct = 12.0
        html = render(full_result, settings)
        assert "12%" in html
        assert "absolute risk" in html

    def test_nothing_renders_when_absent(self, full_result, settings):
        for finding in full_result.prs:
            finding.absolute_risk_pct = None
        html = render(full_result, settings)
        assert "absolute risk" not in html

    def test_small_risk_keeps_its_decimal(self, full_result, settings):
        """`%.0f%%` would round 0.4% to 0% -- the #94 mistake replayed on output."""
        full_result.prs[0].absolute_risk_pct = 0.4
        html = render(full_result, settings)
        assert "0.4%" in html

    def test_coexists_with_the_unmatched_badge(self, full_result, settings):
        full_result.prs[0].ancestry_used = None
        full_result.prs[0].percentile = 3.1
        full_result.prs[0].absolute_risk_pct = 12.0
        html = render(full_result, settings)
        assert "unmatched" in html.lower()
        assert "12%" in html
        assert "absolute risk" in html

    def test_withheld_score_shows_no_risk_figure(self, full_result, settings):
        """The coverage gate wins: a withheld score's risk figure must not leak.

        `PGS000765` is below the weight-mass floor and withheld; it is the
        *only* finding here carrying a risk figure, so this also proves the
        explanatory note is driven by the reportable set, not the raw list --
        a note built from `result.prs` would fire here with nothing to show.
        """
        full_result.prs[1].absolute_risk_pct = 42.0  # PGS000765, below the floor
        html = render(full_result, settings)
        assert "42%" not in html
        assert "absolute risk" not in html.lower()

    def test_gates_are_unchanged_by_the_new_field(self, full_result, settings):
        before = len(
            full_result.reportable_prs(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            )
        )
        for finding in full_result.prs:
            finding.absolute_risk_pct = 12.0
        after = len(
            full_result.reportable_prs(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            )
        )
        assert before == after


class TestMafFilledVariants:
    def test_maf_filled_count_is_surfaced(self, full_result, settings):
        """Population averages substituted for unassayed variants count toward
        coverage while carrying none of this person's data."""
        full_result.prs[0].variants_maf_filled = 8
        html = render(full_result, settings)
        assert "8 filled from population frequency" in html

    def test_nothing_shown_when_none_were_filled(self, full_result, settings):
        for finding in full_result.prs:
            finding.variants_maf_filled = 0
        assert "filled from population frequency" not in render(full_result, settings)


class TestPolygenicPresentationReport:
    """Issue #235: polygenic presentation grouped by trait with single outer-tenth table."""

    def test_polygenic_presentation_one_row_per_trait(self, provenance, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.23,
            percentile=40.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.23,
            percentile=55.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        c = PRSFinding(
            pgs_id="PGS_C",
            trait="Type 2 diabetes",
            score=1.23,
            percentile=65.0,
            ancestry_used="EAS",
            ancestry_match="mismatched",
            dev_ancestry="European",
            weight_mass_coverage=0.99,
            variants_total=100,
            variants_matched=99,
        )
        cad = PRSFinding(
            pgs_id="PGS_CAD",
            trait="Coronary artery disease",
            score=1.23,
            percentile=95.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        glaucoma = PRSFinding(
            pgs_id="PGS_GLC",
            trait="Glaucoma",
            score=1.23,
            percentile=92.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        res = AnalysisResult(
            provenance=provenance,
            prs=[a, b, c, cad, glaucoma],
            ancestry=AncestryResult(
                panel="1000g",
                superpopulation="EAS",
                confidence=0.99,
                probabilities=dict(EAS=0.99),
                coverage=0.95,
                n_variants_used=1000,
            ),
        )
        html = render(res, settings)

        # Chapter polygenic tables have no raw Score column header
        assert "<tr><th>Trait</th><th>Rank</th><th>Models</th><th>Coverage</th><th>Coverage confidence</th></tr>" in html
        assert "<th>Trait</th><th>Score</th>" not in html
        assert "<td>1.230</td>" not in html

        # Disagreement note appears once
        assert html.count("25 percentile points") == 1
        assert html.count("Model choice, not your DNA") == 1

        # Metabolism chapter has exactly one data row for Type 2 diabetes
        assert "<h2>Metabolism</h2>" in html
        metabolism_html = html.split("<h2>Metabolism</h2>")[1].split("<h2>")[0]
        assert "<th>Score</th>" not in metabolism_html
        metabolism_data_rows = [
            tr for tr in re.findall(r"<tr>[\s\S]*?</tr>", metabolism_html)
            if 'class="score-meaning-row"' not in tr and "<th>" not in tr
        ]
        assert len(metabolism_data_rows) == 1
        assert "Type 2 diabetes" in metabolism_data_rows[0]
        assert "PGS_A" in metabolism_data_rows[0]
        assert "PGS_B" not in metabolism_data_rows[0]
        assert "PGS_C" not in metabolism_data_rows[0]
        assert "3, range 40th to 65th" in metabolism_html

        # Outer-tenth table under Polygenic risk
        assert "<h4>Polygenic risk</h4>" in html
        poly_block = html.split("<h4>Polygenic risk</h4>")[1].split("<h3>")[0]
        assert html.count("This is a genetic rank, not a test for a disease.") == 1
        assert html.count("Mention it at a GP visit only if you already talk about this condition.") == 1
        assert "<tr><th>Trait</th><th>Rank</th><th>Models</th><th>Chapter</th></tr>" in poly_block
        poly_tbody = poly_block.split("<tbody>")[1].split("</tbody>")[0]
        poly_rows = re.findall(r"<tr>[\s\S]*?</tr>", poly_tbody)
        assert len(poly_rows) == 2
        assert "Coronary artery disease" in poly_tbody
        assert "Heart, blood and circulation" in poly_tbody
        assert "Glaucoma" in poly_tbody
        assert "Eyes and senses" in poly_tbody
        # T2D is at 40th percentile (not outer tenth), so it should not be in outer-tenth table
        assert "Type 2 diabetes" not in poly_tbody
        # No rec_card classes in polygenic block
        assert 'class="rec ' not in poly_block


class TestEvidenceSeparation:
    def test_measured_and_imputed_clinical_are_separated(self, full_result, settings):
        html = render(full_result, settings)
        assert "Directly genotyped" in html
        assert "Imputed" in html

    def test_imputed_section_carries_its_caveat(self, full_result, settings):
        html = render(full_result, settings)
        assert "not measured directly" in html

    def test_measured_finding_appears_before_imputed(self, full_result, settings):
        """Ordering is the message: strongest evidence leads."""
        html = render(full_result, settings)
        assert html.index("Directly genotyped") < html.index("Imputed — lower confidence")

    def test_confirmation_requirement_is_stated(self, full_result, settings):
        assert "requires confirmation" in render(full_result, settings).lower()

    def test_no_confirmation_sentence_when_only_imputed_clinical_findings(
        self, full_result, settings
    ):
        full_result.clinical = [
            c for c in full_result.clinical if c.origin is GenotypeOrigin.IMPUTED
        ]
        html = render(full_result, settings)
        assert "Every finding here requires confirmation" not in html
        assert "not a reason to book a genetics test" in html

    def test_confirmation_sentence_present_when_measured_clinical_findings_exist(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        assert "Every finding here requires confirmation" in html
        assert "not a reason to book a genetics test" in html

    def test_imputed_clinical_row_still_renders(self, full_result, settings):
        """#30 C keeps the imputed P/LP row; only the confirmatory rec goes."""
        html = render(full_result, settings)
        assert "rs999999" in html
        assert "MYGENE" in html


class TestImputationStatusBanner:
    def test_skipped_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "skipped"
        html = render(full_result, settings)
        assert "Only the variants the chip measured were used" in html

    def test_stale_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "stale"
        html = render(full_result, settings)
        assert "Older filled-in DNA did not match this file" in html

    def test_reused_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "reused"
        html = render(full_result, settings)
        assert "Filled-in DNA was reused from an earlier run" in html

    def test_none_status_renders_no_banner(self, full_result, settings):
        full_result.imputation_status = None
        html = render(full_result, settings)
        assert "Only the variants the chip measured were used" not in html
        assert "does not correspond" not in html
        assert "carried over from an earlier run" not in html


class TestPharmacogenomics:
    def test_callable_gene_is_reported(self, full_result, settings):
        html = render(full_result, settings)
        assert "CYP2C19" in html
        assert "*1/*2" in html

    def test_uncallable_gene_shows_reason_not_a_diplotype(self, full_result, settings):
        html = render(full_result, settings)
        assert "Untested genes" in html
        assert "CYP2D6" in html
        assert "<details>" in html

    def test_warns_against_changing_medication(self, full_result, settings):
        html = render(full_result, settings)
        assert "never start, stop or change a dose" in html.lower()

    def test_tagged_calls_render_and_remaining_hla_stays_refused(
        self, full_result, settings
    ):
        full_result.pgx.extend(
            [
                PgxFinding(
                    gene="MT-RNR1",
                    diplotype="m.1555A (tagged)",
                    phenotype="this SNP not detected; other variants not tested",
                    drugs=["gentamicin"],
                    tagged=True,
                ),
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="rs2395029 T (tagged)",
                    phenotype=(
                        "this tag SNP not detected; not HLA-B clear. "
                        "European *57:01 tag accuracy ~99%; "
                        "HLA-B*58:01 and *15:02 remain untyped."
                    ),
                    drugs=["abacavir"],
                    tagged=True,
                ),
                PgxFinding(
                    gene="HLA-B",
                    uncallable_reason=(
                        "HLA-B*58:01 (allopurinol) and HLA-B*15:02 "
                        "(carbamazepine) remain untyped. A negative "
                        "HLA-B*57:01 tag is not HLA-B clear."
                    ),
                    drugs=["allopurinol", "carbamazepine"],
                ),
                PgxFinding(
                    gene="HLA-A",
                    uncallable_reason="HLA typing requires allele-level resolution.",
                ),
            ]
        )
        html = render(full_result, settings)
        card = render_card(full_result, settings)
        for text in (html, card):
            assert "this SNP not detected; other variants not tested" in text
            assert "not HLA-B clear" in text
            assert "European" in text
            assert "99%" in text
            assert "HLA-B*57:01" in text
            assert "HLA-A" in text
            assert "not at risk" not in text.lower()
        assert "HLA-B*58:01" in html or "remain untyped" in html

    def test_coverage_refused_gene_lands_in_not_callable_section(
        self, full_result, settings
    ):
        """Issue #40: a coverage-refused gene must render alongside structural
        refusals, not as if it had a diplotype."""
        reason = (
            "1 of the 2 positions that define SLCO1B1's star alleles were not "
            "observed in this input (rs4149056). This is an absence of "
            "evidence, not evidence of a normal result."
        )
        full_result.pgx.append(
            PgxFinding(
                gene="SLCO1B1",
                uncallable_reason=reason,
                drugs=["simvastatin"],
                defining_positions_total=2,
                defining_positions_missing=1,
            )
        )
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "SLCO1B1" in html
        assert "were not observed in this input" in html
        assert "rs4149056" in html
        assert "SLCO1B1" in md
        assert "Not enough of this gene was on the chip" in md
        assert "were not observed in this input" in md

    def test_html_uncallable_table_has_drugs_and_currently_taking_columns(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        assert "<th>Gene</th>" in html
        assert "<th>Why</th>" in html
        assert "<th>Positions on chip</th>" in html
        assert "<th>Drugs</th>" in html
        assert "codeine" in html

    def test_markdown_uncallable_table_does_not_truncate_drug_list(
        self, full_result, settings
    ):
        drugs = [f"drug{i}" for i in range(12)]
        full_result.pgx = [
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="copy number invisible",
                drugs=drugs,
            )
        ]
        md = render_markdown(full_result, settings)
        meds_section = md.split("\n## Medicines", 1)[1].split("\n## ", 1)[0]
        for d in drugs[:6]:
            assert d in meds_section
        assert "and 6 more" in meds_section
        for d in drugs[6:]:
            assert d not in meds_section

    def test_only_tagged_pgx_does_not_render_no_pgx_produced(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="MT-RNR1",
                diplotype="m.1555A (tagged)",
                phenotype=pgx.MT_RNR1_NEGATIVE_PHENOTYPE,
                drugs=["gentamicin"],
                tagged=True,
                tag_negative=True,
            )
        ]
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "No pharmacogenomic results were produced" not in html
        assert "The pharmacogenomics stage did not run" not in md

    def test_empty_pgx_copy_matches_in_both_formats(
        self, full_result, settings
    ):
        full_result.pgx = []
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "The pharmacogenomics stage did not run." in html
        assert "The pharmacogenomics stage did not run." in md
        assert "No pharmacogenomic results were produced" not in html

        html_meds = html.split("<h2>Medicines</h2>", 1)[1].split("<h2>", 1)[0]
        assert "The pharmacogenomics stage did not run." in html_meds
        assert "Nothing testable in this category from this chip." not in html_meds

        md_meds = md.split("## Medicines", 1)[1].split("## ", 1)[0]
        assert "The pharmacogenomics stage did not run." in md_meds
        assert "Nothing testable in this category from this chip." not in md_meds


class TestQualitySurfacing:
    def test_imputation_qc_table_rendered(self, full_result, settings):
        html = render(full_result, settings)
        assert "Mean DR2" in html
        assert "0.940" in html

    def test_contamination_signal_is_surfaced(self, full_result, settings):
        """Heterozygous MT calls are impossible and signal data quality problems."""
        full_result.provenance.heterozygous_mt_count = 12
        html = render(full_result, settings)
        assert "heterozygous mitochondrial" in html.lower()

    def test_low_confidence_ancestry_is_flagged(self, full_result, settings):
        full_result.ancestry.coverage = 0.5
        full_result.ancestry.confidence = 1.0
        html = render(full_result, settings)
        assert "low model coverage" in html.lower()

    def test_fine_population_does_not_reach_user_facing_reports(self, full_result, settings):
        """Fine population is stored in ancestry.json but excluded from user-facing reports."""
        full_result.ancestry.fine_population = "GBR"
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "(GBR)" not in html
        assert "(GBR)" not in md

    def test_mixture_table_does_not_reach_user_facing_reports(self, full_result, settings):
        """Ancestry mixture table is removed from user-facing reports."""
        full_result.ancestry.mixture = {"EUR": 0.95, "SAS": 0.05}
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "<th>Population</th>" not in html
        assert "<th>Fraction</th>" not in html
        assert "95.0%" not in html
        assert "EUR" in html
        assert "EUR" in md

    def test_coverage_and_site_count_appear_in_ancestry_section(self, full_result, settings):
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "4,000 of the model's sites observed (85% coverage)" in html
        assert "4,000 of the model's sites observed (85% coverage)" in md
        ancestry_start = md.index("## Ancestry and haplogroups")
        ancestry_end = md.index("## Appendix")
        ancestry_slice = md[ancestry_start:ancestry_end]
        assert "of the model's sites observed" not in ancestry_slice
        dq_start = md.index("<summary>Data quality</summary>")
        dq_end = md.index("</details>", dq_start)
        assert "4,000 of the model's sites observed (85% coverage)" in md[dq_start:dq_end]

    def test_dropped_panel_is_named_in_reports(self, full_result, settings):
        full_result.ancestry.panel_superpopulations = {
            "1000g": "EUR",
            "hgdp_1kg": "dropped (coverage < floor)",
        }
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "hgdp_1kg was not fused (coverage below floor)" in html
        assert "hgdp\\_1kg was not fused (coverage below floor)" in md or "hgdp_1kg was not fused" in md
        assert "disagreed" not in html
        assert "Fused across" not in html

    def test_agreeing_panels_are_named_in_both_report_formats(self, full_result, settings):
        """Issue #98: a fused call must say which panels agreed, not just the label.

        The fused posterior sharpens on agreement, so a reader cannot tell two
        panels agreeing from one panel being certain unless the report says so.
        """
        full_result.ancestry.panel_superpopulations = {"1000g": "EUR", "hgdp_1kg": "EUR"}
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "hgdp_1kg" in html
        assert "agreed" in html
        # Markdown escapes the underscore (`hgdp\_1kg`), as it does every other
        # external string in that table.
        assert "hgdp" in md

    def test_disagreeing_panels_are_flagged(self, full_result, settings):
        full_result.ancestry.panel_superpopulations = {"1000g": "EUR", "hgdp_1kg": "SAS"}
        html = render(full_result, settings)
        assert "disagreed" in html

    def test_a_single_panel_call_says_nothing_about_panels(self, full_result, settings):
        html = render(full_result, settings)
        assert "reference panels" not in html

    def test_no_fine_population_leaves_no_stray_parentheses(self, full_result, settings):
        full_result.ancestry.fine_population = None
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "()" not in html
        assert "()" not in md

    def test_build_context_exposes_ancestry_composition_only_for_a_gated_call(
        self, full_result, settings
    ):
        ctx = build_context(full_result, settings)
        composition = ctx["ancestry_composition"]
        assert isinstance(composition, dict)
        assert composition["rows"]
        full_result.ancestry = None
        refused = build_context(full_result, settings)
        assert refused["ancestry_composition"] is None

    def test_estimated_composition_does_not_reach_user_facing_reports(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "Estimated composition" not in html
        assert "Estimated composition" not in md


class TestEscaping:
    def test_content_is_html_escaped(self, full_result, settings):
        """Trait names come from an external catalogue and must not inject markup."""
        full_result.prs[0].trait = "<img src=x onerror=alert(1)>"
        html = render(full_result, settings)
        assert "<img src=x" not in html
        assert "&lt;img" in html


class TestWrite:
    def test_writes_file_to_sample_directory(self, full_result, settings):
        path = write(full_result, settings)
        assert path.exists()
        assert path.name == "report.html"
        assert "testsample" in path.read_text()


class TestPartialResults:
    def test_renders_with_only_ingest_completed(self, provenance, settings):
        html = render(AnalysisResult(provenance=provenance), settings)
        assert "638,000" in html
        assert "No polygenic scores" in html

    def test_renders_without_ancestry(self, full_result, settings):
        full_result.ancestry = None
        html = render(full_result, settings)
        assert "could not be inferred" in html


class TestConfidenceGrading:
    def test_prs_confidence_uses_weight_mass_over_variant_count(self):
        """Matching many variants while missing the heavy ones is not good coverage."""
        finding = PRSFinding(
            pgs_id="PGS1", score=1.0, match_rate=0.95, effective_coverage=0.95,
            weight_mass_coverage=0.35,
        )
        assert finding.confidence is Confidence.UNRELIABLE

    def test_prs_without_weight_mass_is_not_graded_at_all(self):
        """Issue #57: the fallback graded on the raw match rate.

        `effective_coverage` on a VCF-path score is variants matched over
        variants total. That is the number the weight-mass metric exists to
        replace, so falling back to it handed a `high` badge to the scores with
        the weakest evidence.
        """
        finding = PRSFinding(
            pgs_id="PGS1", score=1.0, effective_coverage=0.95,
            variants_total=100, variants_matched=95,
        )
        assert finding.confidence is Confidence.UNRELIABLE


class TestPharmacogenomicCard:
    """The card is handed to someone else, so it has to stand on its own: no

    dose language, every uncallable gene visible, and no disagreement with the
    main report about which genes exist.
    """

    def test_card_is_a_standalone_document(self, full_result, settings):
        card = render_card(full_result, settings)
        assert card.startswith("<!doctype html>")
        assert "</html>" in card

    def test_card_makes_no_external_requests(self, full_result, settings):
        """A card handed to a pharmacist must not fetch anything, ever."""
        card = render_card(full_result, settings)
        for marker in ("http://", "https://", "//cdn", "<script", "@import", "<link"):
            assert marker not in card, marker

    def test_callable_gene_shows_diplotype_phenotype_and_drugs(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "CYP2C19" in card
        assert "*1/*2" in card
        assert "Intermediate Metabolizer" in card
        assert "clopidogrel" in card

    def test_uncallable_gene_appears_with_its_reason(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "CYP2D6" in card
        assert "CYP2D6 activity depends on gene deletions" in card
        assert "CYP2D6 activity depends on gene deletions..." not in card

    def test_uncallable_gene_lists_its_affected_drugs(self, full_result, settings):
        """The likely mistake is copying report.html.j2's uncallable table, which

        omits drugs entirely — a prescriber needs to see codeine/tramadol listed
        against CYP2D6 even though it could not be called.
        """
        card = render_card(full_result, settings)
        assert "codeine" in card
        assert "tramadol" in card

    def test_card_states_no_dose(self, full_result, settings):
        """No dose, dose change or drug-substitution text may appear; `recommendations`

        strings carry exactly that language and must never be rendered on the card.
        """
        card = render_card(full_result, settings)
        assert "25 mg" not in card
        assert "Reduce the starting dose" not in card
        assert re.search(r"\d+\s?mg", card) is None
        assert "no dosing advice" in card.lower()

    def test_card_and_report_agree_on_every_gene(self, full_result, settings):
        html = render(full_result, settings)
        card = render_card(full_result, settings)
        for f in full_result.pgx:
            assert f.gene in html
            assert f.gene in card

    def test_ancestry_notes_render_for_mismatch_and_pair(self, full_result, settings):
        scores = [
            PRSFinding(pgs_id="A", trait="Trait", score=1, percentile=40,
                       ancestry_used="EAS", ancestry_match="mismatched",
                       dev_ancestry="European", weight_mass_coverage=.9,
                       variants_total=10, variants_matched=10),
            PRSFinding(pgs_id="B", trait="Trait", score=1, percentile=65,
                       ancestry_used="EAS", ancestry_match="matched",
                       weight_mass_coverage=.9, variants_total=10, variants_matched=10),
        ]
        result = full_result.model_copy(update={
            "prs": scores,
            "ancestry": full_result.ancestry.model_copy(update={"superpopulation": "EAS"}),
        })
        html = render(result, settings)
        assert "may be miscalibrated" in html
        assert "European" in html and "East Asian" in html
        assert "25 percentile points" in html
        assert html.count("25 percentile points") == 1

    def test_matched_score_has_no_mismatch_caveat(self, full_result, settings):
        score = PRSFinding(pgs_id="A", trait="Trait", score=1, percentile=50,
                           ancestry_used="EUR", ancestry_match="matched",
                           weight_mass_coverage=.9, variants_total=10, variants_matched=10)
        assert "may be miscalibrated" not in render(full_result.model_copy(update={"prs": [score]}), settings)

    def test_card_says_it_is_not_a_clinical_test(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "This is not a medical test" in card
        assert "not an accredited" in card.lower()
        assert "do not file" in card.lower()

    def test_card_renders_tagged_negative_in_tagged_section_with_proxy_evidence(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T (tagged)",
                phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
                drugs=["abacavir"],
                tagged=True,
                tag_negative=True,
            )
        ]
        card = render_card(full_result, settings)
        assert "Tagged proxy results (not sequenced types)" in card
        assert "proxy SNP, not a sequenced type" in card
        assert "HLA-B*57:01" in card
        # Callable section shows empty state
        assert "No gene could be called from this data" in card

    def test_card_medication_list_with_unmatched_and_empty_cell_caveat(
        self, full_result, settings
    ):
        full_result.profile = Profile(medications=["clopidogrel", "Panadol"])
        card = render_card(full_result, settings)
        assert "Reported medications" in card
        assert "Panadol" in card
        assert "listed, name not recognised" in card
        assert "clopidogrel" in card
        assert 'An empty "Currently taking" cell' in card

    def test_card_has_no_dark_mode_block(self, full_result, settings):
        """The card is print-first; a dark-mode block would print as an unreadable

        grey slab and waste toner.
        """
        card = render_card(full_result, settings)
        assert "prefers-color-scheme" not in card

    def test_external_text_is_escaped(self, full_result, settings):
        full_result.pgx[0].phenotype = "<img src=x onerror=alert(1)>"
        card = render_card(full_result, settings)
        assert "<img src=x" not in card
        assert "&lt;img" in card

    def test_card_is_written_to_the_sample_directory(self, full_result, settings):
        path = write_card(full_result, settings)
        assert path is not None
        assert path.name == "pgx-card.html"
        assert path.exists()

    def test_no_card_when_pharmacogenomics_did_not_run(self, provenance, settings):
        """An empty card handed to a pharmacist would read as "nothing found",

        which is exactly the absent-result-read-as-normal error the rest of the
        pgx handling exists to prevent.
        """
        result = AnalysisResult(provenance=provenance)
        assert write_card(result, settings) is None
        assert not (settings.sample_dir("testsample") / "pgx-card.html").exists()

    def test_write_card_removes_a_stale_card(self, provenance, settings):
        sample_dir = settings.sample_dir("testsample")
        sample_dir.mkdir(parents=True, exist_ok=True)
        stale_card = sample_dir / "pgx-card.html"
        stale_card.write_text("stale card from previous run", encoding="utf-8")
        assert stale_card.exists()

        result = AnalysisResult(provenance=provenance)
        assert write_card(result, settings) is None
        assert not stale_card.exists()

    def test_write_all_includes_the_card(self, full_result, settings):
        paths = write_all(full_result, settings)
        assert "pgx-card.html" in {p.name for p in paths}
        assert "gp-card.html" in {p.name for p in paths}


class TestFdaLabelFlagsCard:
    """Issue #291: FDA boxed-warning / dosage-section flags on the PGx card."""

    def test_flagged_pair_renders_boxed_warning_gene_and_tga_caveat(
        self, full_result, settings
    ):
        card = render_card(full_result, settings)
        assert "boxed warning" in card
        assert "CYP2C19" in card
        assert "Therapeutic Goods Administration" in card
        assert pgx.FDA_LABEL_CAVEAT in card

    def test_no_flagged_pair_omits_boxed_warning_and_caveat(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="CYP3A5",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["tacrolimus"],
            ),
        ]
        card = render_card(full_result, settings)
        assert "boxed warning" not in card
        assert "Regulator labels" not in card
        assert "Therapeutic Goods Administration" not in card
        assert pgx.FDA_LABEL_CAVEAT not in card
        assert "CYP3A5" in card
        assert "Genes that could be called" in card

    def test_flag_lines_lead_with_the_gene_not_the_drug(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            ),
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T (tagged)",
                drugs=["abacavir"],
                tagged=True,
            ),
            PgxFinding(
                gene="VKORC1",
                diplotype="C/T",
                drugs=["warfarin"],
            ),
        ]
        card = render_card(full_result, settings)
        lines = [
            re.sub(r"<[^>]+>", "", item).strip()
            for item in re.findall(r"<li>(.*?)</li>", card, flags=re.I | re.S)
            if "boxed warning" in item.lower() or "dosage section" in item.lower()
        ]
        assert lines
        drugs = {"clopidogrel", "abacavir", "warfarin"}
        genes = []
        for line in lines:
            lowered = line.lower()
            idx = lowered.find(": boxed warning")
            if idx < 0:
                idx = lowered.find(": dosage section")
            lead = line[:idx].strip().lstrip("- ").strip() if idx >= 0 else line
            assert lead not in drugs
            genes.append(lead)
        assert genes == ["CYP2C19", "HLA-B*57:01", "VKORC1"]


class TestChunk16PgxCard:
    """Issue #242: three-line summary, drug truncation, compact untested table."""

    @pytest.fixture
    def chunk16_result(self, provenance: Provenance) -> AnalysisResult:
        """Synthetic fixture: one notable callable, two typical callable, one tagged
        negative, and nineteen uncallable genes. One callable gene has twelve drugs."""
        callable_notable = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate metabolizer",
            drugs=["clopidogrel"],
            recommendations=["Consider alternative"],
            origin=GenotypeOrigin.MEASURED,
        )
        callable_typical1 = PgxFinding(
            gene="CYP2C9",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=[f"drug{i:02d}" for i in range(1, 13)],
            origin=GenotypeOrigin.MEASURED,
        )
        callable_typical2 = PgxFinding(
            gene="VKORC1",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=["warfarin"],
            origin=GenotypeOrigin.MEASURED,
        )
        tagged_neg = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="negative",
            phenotype="Negative",
            drugs=["abacavir"],
            tagged=True,
            tag_negative=True,
            origin=GenotypeOrigin.MEASURED,
        )
        from gene_analyser.pgx import REFERENCE_ALLELE_SENTENCE

        uncallable = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason=(
                    f"23 of the 23 positions that define GENE{i:02d}'s star alleles were not observed in "
                    f"this input. {REFERENCE_ALLELE_SENTENCE} The diplotype is withheld."
                ),
                defining_positions_total=23,
                defining_positions_missing=23,
                drugs=["aspirin"],
            )
            for i in range(1, 20)
        ]
        return AnalysisResult(
            provenance=provenance,
            pgx=[
                callable_notable,
                callable_typical1,
                callable_typical2,
                tagged_neg,
                *uncallable,
            ],
        )

    def test_summary_counts_match_the_fixture(self, chunk16_result, settings):
        card = render_card(chunk16_result, settings)
        assert (
            "3 genes read: CYP2C19 Intermediate metabolizer, 2 with the usual result."
            in card
        )
        assert "1 tag SNP negative (not clearance)." in card
        assert (
            "19 genes untested; a dedicated pharmacogenomic panel is needed before any of their drugs."
            in card
        )
        summary_pos = card.index("3 genes read: CYP2C19 Intermediate metabolizer")
        table_pos = card.index("<table")
        assert summary_pos < table_pos

    def test_drug_cell_truncates_at_eight_with_a_pointer(self, chunk16_result, settings):
        card = render_card(chunk16_result, settings)
        assert "drug08" in card
        assert "drug09" not in card
        assert "and 4 more (full list in report.html)" in card
        report_html = render(chunk16_result, settings)
        assert "drug09" in report_html

    def test_reference_allele_footnote_appears_once(self, chunk16_result, settings):
        from gene_analyser import pgx

        card = render_card(chunk16_result, settings)
        assert card.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1

    def test_rows_read_notable_then_tagged_then_typical_then_untested(self, chunk16_result, settings):
        tagged_pos = PgxFinding(
            gene="HLA-A*31:01",
            diplotype="positive",
            phenotype="Positive",
            drugs=["carbamazepine"],
            tagged=True,
            tag_negative=False,
            origin=GenotypeOrigin.MEASURED,
        )
        chunk16_result.pgx.append(tagged_pos)
        card = render_card(chunk16_result, settings)

        cyp2c19_pos = card.index("CYP2C19")
        typical_pos = card.index("CYP2C9")
        tagged_heading_pos = card.index("Tagged proxy results")
        untested_heading_pos = card.index("Genes that could NOT be called")

        assert cyp2c19_pos < typical_pos < untested_heading_pos
        assert cyp2c19_pos < tagged_heading_pos < untested_heading_pos

        hla_a_pos = card.index("HLA-A*31:01")
        hla_b_pos = card.index("HLA-B*57:01")
        assert hla_a_pos < hla_b_pos

    def test_untested_rows_are_one_short_reason_and_a_position_count(self, chunk16_result, settings):
        from gene_analyser import pgx

        card = render_card(chunk16_result, settings)
        for i in range(1, 20):
            assert f"GENE{i:02d}" in card
        assert card.count("0 of 23") == 19
        tr_matches = re.findall(r"<tr>(.*?)</tr>", card, re.DOTALL)
        for tr in tr_matches:
            assert pgx.REFERENCE_ALLELE_SENTENCE not in tr
        why_cells = re.findall(r"<td>Not enough of this gene was on the chip</td>", card)
        assert len(why_cells) == 19
        for cell in why_cells:
            inner = cell.replace("<td>", "").replace("</td>", "")
            assert len(inner) <= 60

    def test_one_callable_and_nineteen_untested_stays_short(self, provenance, settings):
        callable_one = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate metabolizer",
            drugs=["clopidogrel"],
            origin=GenotypeOrigin.MEASURED,
        )
        from gene_analyser.pgx import REFERENCE_ALLELE_SENTENCE

        uncallable = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason=(
                    f"23 of the 23 positions that define GENE{i:02d}'s star alleles were not observed in "
                    f"this input. {REFERENCE_ALLELE_SENTENCE} The diplotype is withheld."
                ),
                defining_positions_total=23,
                defining_positions_missing=23,
                drugs=["aspirin"],
            )
            for i in range(1, 20)
        ]
        res = AnalysisResult(
            provenance=provenance,
            pgx=[callable_one, *uncallable],
        )
        card = render_card(res, settings)
        visible_text = re.sub(r"<[^>]+>", " ", card)
        visible_text = " ".join(visible_text.split())
        # Budget is about 15% above the measured fixture (4811 chars), standing in
        # for "fits two A4 pages at the existing CSS", which was checked by printing.
        # If a later change trips it, the fix is to shorten the card, not to raise the number.
        assert len(visible_text) < 5600


class TestGpCard:
    """The printable GP handoff card for carrier and confirmatory findings.

    A physical A4 sheet with black-and-white photocopy-safe styling, no
    medicines/PGx rows, and up to 3 action items from discuss_actions.
    """

    def test_brca1_confirmatory_appears_and_pgx_does_not(self, full_result, settings):
        html = render_gp_card(full_result, settings)
        assert html.startswith("<!doctype html>")
        assert "</html>" in html
        assert "Carrier and confirmatory findings" in html
        assert "BRCA1" in html
        assert "Hereditary breast ovarian cancer syndrome" in html
        assert "not a diagnostic result" in html.lower()

        # PGx items stay on pgx-card.html
        assert "CYP2C19" not in html
        assert "clopidogrel" not in html
        assert "CYP2D6" not in html
        assert "codeine" not in html
        assert "tramadol" not in html
        assert "uncallable" not in html.lower()

    def test_omitted_when_nothing_to_hand_over(self, full_result, settings):
        full_result.clinical = []
        path = write_gp_card(full_result, settings)
        assert path is None
        assert not (settings.sample_dir("testsample") / "gp-card.html").exists()

        rendered_html = render(full_result, settings)
        assert 'href="gp-card.html"' not in rendered_html
        assert '`gp-card.html`' not in render_markdown(full_result, settings)

        ctx = build_context(full_result, settings)
        assert ctx["gp_card_name"] == ""
        assert ctx["gp_handoff"] == []

    def test_write_gp_card_removes_a_stale_card(self, full_result, settings):
        sample_dir = settings.sample_dir("testsample")
        sample_dir.mkdir(parents=True, exist_ok=True)
        stale = sample_dir / "gp-card.html"
        stale.write_text("stale GP card from earlier run", encoding="utf-8")
        assert stale.exists()

        full_result.clinical = []
        assert write_gp_card(full_result, settings) is None
        assert not stale.exists()

    def test_quiet_carrier_cftr_het_appears(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                chrom="7",
                pos=117559590,
                ref="ATCT",
                alt="A",
                rsid="rs121908745",
                genotype="0/1",
                zygosity="heterozygous",
                gene="CFTR",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Cystic fibrosis"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        path = write_gp_card(full_result, settings)
        assert path is not None
        assert path.name == "gp-card.html"
        assert path.exists()

        html = render_gp_card(full_result, settings)
        assert "CFTR" in html or "Cystic fibrosis" in html
        assert "Carrier:" in html or "cystic fibrosis" in html.lower()
        assert "CYP2C19" not in html

    def test_hfe_het_writes_a_card_with_quiet_carrier_wording(self, full_result, settings):
        """Issue #228: the quiet carrier now leads and is handed off; the
        wording stays quiet and the source is the measured call, not a list."""
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        recs = recommend.build(full_result, settings)
        hfe_recs = [r for r in recs if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].category is RecCategory.FAMILY
        assert "planning a family" in hfe_recs[0].action.lower()
        assert hfe_recs[0].actionability_source == "measured pathogenic call"
        path = write_gp_card(full_result, settings)
        assert path is not None
        html = path.read_text(encoding="utf-8")
        assert hfe_recs[0].headline in html
        assert "planning a family" in html.lower()
        assert (settings.sample_dir("testsample") / "gp-card.html").exists()

    def test_three_item_cap_and_overflow(self, full_result, settings):
        genes = [
            ("BRCA1", "17", 43044295, "Hereditary breast ovarian cancer syndrome"),
            ("BRCA2", "13", 32315474, "Hereditary breast ovarian cancer condition two"),
            ("TP53", "17", 7673802, "Li-Fraumeni syndrome"),
            ("MLH1", "3", 37034841, "Lynch syndrome"),
        ]
        full_result.clinical = [
            ClinicalFinding(
                gene=g,
                chrom=ch,
                pos=pos,
                ref="C",
                alt="T",
                genotype="1/1",
                zygosity="homozygous_alt",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=[cond],
                origin=GenotypeOrigin.MEASURED,
            )
            for g, ch, pos, cond in genes
        ]
        ctx = build_context(full_result, settings)
        assert len(ctx["gp_handoff"]) == 3
        assert ctx["gp_handoff_further"] == 1

        html = render_gp_card(full_result, settings)
        assert "Hereditary breast ovarian cancer syndrome" in html
        assert "Hereditary breast ovarian cancer condition two" in html
        assert "Lynch syndrome" in html
        assert "Li-Fraumeni syndrome" not in html
        assert "Further 1 finding is in the full report." in html

    def test_no_external_urls_inline_css_only(self, full_result, settings):
        html = render_gp_card(full_result, settings)
        assert "http://" not in html
        assert "https://" not in html
        assert "<link" not in html.lower()
        assert "<script" not in html.lower()
        assert "prefers-color-scheme" not in html

    def test_escaping(self, full_result, settings):
        full_result.clinical[0].conditions = ["<img src=x onerror=alert(1)>"]
        html = render_gp_card(full_result, settings)
        assert "<img src=x" not in html
        assert "&lt;img" in html

    def test_write_all_behaviour(self, full_result, settings):
        paths = write_all(full_result, settings)
        names = {p.name for p in paths}
        assert "gp-card.html" in names
        assert "pgx-card.html" in names
        assert "report.html" in names
        assert "report.md" in names

        # When clinical is empty, gp-card is omitted but pgx-card remains
        full_result.clinical = []
        paths_no_clinical = write_all(full_result, settings)
        names_no_clinical = {p.name for p in paths_no_clinical}
        assert "gp-card.html" not in names_no_clinical
        assert "pgx-card.html" in names_no_clinical

    def test_report_file_links(self, full_result, settings):
        html = render(full_result, settings)
        assert 'href="gp-card.html"' in html
        assert '<code>gp-card.html</code>' in html
        md = render_markdown(full_result, settings)
        assert '`gp-card.html`' in md

        full_result.clinical = []
        html_no_gp = render(full_result, settings)
        assert 'gp-card.html' not in html_no_gp
        md_no_gp = render_markdown(full_result, settings)
        assert 'gp-card.html' not in md_no_gp

    def test_rare_confirmatory_item_shows_frequency_plausibility_and_test_type(
        self, plausibility_result, settings
    ):
        html = render_gp_card(plausibility_result, settings)
        assert "Population frequency: 1e-05 (gnomAD v4.1 exomes)" in html
        assert "a misread is more likely than a real carrier call" in html
        assert GP_TEST_NUCLEAR in html

    def test_common_confirmatory_item_has_no_plausibility_sentence(
        self, plausibility_result, settings
    ):
        html = render_gp_card(plausibility_result, settings)
        assert "Population frequency: 0.02 (ClinVar AF_EXAC)" in html
        assert GP_TEST_NUCLEAR in html
        assert html.count("a misread is more likely than a real carrier call") == 1

    def test_mt_item_names_mitochondrial_sequencing(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                chrom="MT",
                pos=1555,
                ref="A",
                alt="G",
                rsid="rs267606617",
                genotype="1",
                zygosity="homoplasmic",
                gene="MT-RNR1",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Aminoglycoside-induced sensorineural deafness"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        html = render_gp_card(full_result, settings)
        assert GP_TEST_MT in html
        assert "targeted variant confirmation" not in html

    def test_quiet_carrier_keeps_its_three_lines(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        html = render_gp_card(full_result, settings)
        assert "Confirmatory test that settles this" not in html
        assert "a misread is more likely than a real carrier call" not in html
        assert "Population frequency:" in html
        assert "planning a family" in html.lower()
        assert "Next step:" in html

    def test_item_without_a_clinical_link_gets_no_test_line(
        self, full_result, settings, monkeypatch
    ):
        unlinked_rec = Recommendation(
            category=RecCategory.CONFIRMATORY,
            title="Unlinked variant finding",
            meaning="Carrier of an unlinked variant.",
            action="Discuss with GP.",
            rationale="Unlinked variant rationale.",
            source="Test source",
            citation="Test citation",
            grade=EvidenceGrade.SUPPORTED,
            actionability=Actionability.ACTIONABLE,
            finding_ref="rs999999999",
        )
        monkeypatch.setattr(
            "gene_analyser.recommend.build",
            lambda res, s: [unlinked_rec],
        )
        html = render_gp_card(full_result, settings)
        assert "Unlinked variant finding" in html
        assert "Confirmatory test that settles this" not in html

    def test_gp_card_keeps_banner_print_css_and_medicines_pointer(
        self, full_result, settings
    ):
        full_result.provenance.synthetic = True
        html = render_gp_card(full_result, settings)
        assert SYNTHETIC_BANNER in html
        assert "@page" in html
        assert "Medicines are not on this page" in html


# Two real CPIC drug names, both carrying a comma of their own. G6PD's list holds
# both, so this is what a real card renders rather than a constructed edge case.
COMMA_BEARING_DRUGS = [
    "Ascorbic acid (vitamin C), combinations",
    "Ascorbic acid (vitamin C), plain",
    "primaquine",
]


@pytest.fixture
def comma_drug_result(provenance) -> AnalysisResult:
    return AnalysisResult(
        provenance=provenance,
        pgx=[PgxFinding(gene="G6PD", diplotype="B/B", drugs=COMMA_BEARING_DRUGS)],
    )


class TestDrugListSeparator:
    """Drug lists must stay readable as lists.

    Joined with ", ", G6PD's list rendered as though "combinations" and "plain"
    were drugs in their own right — the reader's only question is whether the
    drug in front of them is on the list, and two of the entries they saw did
    not exist. The separator has to be one that cannot occur inside a name.
    """

    def _drug_cell(self, html: str) -> str:
        """The cell holding the combined gene-row drug list.

        A later drug-index table lists each drug on its own row, so this
        looks for the semicolon-joined list rather than the first cell that
        happens to mention ascorbic acid.
        """
        match = re.search(r"<td>([^<]*Ascorbic[^<]*; [^<]*)</td>", html)
        assert match, "no combined drug-list cell found"
        return match.group(1).strip()

    def test_card_list_splits_back_into_the_original_drugs(
        self, comma_drug_result, settings
    ):
        cell = self._drug_cell(render_card(comma_drug_result, settings))
        assert cell.split("; ") == COMMA_BEARING_DRUGS

    def test_report_list_splits_back_into_the_original_drugs(
        self, comma_drug_result, settings
    ):
        cell = self._drug_cell(render(comma_drug_result, settings))
        assert cell.split("; ") == COMMA_BEARING_DRUGS

    def test_splitting_on_comma_would_invent_drugs(self, comma_drug_result, settings):
        """Guards the regression directly: this is what the reader used to see."""
        cell = self._drug_cell(render_card(comma_drug_result, settings))
        assert "combinations" not in cell.split(", ")
        assert "plain" not in cell.split(", ")


class TestProvenanceVersions:
    """Version strings on the report footer and PGx card (#31)."""

    def test_set_versions_appear_on_html_markdown_and_card(
        self, full_result, settings
    ):
        full_result.provenance.pharmcat_version = "3.4.0"
        full_result.provenance.clinvar_file_date = "2026-08-01"
        full_result.provenance.just_prs_version = "0.7.7"

        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        card = render_card(full_result, settings)

        for blob in (html, markdown, card):
            assert "3.4.0" in blob
            assert "2026-08-01" in blob
            assert "0.7.7" in blob
            assert "PharmCAT 3.4.0" in blob
            assert "ClinVar 2026-08-01" in blob
            assert "just-prs 0.7.7" in blob

    def test_unset_versions_still_load_and_render(self, full_result, settings):
        assert full_result.provenance.pharmcat_version is None
        assert full_result.provenance.clinvar_file_date is None
        assert full_result.provenance.just_prs_version is None

        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        card = render_card(full_result, settings)

        assert "<footer>" in html
        assert "not medical advice" in html.lower() or "personal education" in html
        assert "PharmCAT/" in markdown or "just-prs" in markdown
        assert "<footer>" in card
        assert "PharmCAT 3.4.0" not in html
        assert "ClinVar 2026-08-01" not in html


class TestCategoryFirst:
    def test_every_category_renders(self, provenance, settings):
        html = render(AnalysisResult(provenance=provenance), settings)
        md = render_markdown(AnalysisResult(provenance=provenance), settings)
        assert "<h3>Data quality</h3>" in html
        assert "## Appendix" in md
        assert "<summary>Data quality</summary>" in md
        assert not any(
            line == "## Data quality" for line in md.splitlines()
            if re.match(r"^## (?!#)", line)
        )
        for label in (
            "Cancer",
            "Metabolism",
            "Carrier status and family",
            "Heart, blood and circulation",
            "Kidney and urinary",
            "Brain and nervous system",
            "Eyes and senses",
            "Immunity and infection",
            "Nutrition",
            "Fitness, appearance and other traits",
            "Research traits",
            "Other traits, not yet sorted",
        ):
            assert f"<h2>{label}</h2>" not in html
            assert f"## {label}" not in md

        # Medications heading present because pgx did not run
        assert "<h2>Medicines</h2>" in html
        assert "## Medicines" in md
        assert "The pharmacogenomics stage did not run." in html
        assert "The pharmacogenomics stage did not run." in md

    def test_empty_category_says_so(self, provenance, settings):
        html = render(AnalysisResult(provenance=provenance), settings)
        assert "<h2>Metabolism</h2>" not in html
        assert "Nothing testable in this category from this chip" not in html

    def test_cancer_prs_renders_under_cancer_not_carrier(self, provenance, settings):
        prs = PRSFinding(
            pgs_id="PGS000004",
            trait="Breast cancer",
            score=1.23,
            percentile=75.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=300,
            variants_matched=290,
            match_rate=0.96,
            coverage_tier="reliable",
            ancestry_used="EUR",
        )
        res = AnalysisResult(provenance=provenance, prs=[prs])
        md = render_markdown(res, settings)
        html = render(res, settings)

        assert "## Cancer" in md
        if "## Carrier status and family" in md:
            carrier_part = md.split("## Carrier status and family")[1].split("## ")[0]
            assert "Breast cancer" not in carrier_part

        cancer_part = md.split("## Cancer")[1].split("## ")[0]
        assert "Breast cancer" in cancer_part

        assert "<h2>Cancer</h2>" in html
        assert "Breast cancer" in html
        after_cancer = html.split("<h2>Cancer</h2>")[1]
        cancer_html = after_cancer.split("<h2>")[0] if "<h2>" in after_cancer else after_cancer.split("</section>")[0]
        assert "Breast cancer" in cancer_html

    def test_kidney_prs_renders_under_kidney(self, provenance, settings):
        prs = PRSFinding(
            pgs_id="PGS000005",
            trait="Chronic kidney disease",
            score=1.23,
            percentile=75.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=300,
            variants_matched=290,
            match_rate=0.96,
            coverage_tier="reliable",
            ancestry_used="EUR",
        )
        res = AnalysisResult(provenance=provenance, prs=[prs])
        md = render_markdown(res, settings)
        html = render(res, settings)

        assert "## Kidney and urinary" in md
        kidney_part = md.split("## Kidney and urinary")[1].split("## ")[0]
        assert "Chronic kidney disease" in kidney_part

        assert "<h2>Kidney and urinary</h2>" in html
        assert "Chronic kidney disease" in html

    def test_unmatched_trait_renders_in_unsorted_appendix_after_body(self, provenance, settings):
        res = AnalysisResult(
            provenance=provenance,
            prs=[
                PRSFinding(
                    pgs_id="PGS000010",
                    trait="Lactose tolerance",
                    score=1.0,
                    percentile=50.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
                PRSFinding(
                    pgs_id="PGS000011",
                    trait="Height",
                    score=1.0,
                    percentile=50.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
                PRSFinding(
                    pgs_id="PGS000012",
                    trait="Chronotype",
                    score=1.0,
                    percentile=50.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
            ],
        )
        md = render_markdown(res, settings)
        html = render(res, settings)

        assert "<summary>Other traits, not yet sorted</summary>" in md
        assert "## Nutrition" in md
        assert "## Fitness, appearance and other traits" in md

        idx_unsorted = md.index("<summary>Other traits, not yet sorted</summary>")
        idx_nutrition = md.index("## Nutrition")
        idx_fitness = md.index("## Fitness, appearance and other traits")
        assert idx_unsorted > idx_nutrition
        assert idx_unsorted > idx_fitness

        fitness_slice = md.split("## Fitness, appearance and other traits")[1]
        fitness_slice = fitness_slice.split("\n## ", 1)[0]
        assert "Chronotype" not in fitness_slice
        unsorted_start = md.index("<summary>Other traits, not yet sorted</summary>")
        unsorted_end = md.index("</details>", unsorted_start)
        unsorted_slice = md[unsorted_start:unsorted_end]
        assert "Chronotype" in unsorted_slice

        explanation = "These traits matched no chapter rule. They are listed so nothing computed is silently hidden; the grouping is organisational, not medical."
        assert explanation in md
        assert explanation in html
        assert "<h3>Other traits, not yet sorted</h3>" in html

    def test_research_trait_renders_in_research_table_only(self, provenance, settings):
        prs = PRSFinding(
            pgs_id="PGS000020",
            trait="Mean FA in the splenium of the corpus callosum",
            score=1.5,
            percentile=99.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
            match_rate=0.95,
            coverage_tier="reliable",
            ancestry_used="EUR",
        )
        res = AnalysisResult(provenance=provenance, prs=[prs])
        md = render_markdown(res, settings)
        html = render(res, settings)

        assert "<summary>Research traits</summary>" in md
        assert "Research traits" not in [
            line[3:] for line in md.splitlines() if re.match(r"^## (?!#)", line)
        ]
        assert "<h3>Research traits</h3>" in html

        research_start = md.index("<summary>Research traits</summary>")
        research_end = md.index("</details>", research_start)
        research_slice = md[research_start:research_end]
        assert "Mean FA in the splenium of the corpus callosum" in research_slice

        body_h2s = (
            "Cancer",
            "Heart, blood and circulation",
            "Metabolism",
            "Kidney and urinary",
            "Brain and nervous system",
            "Eyes and senses",
            "Immunity and infection",
            "Nutrition",
            "Fitness, appearance and other traits",
        )
        for title in body_h2s:
            heading = f"## {title}"
            if heading not in md:
                continue
            start = md.index(heading)
            rest = md[start + len(heading):]
            nxt = re.search(r"^## (?!#)", rest, re.M)
            slice_ = rest[: nxt.start()] if nxt else rest
            assert "Mean FA in the splenium of the corpus callosum" not in slice_

        ctx = build_context(res, settings)
        for rec in ctx["worth_acting_on"]:
            assert "Mean FA in the splenium of the corpus callosum" not in (rec.title or "")
            assert "Mean FA in the splenium of the corpus callosum" not in (rec.citation or "")
        for rec in ctx["genetic_recommendations"]:
            assert "Mean FA in the splenium of the corpus callosum" not in (rec.title or "")

        assert "This is a genetic rank for" not in md
        assert "Higher than about" not in md

    def test_viewer_renders_cancer_kidney_research_and_unsorted(self, provenance):
        from fastapi.testclient import TestClient
        from gene_analyser.viewer import create_app

        res = AnalysisResult(
            provenance=provenance,
            prs=[
                PRSFinding(
                    pgs_id="PGS000001",
                    trait="Breast cancer",
                    score=1.0,
                    percentile=80.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
                PRSFinding(
                    pgs_id="PGS000002",
                    trait="Chronic kidney disease",
                    score=1.0,
                    percentile=80.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
                PRSFinding(
                    pgs_id="PGS000003",
                    trait="Chronotype",
                    score=1.0,
                    percentile=50.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
                PRSFinding(
                    pgs_id="PGS000004",
                    trait="Mean FA in the splenium of the corpus callosum",
                    score=1.0,
                    percentile=99.0,
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=100,
                    variants_matched=95,
                    match_rate=0.95,
                    coverage_tier="reliable",
                    ancestry_used="EUR",
                ),
            ],
        )
        viewer_html = TestClient(create_app("demo", loader=lambda _: res)).get("/").text
        assert "Cancer" in viewer_html
        assert "Kidney and urinary" in viewer_html
        assert "Other traits, not yet sorted" in viewer_html
        assert "Research traits" in viewer_html
        assert "Breast cancer" in viewer_html
        assert "Chronic kidney disease" in viewer_html
        assert "Chronotype" in viewer_html
        assert "Mean FA in the splenium of the corpus callosum" in viewer_html

    def test_clinvar_wins_dedupe_and_keeps_catalogue_text(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs80357906",
                name="BRCA1 catalogue row",
                gene="BRCA1",
                category=Category.CARRIER_FAMILY,
                tier="supported",
                genotype="0/1",
                interpretation="Catalogue sentence for this genotype.",
                status=PanelStatus.MEASURED,
                citation="ClinVar",
                rsid="rs80357906",
            )
        ]
        html = render(full_result, settings)
        assert html.count("rs80357906") >= 1
        assert "BRCA1 catalogue row" in html
        assert "Catalogue sentence for this genotype." in html

    def test_curiosity_is_visibly_not_health_information(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs4680",
                name="COMT Val158Met",
                gene="COMT",
                category=Category.BRAIN_NERVOUS,
                tier="curiosity",
                genotype="0/1",
                interpretation="For interest.",
                status=PanelStatus.MEASURED,
                citation="Lachman 1996",
                rsid="rs4680",
            )
        ]
        html = render(full_result, settings)
        assert "for interest only — not health information" in html.lower()
        assert "COMT Val158Met" in html


class TestProfile:
    """Issue #44: an optional profile.json changes the report only when present."""

    def test_no_profile_renders_identically_to_explicit_none(self, full_result, settings, monkeypatch):
        assert full_result.profile is None
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        a = render(full_result, settings)

        import copy

        other = copy.deepcopy(full_result)
        other.profile = None
        b = render(other, settings)
        assert a == b

    def test_no_profile_markdown_renders_identically(self, full_result, settings, monkeypatch):
        import copy

        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        a = render_markdown(full_result, settings)
        other = copy.deepcopy(full_result)
        other.profile = None
        b = render_markdown(other, settings)
        assert a == b

    def test_profile_header_row_appears(self, full_result, settings):
        full_result.profile = Profile(
            age=47, sex_at_birth=SexAtBirth.FEMALE, medications=["escitalopram 10mg"]
        )
        html = render(full_result, settings)
        assert "age 47" in html
        assert "female" in html
        assert "1 medication" in html

    def test_matched_drug_appears_in_recommendations(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        html = render(full_result, settings)
        assert "clopidogrel" in html.lower()

    def test_card_omits_currently_taking_when_no_profile(self, full_result, settings):
        full_result.profile = None
        card = render_card(full_result, settings)
        assert "Currently taking" not in card

    def test_card_currently_taking_cell_populated(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        card = render_card(full_result, settings)
        assert "Currently taking" in card
        assert "clopidogrel" in card

    def test_card_uncallable_currently_taking_cell_populated(self, full_result, settings):
        full_result.profile = Profile(medications=["codeine phosphate"])
        card = render_card(full_result, settings)
        assert "codeine" in card

    def test_card_callable_table_sorts_notable_first(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="ABCG2",
                diplotype="*1/*1",
                phenotype="Normal Function",
                drugs=["rosuvastatin"],
                origin=GenotypeOrigin.MEASURED,
            ),
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                drugs=["clopidogrel"],
                origin=GenotypeOrigin.MEASURED,
            ),
        ]
        card = render_card(full_result, settings)
        cyp_pos = card.index("CYP2C19")
        abc_pos = card.index("ABCG2")
        assert cyp_pos < abc_pos

    def test_card_displays_au_drug_names(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="CYP2C9",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["glyburide"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        card = render_card(full_result, settings)
        assert "glibenclamide (glyburide)" in card

    def test_medication_action_leads_to_pgx_card(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel"])
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert 'href="pgx-card.html"' in html
        assert "Take the report to the prescriber" not in html
        assert "pgx-card.html" in md
        assert "Take the report to the prescriber" not in md

    def test_medication_name_is_html_escaped(self, full_result, settings):
        full_result.profile = Profile(
            medications=["weird | drug <b>x</b> `y`"]
        )
        html = render(full_result, settings)
        assert "<b>x</b>" not in html
        assert "&lt;b&gt;" in html


class TestRenderMetadata:
    """Issue #232: profile nudges and the two cover dates."""

    def test_profile_missing_flag_tracks_the_identity_check(self, full_result, settings):
        assert full_result.profile is None
        assert build_context(full_result, settings)["profile_missing"] is True
        # An explicitly present but empty profile is not missing.
        supplied = full_result.model_copy(update={"profile": Profile()})
        assert build_context(supplied, settings)["profile_missing"] is False

    def test_html_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        html = render(full_result, settings)
        assert "No profile supplied. Add <code>results/" in html
        assert "(age, sex at birth, medicines) for medication matching and age-based screening." in html
        supplied = full_result.model_copy(update={"profile": Profile(medications=["clopidogrel"])})
        assert "No profile supplied" not in render(supplied, settings)

    def test_markdown_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        md = render_markdown(full_result, settings)
        assert "No profile supplied. Add" in md
        assert "(age, sex at birth, medicines) for medication matching and age-based screening." in md
        # The angle brackets must not survive unescaped into raw Markdown HTML
        # (the nudge line, not the footer's own results/<sample>/ mention).
        nudge = next(line for line in md.splitlines() if "No profile supplied" in line)
        assert re.search(r"(?<!\\)<sample>", nudge) is None
        assert r"\<sample\>" in nudge
        supplied = full_result.model_copy(update={"profile": Profile(medications=["clopidogrel"])})
        assert "No profile supplied" not in render_markdown(supplied, settings)

    def test_pgx_card_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "No profile supplied. Add" in card
        assert "(age, sex at birth, medicines) for medication matching and age-based screening." in card
        assert "Currently taking" not in card
        supplied = full_result.model_copy(update={"profile": Profile(medications=["clopidogrel"])})
        supplied_card = render_card(supplied, settings)
        assert "No profile supplied" not in supplied_card
        assert "Currently taking" in supplied_card

    def test_nudge_shows_for_synthetic_provenance_too(self, full_result, settings):
        full_result.provenance.synthetic = True
        assert "No profile supplied" in render(full_result, settings)
        assert "No profile supplied" in render_markdown(full_result, settings)

    def _rendered_result(self, full_result, analysed_at):
        return full_result.model_copy(
            update={
                "provenance": full_result.provenance.model_copy(
                    update={"analysed_at": analysed_at}
                )
            }
        )

    def test_rendered_at_is_the_shared_clock(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC))
        assert build_context(result, settings)["rendered_at"] == fixed

    def test_html_cover_shows_both_dates(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC))
        html = render(result, settings)
        assert "Data analysed 01 January 2020" in html
        assert "Report rendered 01 January 2030" in html
        assert "generated 01 January 2020" not in html

    def test_markdown_cover_shows_both_dates_as_separate_rows(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC))
        md = render_markdown(result, settings)
        assert "| Data analysed | 2020-01-01 00:00 UTC |" in md
        assert "| Report rendered | 2030-01-01 12:00 UTC |" in md
        assert "| Analysed |" not in md

    def test_cards_use_render_date_and_add_analysis_date_when_old(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC))
        card = render_card(result, settings)
        gp_card = render_gp_card(result, settings)
        for text in (card, gp_card):
            assert "generated 01 January 2030" in text
            assert "data analysed 01 January 2020" in text

    def test_cards_omit_analysis_date_within_a_day(self, full_result, settings, monkeypatch):
        """Exactly one day apart is still compact; a minute over is not."""
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        boundary = self._rendered_result(
            full_result, datetime(2029, 12, 31, 12, 0, tzinfo=UTC)
        )
        card = render_card(boundary, settings)
        assert "generated 01 January 2030" in card
        assert "data analysed" not in card
        over = self._rendered_result(
            full_result, datetime(2029, 12, 31, 11, 0, tzinfo=UTC)
        )
        assert "data analysed 31 December 2029" in render_card(over, settings)

    def test_naive_analysed_at_is_compared_as_utc(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0))
        assert build_context(result, settings)["analysed_long_ago"] is True
        assert "data analysed 01 January 2020" in render_card(result, settings)


class TestActionabilitySplit:
    """Issue #46: a short 'Look into this' block above the existing sections.

    `worth_acting_on` and the grouped remainder must partition
    `recommendations` exactly, and the two must not be silently reordered.
    """

    def test_nothing_goes_missing(self, full_result, settings):
        ctx = build_context(full_result, settings)
        grouped_total = sum(len(items) for _, items in ctx["grouped_recommendations"])
        extra_profile_items = len([r for r in ctx["medication_actions"] if r not in ctx["worth_acting_on"]])
        typical = len(ctx["typical_pgx_recs"])
        unusable = len(ctx["unusable_pgx_genes"])
        notes = len(ctx["no_action_notes"])
        gaps = len(ctx["pgx_gaps"])
        assert (
            len(ctx["worth_acting_on"])
            + grouped_total
            + extra_profile_items
            + typical
            + unusable
            + notes
            + gaps
            == len(ctx["recommendations"])
        )
        assert ctx["actionable_count"] == len(ctx["worth_acting_on"])

    def test_medication_actions_lead_under_their_own_heading(self, full_result, settings):
        """Issue #70 item 3: actionable items about a drug being taken now
        come first, under a heading, in both formats; the two blocks
        partition `worth_acting_on` in its original order."""
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        ctx = build_context(full_result, settings)
        assert ctx["medication_actions"]
        assert (
            ctx["quality_actions"] + ctx["other_actions"]
            == [r for r in ctx["worth_acting_on"] if r.category is not RecCategory.CURRENT_MEDICATIONS]
        )
        assert [r for r in ctx["medication_actions"] if r in ctx["worth_acting_on"]] == [
            r for r in ctx["worth_acting_on"] if r.category is RecCategory.CURRENT_MEDICATIONS
        ]
        assert all(
            r.category is RecCategory.CURRENT_MEDICATIONS for r in ctx["medication_actions"]
        )
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            head = text.index("Touching a medication you take now")
            assert text.index(look) < head < text.index(worth)
            assert head < text.index("clopidogrel", head)

    def test_lead_block_includes_from_profile_unmatched_items(
        self, full_result, settings
    ):
        full_result.profile = Profile(medications=["Panadol"])
        ctx = build_context(full_result, settings)
        unmatched_items = [
            r for r in ctx["no_action_notes"] if r.finding_ref == "profile"
        ]
        assert len(unmatched_items) == 1
        assert unmatched_items[0] not in ctx["medication_actions"]
        grouped_items = [r for _, items in ctx["grouped_recommendations"] for r in items]
        assert unmatched_items[0] not in grouped_items
        html = render(full_result, settings)
        assert html.count("Some medications did not match a pharmacogenomic result") == 1

    def test_no_medications_means_no_medication_heading(self, full_result, settings):
        full_result.profile = None
        ctx = build_context(full_result, settings)
        assert ctx["medication_actions"] == []
        assert ctx["quality_actions"] + ctx["other_actions"] == ctx["worth_acting_on"]
        assert "Touching a medication" not in render(full_result, settings)

    def test_worth_acting_on_precedes_everything_else(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        assert html.index("<h2>Look into this</h2>") < html.index("<h2>Worth knowing</h2>")
        assert markdown.index("Look into this") < markdown.index("## Worth knowing")

    def test_empty_top_block_renders_the_explanatory_sentence(self, settings):
        """A result with only a non-actionable (polygenic) finding.

        Deliberately not the shared `provenance` fixture: it sets
        `build_detected=True`, which is itself a data-quality recommendation
        and always actionable — that would populate the top block and defeat
        the point of this test.
        """
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[
                PRSFinding(
                    pgs_id="PGS000004",
                    trait="Breast cancer",
                    score=1.23,
                    percentile=92.0,
                    ancestry_used="EUR",
                    weight_mass_coverage=0.95,
                    effective_coverage=0.95,
                    variants_total=313,
                    variants_matched=300,
                )
            ],
        )
        ctx = build_context(result, settings)
        assert ctx["worth_acting_on"] == []
        assert ctx["grouped_recommendations"]
        html = render(result, settings)
        assert "Nothing here is a conversation this week" in html
        markdown = render_markdown(result, settings)
        assert "Nothing here is a conversation this week" in markdown

    def test_empty_remainder_renders_its_own_sentence(self, settings):
        """A result with only a data-quality finding — always actionable."""
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", heterozygous_mt_count=5,
            ),
        )
        ctx = build_context(result, settings)
        assert ctx["worth_acting_on"]
        assert ctx["grouped_recommendations"] == []
        html = render(result, settings)
        assert "Every recommendation is in the list above." in html
        assert "No recommendations were generated" not in html
        markdown = render_markdown(result, settings)
        assert "Every recommendation is in the list above." in markdown

    def test_no_recommendations_at_all_keeps_the_original_sentence(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        html = render(result, settings)
        assert "No recommendations were generated" in html
        markdown = render_markdown(result, settings)
        assert "No recommendations were generated" in markdown

    def test_actionability_source_is_escaped_in_markdown(self, full_result, settings, monkeypatch):
        """Mutation guard: `actionability_source` must carry `|md` like every
        other externally-sourced string, even though today's curated sources
        never contain a pipe."""
        import gene_analyser.recommend as recommend_module

        def fake_build(res, settings):
            return [
                Recommendation(
                    title="Test finding",
                    action="do something",
                    rationale="because",
                    category=RecCategory.CONFIRMATORY,
                    grade=EvidenceGrade.SUPPORTED,
                    source="src",
                    citation="cite",
                    gene="TESTGENE",
                    actionability=Actionability.ACTIONABLE,
                    actionability_source="List A | List B",
                )
            ]

        monkeypatch.setattr(recommend_module, "build", fake_build)
        markdown = render_markdown(full_result, settings)
        assert r"List A \| List B" in markdown
        assert "List A | List B" not in markdown


class TestGuidelineProvenanceRendering:
    """Tests for distinct rendering of demographic guideline recommendations (issue #47)."""

    def test_guideline_section_renders_with_distinct_markup(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        assert "Screening that applies to your age and sex" in html
        assert 'class="guideline-box"' in html
        assert 'class="badge guideline"' in html
        assert "not from your DNA" in html
        assert "Nothing in this section came from your DNA." in html
        guidelines_start = html.index("<h3>Screening that applies to your age and sex</h3>")
        guidelines_end = html.index("<h3>", guidelines_start + 1)
        guideline_slice = html[guidelines_start:guidelines_end]
        assert "age and sex based" in guideline_slice
        assert 'class="badge high"' not in guideline_slice
        assert ">established<" not in guideline_slice
        assert "Ask your GP whether this program applies to you." in guideline_slice
        assert "Book a free screening mammogram" not in html

    def test_guideline_section_appears_after_genetic_recommendations(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        assert html.index("Look into this") < html.index("Screening that applies to your age and sex")

    def test_no_guideline_titles_inside_worth_acting_on(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        worth_start = html.index("<h2>Look into this</h2>")
        guidelines_start = html.index("<h3>Screening that applies to your age and sex</h3>")
        worth_slice = html[worth_start:guidelines_start]
        assert "Bowel cancer screening" not in worth_slice
        assert "Breast cancer screening" not in worth_slice
        assert "Cervical screening" not in worth_slice
        assert "Cardiovascular disease risk assessment" not in worth_slice
        assert "Type 2 diabetes risk assessment" not in worth_slice

    def test_prs_tails_not_grouped_as_screening(self, full_result, settings):
        ctx = build_context(full_result, settings)
        group_names = [group for group, _ in ctx["grouped_recommendations"]]
        assert "polygenic risk" in group_names
        assert "screening discussion" not in group_names
        html = render(full_result, settings)
        assert "<h4>Polygenic risk</h4>" in html
        assert "Screening discussion" not in html

    def test_guideline_items_absent_from_pgx_card(self, full_result, settings):
        from gene_analyser.report import render_card

        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        card_html = render_card(full_result, settings)
        for forbidden in (
            "Bowel cancer screening",
            "Breast cancer screening",
            "Cervical screening",
            "Cardiovascular disease risk assessment",
            "Type 2 diabetes risk assessment",
        ):
            assert forbidden not in card_html

    def test_build_context_partition_invariants(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        ctx = build_context(full_result, settings)
        grouped_total = sum(len(items) for _, items in ctx["grouped_recommendations"])
        extra_profile_items = len([r for r in ctx["medication_actions"] if r not in ctx["worth_acting_on"]])
        typical = len(ctx["typical_pgx_recs"])
        unusable = len(ctx["unusable_pgx_genes"])
        notes = len(ctx["no_action_notes"])
        gaps = len(ctx["pgx_gaps"])
        assert (
            len(ctx["worth_acting_on"])
            + grouped_total
            + extra_profile_items
            + typical
            + unusable
            + notes
            + gaps
            == len(ctx["genetic_recommendations"])
        )
        assert len(ctx["genetic_recommendations"]) + len(ctx["guideline_recommendations"]) == len(ctx["recommendations"])

    def test_no_external_requests_with_profile_set(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        _assert_no_external_requests(html)

    def test_no_profile_renders_no_guideline_section(self, full_result, settings):
        full_result.profile = None
        html = render(full_result, settings)
        assert "Screening that applies to your age and sex" not in html
        assert 'class="guideline-box"' not in html
        ctx = build_context(full_result, settings)
        assert ctx["guideline_recommendations"] == []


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
        assert "Maternal line (mtDNA): <strong>H2a2a1</strong>, from 12 mitochondrial site(s)." in ancestry_inner
        assert "Haplogrep quality" not in html
        assert "0.9124" not in html
        assert "Paternal line (Y): <strong>R1b1a1b</strong> — from 12 Y site(s)." in ancestry_inner
        assert "Called with Haplogrep 3.3.2 (phylotree-rcrs@17.2) and yhaplo 2.1.18." in ancestry_inner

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
        assert "Maternal line (mtDNA): not determined — no mitochondrial variants observed" in html
        assert "Paternal line (Y): not determined — input export was GRCh38; yhaplo requires GRCh37" in html

    def test_haplogroups_none_does_not_render_block(self, full_result, settings):
        full_result.haplogroups = None
        html = render(full_result, settings)
        assert "Haplogroups — for interest only" not in html
        assert "Haplogroups" not in html

    def test_private_mutation_count_renders_beside_haplogroup(self, full_result, settings):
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

    def test_private_mutation_count_absent_when_unavailable(self, full_result, settings):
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
            mt_haplogroup="H1", mt_private_mutations=12,
            mt_private_nonsynonymous=5, mt_qc_status="noisy",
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
        acting = html[html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")]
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
            self._mt_finding(rsid="rsN1", chrom="1", pos=100, ref="A", alt="G", genotype="1/1", zygosity="homozygous_alt", gene="NUCG"),
        ]
        full_result.haplogroups = HaplogroupResult(mt_haplogroup="H1")
        ctx = build_context(full_result, settings)
        mt_recs = [r for r in ctx["genetic_recommendations"] if r.finding_ref == "rsMT1"]
        nuclear_recs = [r for r in ctx["genetic_recommendations"] if r.finding_ref == "rsN1"]
        assert mt_recs and nuclear_recs
        assert all(self.UNAVAILABLE in r.caveats for r in mt_recs)
        assert all(self.UNAVAILABLE not in r.caveats for r in nuclear_recs)
        assert ctx["mt_qc_unavailable"] is True
        for html in (render(full_result, settings), render_markdown(full_result, settings)):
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
            mt_haplogroup="H1", mt_private_mutations=1,
            mt_private_nonsynonymous=0, mt_qc_status="ok",
        )
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert self.UNAVAILABLE not in html
        assert self.UNAVAILABLE not in md

class TestBriefingAndDrugIndex:
    def test_briefing_names_called_pgx_and_uncallable_gaps(self, full_result, settings):
        ctx = build_context(full_result, settings)
        text = " ".join(ctx["briefing"])
        assert "CYP2C19" in text
        assert "Intermediate Metabolizer" in text
        assert "could not call" not in text
        assert "untested, not as normal" not in text

    def test_uncallable_pgx_is_a_gap_not_a_discuss_card(self, full_result, settings):
        ctx = build_context(full_result, settings)
        gap_genes = {r.gene for r in ctx["pgx_gaps"]}
        discuss_genes = {r.gene for r in ctx["discuss_actions"]}
        assert "CYP2D6" in gap_genes
        assert "CYP2D6" not in discuss_genes
        assert ctx["pgx_gaps"]
        assert all(r not in ctx["worth_acting_on"] for r in ctx["pgx_gaps"])
        assert all(r not in ctx["other_actions"] for r in ctx["pgx_gaps"])
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            assert "This chip could not read" not in text
            acting = text[text.index(look) : text.index(worth)]
            assert "CYP2D6" not in acting
            assert "CYP2D6 could not be genotyped" not in acting
            meds = text[text.index("Medicines") :]
            assert "CYP2D6" in meds

    def test_drug_index_inverts_genes_to_drugs(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        ctx = build_context(full_result, settings)
        by_drug = {row["drug"]: row for row in ctx["drug_index"]}
        assert by_drug["clopidogrel"]["gene"] == "CYP2C19"
        assert by_drug["clopidogrel"]["status"] == "called"
        assert by_drug["clopidogrel"]["current"] is True
        assert by_drug["codeine"]["status"] == "untested"
        assert by_drug["codeine"]["current"] is False
        html = render(full_result, settings)
        assert "Look up a drug" in html
        assert "taking now" in html
        assert "codeine" in html

    def test_unreported_pgx_phenotype_is_not_called_atypical(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="VKORC1",
                diplotype="rs9923231 C/C",
                phenotype="an unreported phenotype",
                drugs=["warfarin"],
            ),
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                drugs=["citalopram"],
                cpic_level_a_drugs=["citalopram"],
            ),
        ]
        text = " ".join(build_context(full_result, settings)["briefing"])
        assert "CYP2C19" in text
        assert "Poor Metabolizer" in text
        assert "VKORC1" not in text
        assert "unreported" not in text

    def test_prs_explainer_and_row_meaning_render(self, full_result, settings):
        ctx = build_context(full_result, settings)
        assert ctx["prs_explainer"]
        assert "not a test for a disease" in " ".join(ctx["prs_explainer"])
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        assert "A polygenic score adds up many small genetic effects" in html
        assert "A polygenic score adds up many small genetic effects" in markdown
        breast = ctx["prs_meaning"]["PGS000004"]
        assert "rank, not a diagnosis" in breast or "unmatched" in breast
        assert breast in html
        assert breast in markdown

    def test_prs_explainer_adds_wgs_sentence_only_for_wgs(self, full_result, settings):
        from gene_analyser.report import prs_explainer_lines
        from gene_analyser.source_words import source_words

        extra = (
            "Scoring positions not listed in the file were counted as matching "
            "the reference"
        )
        wgs = prs_explainer_lines(source_words(SourceKind.WGS), SourceKind.WGS)
        assert extra in " ".join(wgs)
        for kind in (SourceKind.ARRAY, SourceKind.EXOME, SourceKind.VCF):
            lines = prs_explainer_lines(source_words(kind), kind)
            assert extra not in " ".join(lines)
        assert extra not in " ".join(prs_explainer_lines())

        full_result.provenance.source_kind = SourceKind.WGS
        ctx = build_context(full_result, settings)
        assert extra in " ".join(ctx["prs_explainer"])

    def test_briefing_is_identical_in_both_formats(self, full_result, settings):
        ctx = build_context(full_result, settings)
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for sentence in ctx["briefing"]:
            assert sentence in html
            assert sentence in markdown

    def test_drug_index_search_filter_markup_and_placement(self, full_result, settings):
        html = render(full_result, settings)
        assert '<section id="drug-index">' in html
        assert 'id="drug-index-filter"' in html
        assert 'type="search"' in html
        assert "<script>" in html or "<script " in html
        assert "<script src" not in html.lower()

        # Input sits after "Look up a drug" and before the first drug index table
        h3_idx = html.index("<h3>Look up a drug</h3>")
        filter_idx = html.index('id="drug-index-filter"')
        table_idx = html.index("<table", filter_idx)
        assert h3_idx < filter_idx < table_idx

        # Invariant #185: "Look into this" still appears before "Look up a drug"
        assert html.index("<h2>Look into this</h2>") < h3_idx

    def test_drug_index_rows_contain_searchable_drug_and_gene_text(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        section = html[html.index('<section id="drug-index">') : html.index("</section>", html.index('<section id="drug-index">'))]
        assert "clopidogrel" in section
        assert "CYP2C19" in section
        assert "codeine" in section
        assert "CYP2D6" in section

    def test_drug_index_search_absent_from_markdown(self, full_result, settings):
        markdown = render_markdown(full_result, settings)
        assert "Look up a drug" in markdown
        assert not any(
            line == "## Look up a drug" for line in markdown.splitlines()
            if re.match(r"^## (?!#)", line)
        )
        assert "<script" not in markdown
        assert "drug-index-filter" not in markdown
        assert 'type="search"' not in markdown


class TestBriefingPgxDenominator:
    """Chunk 15 / #241: the In brief pharmacogenomic line carries a denominator."""

    def test_no_notable_line_carries_denominator_and_untested_count(self):
        callable_pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["citalopram"],
            )
        ]
        tagged_pgx = [
            PgxFinding(gene="MT-RNR1", tagged=True),
            PgxFinding(gene="HLA-B*57:01", tagged=True),
        ]
        uncallable_pgx = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason="Not callable from array data",
            )
            for i in range(1, 20)
        ]
        sentences = report_module.briefing_sentences(
            callable_pgx=callable_pgx,
            uncallable_pgx=uncallable_pgx,
            tagged_pgx=tagged_pgx,
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text = " ".join(sentences)
        assert "1 of 22 medicine genes could be read" in text
        assert "none of those had a non-typical result" in text
        assert "The other 19 could not be read from this input and count as untested." in text
        assert "CYP2C19" not in text
        assert "MT-RNR1" not in text
        assert "citalopram" not in text
        assert "GENE01" not in text
        assert "|" not in text
        assert "<table" not in text

    def test_notable_line_keeps_gene_and_gains_clause(self):
        callable_pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                cpic_level_a_drugs=["citalopram"],
                drugs=["citalopram"],
            )
        ]
        tagged_pgx = [
            PgxFinding(gene="MT-RNR1", tagged=True),
            PgxFinding(gene="HLA-B*57:01", tagged=True),
        ]
        uncallable_pgx = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason="Not callable from array data",
            )
            for i in range(1, 20)
        ]
        sentences = report_module.briefing_sentences(
            callable_pgx=callable_pgx,
            uncallable_pgx=uncallable_pgx,
            tagged_pgx=tagged_pgx,
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text = " ".join(sentences)
        assert "1 of 22 medicine genes could be read" in text
        assert "CYP2C19" in text
        assert "Poor Metabolizer" in text
        assert "is not the typical metaboliser result" in text
        assert "Show a prescriber" in text
        assert "The other 19 could not be read" in text

    def test_no_pgx_stage_sentence_unchanged(self):
        sentences = report_module.briefing_sentences(
            callable_pgx=[],
            uncallable_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=False,
        )
        assert sentences == [
            "The pharmacogenomic stage did not run, so there is no drug-gene result in this report."
        ]
        assert "medicine genes could be read" not in " ".join(sentences)

    def test_all_genes_read_keeps_old_sentence(self):
        sentences_typical = report_module.briefing_sentences(
            callable_pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*1",
                    phenotype="Normal Metabolizer",
                    drugs=["citalopram"],
                )
            ],
            uncallable_pgx=[],
            tagged_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text_typical = " ".join(sentences_typical)
        assert "of 1 medicine" not in text_typical
        assert (
            "Of the pharmacogenomic genes this chip could read, none had a non-typical metaboliser result."
            in text_typical
        )

        sentences_notable = report_module.briefing_sentences(
            callable_pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*2/*2",
                    phenotype="Poor Metabolizer",
                    cpic_level_a_drugs=["citalopram"],
                    drugs=["citalopram"],
                )
            ],
            uncallable_pgx=[],
            tagged_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text_notable = " ".join(sentences_notable)
        assert "of 1 medicine" not in text_notable
        assert "Of the genes this chip could read," in text_notable

    def test_denominator_reaches_rendered_report(self, full_result, settings):
        ctx = build_context(full_result, settings)
        assert re.search(r"\d+ of \d+ medicine genes could be read", " ".join(ctx["briefing"]))


class TestGenotypeCardsPlacement:
    def test_cards_render_after_look_into_this_and_outside_rest_of_report(self, full_result, settings):
        full_result.panel = [_story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])]
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)

        assert "<h2>Look into this</h2>" in html
        assert '<details class="report-section" id="chapter-nutrition"' in html
        assert '<details class="report-section" id="appendix"' in html

        nutrition_start = html.index('<details class="report-section" id="chapter-nutrition"')
        nutrition_end = html.index("</details>", nutrition_start)
        nutrition_inner = html[nutrition_start:nutrition_end]
        assert 'class="snp-card"' in nutrition_inner
        assert "Story SNP" in nutrition_inner

        look_into_this_idx = html.index("<h2>Look into this</h2>")
        appendix_idx = html.index('<details class="report-section" id="appendix"')
        assert look_into_this_idx < nutrition_start < appendix_idx

        assert "Look into this" in md
        assert "Your genotypes" not in [
            line[3:] for line in md.splitlines() if re.match(r"^## (?!#)", line)
        ]
        assert "Worth knowing" in md
        assert "<summary>Data quality</summary>" in md
        assert "## Nutrition" in md

        look = md.index("Look into this")
        worth = md.index("## Worth knowing")
        nutrition = md.index("## Nutrition")
        assert look < worth < nutrition
        assert "### GENE" not in md[look:worth]
        assert "### GENE" in md[nutrition:]
        assert nutrition < md.index("<summary>Data quality</summary>")


class TestDisplayLanes:
    """Issue #147: typical results are data, not a next step."""

    def test_cards_lead_with_everyday_meaning(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            acting = text[text.index(look) : text.index(worth)]
            assert "somewhat more slowly" in acting
            assert "how you feel today" in acting
            assert "not a diagnosis" in acting.lower()
            assert "Clopidogrel" in acting or "clopidogrel" in acting
            assert "Details" in acting
            assert "Sources:" in acting
            assert acting.index("somewhat more slowly") < acting.index("CYP2C19:")
        recs = build_context(full_result, settings)["worth_acting_on"]
        titles = [r.title for r in recs]
        headlines = [r.headline for r in recs]
        assert any("BRCA1" in t for t in titles)
        assert all("rs80357906" not in t for t in titles)
        assert any("breast" in h.lower() or "BRCA1" in h for h in headlines)

    def test_hfe_het_is_in_worth_acting_on_by_measured_call(self, full_result, settings):
        """Issue #228: the category outranks the gene lists, so the quiet HFE
        heterozygous carrier leads with the measured-call source, never ACMG."""
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        ctx = build_context(full_result, settings)
        acting_sources = [r.actionability_source for r in ctx["worth_acting_on"]]
        assert all("ACMG" not in s for s in acting_sources)
        hfe_recs = [r for r in ctx["worth_acting_on"] if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].actionability_source == "measured pathogenic call"

    def test_hfe_homozygous_alt_is_in_worth_acting_on_by_measured_call(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="1/1",
                zygosity="homozygous_alt",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        ctx = build_context(full_result, settings)
        hfe_recs = [r for r in ctx["worth_acting_on"] if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].actionability_source == "measured pathogenic call"

    def test_briefing_uses_real_ordinals(self, full_result, settings):
        full_result.prs[0].ancestry_used = "EUR"
        ctx = build_context(full_result, settings)
        text = " ".join(ctx["briefing"])
        assert "92nd" not in text
        assert "outer tenth" not in text
        meaning = ctx["prs_meaning"]["PGS000004"]
        assert "92" in meaning
        # Score recommendation rationale uses real ordinal formatting
        recs = [r for r in ctx["recommendations"] if r.finding_ref == "PGS000004"]
        assert recs
        assert "92nd" in recs[0].title or "92nd" in recs[0].rationale
        assert "92th" not in recs[0].title and "92th" not in recs[0].rationale

    def test_no_action_qc_is_not_worth_acting_on(self, full_result, settings):
        ctx = build_context(full_result, settings)
        titles = [r.title for r in ctx["worth_acting_on"]]
        note_titles = [r.title for r in ctx["no_action_notes"]]
        assert any("did not label its genome map" in t for t in note_titles)
        assert all("did not label its genome map" not in t for t in titles)
        html = render(full_result, settings)
        acting = html[html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")]
        assert "did not label its genome map" not in acting
        assert "not a finding" in html
        assert "About this file" in html

    def test_typical_pgx_is_demoted_from_worth_acting_on(self, full_result, settings):
        full_result.pgx.append(
            PgxFinding(
                gene="ABCG2",
                diplotype="*1/*1",
                phenotype="Normal Function",
                drugs=["rosuvastatin"],
            )
        )
        ctx = build_context(full_result, settings)
        acting_genes = {r.gene for r in ctx["worth_acting_on"]}
        assert "ABCG2" not in acting_genes
        assert "ABCG2" in ctx["typical_pgx_genes"]
        assert "CYP2C19" in acting_genes
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            acting = text[text.index(look) : text.index(worth)]
            assert "ABCG2" not in acting
            assert "called typical" in text
            assert "ABCG2" in text

    def test_unreported_pgx_is_not_worth_acting_on(self, full_result, settings):
        full_result.pgx.append(
            PgxFinding(
                gene="CYP4F2",
                diplotype="*1/*2",
                phenotype="an unreported phenotype",
                drugs=["warfarin"],
            )
        )
        ctx = build_context(full_result, settings)
        acting_genes = {r.gene for r in ctx["worth_acting_on"]}
        assert "CYP4F2" not in acting_genes
        assert "CYP4F2" in ctx["unusable_pgx_genes"]
        html = render(full_result, settings)
        acting = html[html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")]
        assert "CYP4F2" not in acting
        assert "did not produce a usable class" in html

    def test_catalogue_defaults_to_exceptions(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-typical",
                name="Typical lipid tag",
                gene="LPA",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/0",
                interpretation="No copies of the raising allele.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs000",
            ),
            PanelFinding(
                id="rs-common-het",
                name="Common BMI tag",
                gene="FTO",
                category=Category.METABOLISM,
                tier="preliminary",
                genotype="0/1",
                interpretation="One copy of the BMI-raising allele. A small effect.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs002",
            ),
            PanelFinding(
                id="rs-exception",
                name="Factor V Leiden",
                gene="F5",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of factor V Leiden. Associated with higher venous thrombosis risk.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs001",
            ),
        ]
        ctx = build_context(full_result, settings)
        assert ctx["catalogue_checked"] == 3
        assert ctx["catalogue_exceptions"] == 1
        heart = next(s for s in ctx["categories"] if s["key"] == "heart_blood")
        metab = next(s for s in ctx["categories"] if s["key"] == "metabolism")
        assert [f.id for f in heart["panel_exceptions"]] == ["rs-exception"]
        assert [f.id for f in heart["panel_typical"]] == ["rs-typical"]
        assert [f.id for f in metab["panel_typical"]] == ["rs-common-het"]

    def test_catalogue_het_of_common_tag_is_typical(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-cad-het",
                name="9p21 coronary tag",
                gene="CDKN2B-AS1",
                category=Category.HEART_BLOOD,
                tier="preliminary",
                genotype="0/1",
                interpretation="One copy of C, the allele linked to higher coronary artery disease risk.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs003",
            ),
            PanelFinding(
                id="rs-cad-hom",
                name="9p21 coronary tag hom",
                gene="CDKN2B-AS1",
                category=Category.HEART_BLOOD,
                tier="preliminary",
                genotype="1/1",
                interpretation="Two copies of C, the allele linked to higher coronary artery disease risk.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs004",
            ),
        ]
        ctx = build_context(full_result, settings)
        assert ctx["catalogue_exceptions"] == 0
        assert ctx["catalogue_checked"] == 2

    def test_catalogue_uncommon_homref_is_an_exception(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-uncommon-ref",
                name="Inverted common BMI tag",
                gene="TMEM18",
                category=Category.METABOLISM,
                tier="preliminary",
                genotype="0/0",
                interpretation="Two copies of T. C is the common form, so this is the uncommon genotype.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs005",
            ),
            PanelFinding(
                id="rs-usual-hom",
                name="Common BMI homozygote",
                gene="TMEM18",
                category=Category.METABOLISM,
                tier="preliminary",
                genotype="1/1",
                interpretation="Two copies of C. C is the common form here, so this is the usual genotype rather than an unusual one.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs006",
            ),
        ]
        ctx = build_context(full_result, settings)
        assert ctx["catalogue_exceptions"] == 1
        metab = next(s for s in ctx["categories"] if s["key"] == "metabolism")
        assert [f.id for f in metab["panel_exceptions"]] == ["rs-uncommon-ref"]
        assert [f.id for f in metab["panel_typical"]] == ["rs-usual-hom"]

    def test_catalogue_carrier_het_stays_an_exception(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-cftr",
                name="CFTR deltaF508",
                gene="CFTR",
                category=Category.CARRIER_FAMILY,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of deltaF508. Carrier for the most common cystic fibrosis variant.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs007",
            ),
        ]
        ctx = build_context(full_result, settings)
        assert ctx["catalogue_exceptions"] == 1

    def test_all_typical_catalogue_is_not_all_clear(self, full_result, settings):
        full_result.panel = [
            PanelFinding(
                id="rs-typical",
                name="Typical lipid tag",
                gene="LPA",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/0",
                interpretation="No copies of the raising allele.",
                status=PanelStatus.MEASURED,
                citation="test",
                rsid="rs000",
            ),
        ]
        ctx = build_context(full_result, settings)
        assert ctx["catalogue_exceptions"] == 0
        html = render(full_result, settings)
        assert ctx["catalogue_checked"] == 1
        assert "That is not an all-clear — this catalogue does not test every variant." in html

    def test_drug_index_lead_is_a_subset(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        full_result.pgx.append(
            PgxFinding(
                gene="ABCG2",
                diplotype="*1/*1",
                phenotype="Normal Function",
                drugs=["rosuvastatin"],
            )
        )
        ctx = build_context(full_result, settings)
        lead_drugs = {row["drug"] for row in ctx["drug_index_lead"]}
        all_drugs = {row["drug"] for row in ctx["drug_index"]}
        assert lead_drugs <= all_drugs
        assert "clopidogrel" in lead_drugs
        assert "rosuvastatin" in lead_drugs
        assert "codeine" not in lead_drugs
        assert len(ctx["drug_index_lead"]) < len(ctx["drug_index"]) or len(ctx["drug_index"]) <= 3

    def test_lead_count_does_not_treat_gaps_as_advice(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text in (html, markdown):
            assert "matched a curated list of things that can be acted on" not in text
            assert "to mention" in text or "Nothing here is a conversation this week" in text

    def test_uncallable_off_cpic_list_is_a_gap_not_a_card(self, full_result, settings):
        """A gene PharmCAT refused that is not on the CPIC Level A action
        list used to render as a Worth knowing card while Level A refusals
        sat in the compact untested table."""
        full_result.pgx.append(
            PgxFinding(
                gene="FAKEGENE",
                uncallable_reason="PharmCAT returned no call for FAKEGENE.",
                drugs=["quetiapine"],
            )
        )
        ctx = build_context(full_result, settings)
        gap_genes = {r.gene for r in ctx["pgx_gaps"]}
        knowing = [r for _, items in ctx["grouped_recommendations"] for r in items]
        assert "FAKEGENE" in gap_genes
        assert all(r.gene != "FAKEGENE" for r in knowing)
        html = render(full_result, settings)
        wk_start = html.index("<h2>Worth knowing</h2>")
        wk_end = html.index('<details class="report-section"', wk_start + 1)
        knowing_block = html[wk_start:wk_end]
        assert "quetiapine" not in knowing_block.lower()

    def test_withheld_only_prs_skips_the_lead_explainer(self, full_result, settings):
        full_result.prs = [
            PRSFinding(
                pgs_id="PGS000765",
                trait="Poorly covered trait",
                score=0.5,
                percentile=55.0,
                weight_mass_coverage=0.30,
                effective_coverage=0.30,
                variants_total=1000,
                variants_matched=300,
                coverage_tier="unreliable",
            )
        ]
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        lead = "A polygenic score adds up many small genetic effects"
        recs_at = html.index("<h2>Look into this</h2>")
        assert lead not in html[:recs_at]
        recs_md = markdown.index("Look into this")
        assert lead not in markdown[:recs_md]
        assert lead not in markdown
        assert "No polygenic scores met the coverage threshold" in html
        assert "No polygenic scores are reportable" in markdown or "No polygenic scores met" in markdown

    def test_pgx_gaps_are_not_worth_acting_on(self, full_result, settings):
        ctx = build_context(full_result, settings)
        acting_genes = {r.gene for r in ctx["worth_acting_on"]}
        gap_genes = {r.gene for r in ctx["pgx_gaps"]}
        assert "CYP2D6" in gap_genes
        assert "CYP2D6" not in acting_genes
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            acting = text[text.index(look) : text.index(worth)]
            assert "This chip could not read" not in acting
            assert "CYP2D6" not in acting

    def test_discuss_heading_shows_without_current_medications(self, full_result, settings):
        full_result.profile = None
        ctx = build_context(full_result, settings)
        assert ctx["medication_actions"] == []
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        if ctx["discuss_actions"]:
            for text, look, worth in (
                (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
                (markdown, "Look into this", "## Worth knowing"),
            ):
                acting = text[text.index(look) : text.index(worth)]
                assert "To discuss with a prescriber or clinician" in acting

    def test_discuss_and_knowing_are_strongest_evidence_first(
        self, full_result, settings
    ):
        ctx = build_context(full_result, settings)
        discuss_ranks = [GRADE_RANK[r.grade] for r in ctx["discuss_actions"]]
        assert discuss_ranks == sorted(discuss_ranks)
        knowing = [r for _, items in ctx["grouped_recommendations"] for r in items]
        knowing_ranks = [GRADE_RANK[r.grade] for r in knowing]
        assert knowing_ranks == sorted(knowing_ranks)


class TestClinVarPlainNames:
    """Issue #208: plain-language ClinVar condition names and clean significance in reports."""

    def test_plain_significance_helper(self):
        assert (
            plain_significance("Pathogenic/Pathogenic,_low_penetrance|risk_factor")
            == "Pathogenic/Pathogenic, low penetrance"
        )
        assert "|" not in plain_significance("Pathogenic/Pathogenic,_low_penetrance|risk_factor")
        assert (
            plain_significance("Pathogenic/Likely_pathogenic")
            == "Pathogenic/Likely pathogenic"
        )
        assert plain_significance(None) == "—"
        assert plain_significance("") == "—"
        assert plain_significance("   ") == "—"

    def test_plain_condition_helper(self):
        finding = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic",
            review_stars=3,
            conditions=[
                "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2",
                "Hereditary hemochromatosis",
            ],
        )
        # Catalogue name wins over condition list
        names = {"rs1800562": "Haemochromatosis C282Y"}
        assert plain_condition(finding, names) == "Haemochromatosis C282Y"

        # No name falls back to first condition with underscores/pipes cleaned
        finding_raw = ClinicalFinding(
            rsid="rs123456",
            chrom="1",
            pos=1000,
            ref="C",
            alt="T",
            genotype="0/1",
            zygosity="heterozygous",
            gene="GENE1",
            clinical_significance="Pathogenic",
            review_stars=2,
            conditions=["Foo_bar|Baz_qux", "Second condition"],
        )
        assert plain_condition(finding_raw, {}) == "Foo bar Baz qux"

        # No conditions and no name returns "—"
        finding_empty = ClinicalFinding(
            rsid="rs789",
            chrom="1",
            pos=2000,
            ref="A",
            alt="G",
            genotype="0/1",
            zygosity="heterozygous",
            gene="GENE2",
            clinical_significance="Pathogenic",
            review_stars=2,
            conditions=[],
        )
        assert plain_condition(finding_empty, {}) == "—"

    def test_html_render_catalogue_name_wins(self, provenance, settings):
        hfe_clinical = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic/Pathogenic,_low_penetrance|risk_factor",
            review_stars=3,
            conditions=[
                "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2",
                "Hereditary hemochromatosis",
            ],
            origin=GenotypeOrigin.MEASURED,
        )
        hfe_panel = PanelFinding(
            id="rs1800562",
            rsid="rs1800562",
            name="Haemochromatosis C282Y",
            gene="HFE",
            category=Category.CARRIER_FAMILY,
            tier="supported",
            genotype="0/1",
            interpretation="One copy of C282Y.",
            status=PanelStatus.MEASURED,
            citation="ClinVar",
        )
        result = AnalysisResult(
            provenance=provenance,
            clinical=[hfe_clinical],
            panel=[hfe_panel],
        )
        html = render(result, settings)
        assert "Haemochromatosis C282Y" in html
        assert "TRANSFERRIN SERUM LEVEL" not in html
        assert "Pathogenic/Pathogenic, low penetrance" in html
        assert "One copy of C282Y." in html

        table_start = html.index("Directly genotyped") if "Directly genotyped" in html else html.index("<table>")
        table_html = html[table_start : html.index("</table>", table_start)]
        assert "|risk_factor" not in table_html
        assert "<td>Pathogenic/Pathogenic, low penetrance</td>" in table_html
        assert "<td>Haemochromatosis C282Y</td>" in table_html

    def test_html_render_no_catalogue_row(self, provenance, settings):
        hfe_clinical = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic/Pathogenic,_low_penetrance|risk_factor",
            review_stars=3,
            conditions=[
                "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2",
                "Hereditary hemochromatosis",
            ],
            origin=GenotypeOrigin.MEASURED,
        )
        result = AnalysisResult(
            provenance=provenance,
            clinical=[hfe_clinical],
            panel=[],
        )
        html = render(result, settings)
        assert "Hereditary hemochromatosis" in html
        assert "Pathogenic/Pathogenic, low penetrance" in html

        table_start = html.index("Directly genotyped") if "Directly genotyped" in html else html.index("<table>")
        table_html = html[table_start : html.index("</table>", table_start)]
        assert "|risk_factor" not in table_html
        assert "<td>Pathogenic/Pathogenic, low penetrance</td>" in table_html
        assert "<td>Hereditary hemochromatosis</td>" in table_html
        assert "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2, Hereditary hemochromatosis" not in table_html


class TestPlainRead:
    """Cold-read: a non-specialist sees the finding first, not the pipeline."""

    def test_short_gap_reason_collapses_pipeline_jargon(self):
        pharmcat = (
            "PharmCAT returned no call for ABCG2 from this input. The positions "
            "defining its alleles were not all covered by the array, so no "
            "diplotype can be reported. This is an absence of evidence, not "
            "evidence of a normal result."
        )
        assert short_gap_reason(pharmcat) == "Not enough of this gene was on the chip"
        cyp = (
            "CYP2D6 activity depends on gene deletions, duplications and CYP2D7 "
            "hybrid alleles. Copy number is not measurable from a genotyping array."
        )
        assert short_gap_reason(cyp) == "Needs a dedicated gene test, not this chip"
        hla = "HLA typing requires resolution of a highly polymorphic region that array genotyping does not cover at allele level."
        assert short_gap_reason(hla) == "Needs specialised HLA typing"
        assert short_gap_reason("") == "—"
        assert short_gap_reason(None) == "—"

    def test_lead_does_not_open_with_gap_count_or_grade_table(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            lead = text[text.index(look) : text.index(worth)]
            assert "drug-gene tests this chip could not run" not in lead
            assert "Guideline-sourced screening items are counted" not in lead
            assert "<th>Grade</th>" not in lead
            assert "| Grade | Meaning |" not in lead

    def test_uncallable_table_uses_short_why(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "pgx": [
                    *full_result.pgx,
                    PgxFinding(
                        gene="ABCG2",
                        uncallable_reason=(
                            "PharmCAT returned no call for ABCG2 from this input. The "
                            "positions defining its alleles were not all covered by the "
                            "array, so no diplotype can be reported. This is an absence "
                            "of evidence, not evidence of a normal result."
                        ),
                        drugs=["allopurinol"],
                    ),
                ]
            }
        )
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        rest = html[html.index("Untested genes") :]
        table_end = rest.index("</table>")
        why_table = rest[:table_end]
        assert "Not enough of this gene was on the chip" in why_table
        assert "PharmCAT returned no call" not in why_table
        assert "no diplotype can be reported" not in why_table
        md_gaps = markdown[markdown.index("### Untested genes") :]
        md_table = md_gaps.split("<details>")[0] if "<details>" in md_gaps else md_gaps.split("\n## ")[0]
        assert "Not enough of this gene was on the chip" in md_table
        assert "PharmCAT returned no call" not in md_table

    def test_appendix_fold(self, full_result, settings):
        html = render(full_result, settings)
        assert '<details class="report-section" id="appendix"' in html
        assert '<details class="report-section" id="appendix" open' not in html
        appendix_start = html.index('<details class="report-section" id="appendix"')
        pos = appendix_start + 1
        depth = 1
        close = None
        while True:
            open_at = html.find("<details", pos)
            close_at = html.find("</details>", pos)
            if close_at == -1:
                break
            if open_at != -1 and open_at < close_at:
                depth += 1
                pos = open_at + 8
            else:
                depth -= 1
                if depth == 0:
                    close = close_at
                    break
                pos = close_at + 10
        assert close is not None
        inner = html[appendix_start:close]
        assert "Look up a drug" in inner
        assert "Data quality" in inner
        footer = html[close:]
        assert "<footer>" in footer
        assert "<h3>Look up a drug</h3>" not in footer
        assert "<h3>Data quality</h3>" not in footer

    def test_imputation_skipped_is_plain_language(self, full_result, settings):
        result = full_result.model_copy(update={"imputation_status": "skipped"})
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        for text in (html, markdown):
            assert "imputed clinical tier" not in text
            assert "Only the variants the chip measured were used" in text
            assert "filled-in genotypes from neighbouring DNA" not in text

    def test_prs_explainer_is_not_on_the_lead(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        lead = "A polygenic score adds up many small genetic effects"
        assert html.index("<h2>Look into this</h2>") < html.index(lead)
        assert markdown.index("Look into this") < markdown.index(lead)
        assert lead in html[html.index('id="appendix"') :]
        assert "Just a number" not in markdown
        how = markdown[markdown.index("<summary>How this report was made</summary>"):]
        assert lead in how

    def test_genotype_cards_open_behind_a_summary(self, full_result, settings):
        full_result.panel = [_story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])]
        html = render(full_result, settings)
        assert 'id="chapter-nutrition"' in html
        section = html[html.index('id="chapter-nutrition"') :]
        inner = section[: section.index("</details>")]
        assert "<summary>" in inner
        assert inner.index("<summary>") < inner.index("Story SNP")
        assert html.index("<h2>Look into this</h2>") < html.index('id="chapter-nutrition"')
        assert html.index('id="chapter-nutrition"') < html.index('id="appendix"')

    def test_quiet_carrier_rationale_does_not_leak_raw_clnsig(self, settings):
        finding = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic/Pathogenic,_low_penetrance|risk_factor",
            review_stars=2,
            origin=GenotypeOrigin.MEASURED,
        )
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="23andMe"),
            clinical=[finding],
        )
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        for text in (html, markdown):
            assert "|risk_factor" not in text
            assert "_low_penetrance" not in text
            assert "Pathogenic/Pathogenic, low penetrance" in text
            assert "This chip called rs1800562 as one copy" in text


def _off_list_finding(**overrides):
    """A measured, 2-star, heterozygous Pathogenic call in a gene on no
    curated list — the issue #228 fixture. ZZZ9 is on neither CPIC Level A,
    ACMG SF, nor the catalogue carrier list, and it is not one of the quiet
    carrier genes."""
    data = dict(
        rsid="rs2280001",
        chrom="22",
        pos=22_000_000,
        ref="A",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        gene="ZZZ9",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["A rare named condition"],
        clinvar_variation_id="VCV000002280",
        origin=GenotypeOrigin.MEASURED,
    )
    data.update(overrides)
    return ClinicalFinding(**data)


class TestMeasuredClinicalOffList:
    """Issue #228: the recommendation category outranks the gene lists.

    A measured, 2+ star, non-artefact P/LP call in a gene absent from every
    curated list must lead the report, reach the briefing and the GP card —
    not fold into 'The rest of the data' behind items whose action is only a
    conversation. Grades, copy, and section structure do not move.
    """

    @pytest.fixture
    def off_list_ctx(self, full_result, settings):
        full_result.clinical = [_off_list_finding()]
        ctx = build_context(full_result, settings)
        confirm = [
            r for r in ctx["worth_acting_on"]
            if r.gene == "ZZZ9" and r.category is RecCategory.CONFIRMATORY
        ]
        assert len(confirm) == 1
        return ctx, confirm[0]

    def test_off_list_confirmatory_is_actionable_via_measured_call(
        self, off_list_ctx
    ):
        ctx, confirm = off_list_ctx
        assert confirm.actionability is Actionability.ACTIONABLE
        assert confirm.actionability_source == "measured pathogenic call"

    def test_off_list_confirmatory_is_not_in_the_grouped_remainder(
        self, off_list_ctx
    ):
        ctx, confirm = off_list_ctx
        grouped = [
            r
            for _group, items in ctx["grouped_recommendations"]
            for r in items
        ]
        assert confirm not in grouped

    def test_off_list_confirmatory_reaches_discuss_and_gp_handoff(
        self, off_list_ctx
    ):
        ctx, confirm = off_list_ctx
        assert confirm in ctx["discuss_actions"]
        assert confirm in ctx["gp_handoff"]

    def test_off_list_confirmatory_renders_in_look_into_this(
        self, full_result, settings, off_list_ctx
    ):
        _ctx, confirm = off_list_ctx
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        assert (
            html.index("<h2>Look into this</h2>")
            < html.index(confirm.headline)
            < html.index("<h2>Worth knowing</h2>")
        )
        assert (
            markdown.index("## Look into this")
            < markdown.index(confirm.headline)
        )
        assert "On: measured pathogenic call" in html
        assert "ACMG" not in confirm.actionability_source
        assert "catalogue carrier list" not in confirm.actionability_source

    def test_off_list_confirmatory_briefing_counts_it(self, off_list_ctx):
        ctx, _confirm = off_list_ctx
        text = " ".join(ctx["briefing"])
        assert "1 finding would need a real laboratory test" in text

    def test_off_list_confirmatory_reaches_the_gp_card(
        self, full_result, settings, off_list_ctx
    ):
        _ctx, confirm = off_list_ctx
        html = render_gp_card(full_result, settings)
        assert confirm.headline in html

    def test_artifact_off_list_call_produces_no_confirmatory_path(
        self, full_result, settings
    ):
        """Same fixture with `artifact_reason` set: the no-action QC note
        path only — no lead card, no briefing sentence, no GP handoff."""
        full_result.clinical = [
            _off_list_finding(
                artifact_reason="homozygote for a variant too rare to have them",
                genotype="1/1",
                zygosity="homozygous_alt",
            )
        ]
        ctx = build_context(full_result, settings)
        assert not any(r.gene == "ZZZ9" for r in ctx["worth_acting_on"])
        text = " ".join(ctx["briefing"])
        assert "would need a real laboratory test" not in text
        assert ctx["gp_handoff"] == []
        html = render_gp_card(full_result, settings)
        assert "ZZZ9" not in html


# --- Issue #230: clinical plausibility in the report -----------------------


def _plausibility_finding(gene, rsid, condition, **overrides):
    """A measured, non-artefact, 2-star heterozygous call in a gene on no
    curated list — the same shape as _off_list_finding, parameterised so a
    test can vary the recorded population frequency."""
    data = dict(
        rsid=rsid,
        chrom="22",
        pos=22_000_000,
        ref="A",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        gene=gene,
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=[condition],
        origin=GenotypeOrigin.MEASURED,
    )
    data.update(overrides)
    return ClinicalFinding(**data)


GNOMAD_CAVEAT = (
    "No population frequency is recorded for this variant in ExAC, "
    "1000 Genomes, ESP or gnomAD, so it was not possible to check "
    "whether a homozygous call is plausible."
)
LEGACY_CAVEAT = (
    "No population frequency is recorded for this variant in ExAC, "
    "1000 Genomes or ESP, so it was not possible to check whether a "
    "homozygous call is plausible."
)
RARE_CALIBRATION = (
    "At this frequency (about 1 in 50,000 people carry it) a misread is more "
    "likely than a real carrier call; a confirmatory test settles it either way."
)


@pytest.fixture
def plausibility_result(provenance) -> AnalysisResult:
    """Two measured het 2-star findings: one common (2e-2), one rare (1e-5),
    plus one with no recorded frequency. Listed rare-first, and named so the
    rare one sorts first on title alone — the ordering tests must fail if the
    plausibility component is removed from `_evidence_sort_key`."""
    return AnalysisResult(
        provenance=provenance,
        clinical=[
            _plausibility_finding(
                "AAA1", "rs2300001", "Aaa syndrome",
                pos=22_000_001,
                population_af=1e-5,
                population_af_source="gnomAD v4.1 exomes",
            ),
            _plausibility_finding(
                "BBB2", "rs2300002", "Bbb syndrome",
                pos=22_000_002,
                population_af=2e-2,
                population_af_source="ClinVar AF_EXAC",
            ),
            _plausibility_finding(
                "CCC3", "rs2300003", "Ccc syndrome", pos=22_000_003,
            ),
        ],
    )


class TestClinicalPlausibility:
    """Issue #230: show the plausibility the pipeline already knows."""

    def test_common_before_rare_in_look_into_this(self, plausibility_result, settings):
        html = render(plausibility_result, settings)
        acting = html[html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")]
        assert acting.index("Bbb syndrome") < acting.index("Aaa syndrome")
        md = render_markdown(plausibility_result, settings)
        m_acting = md[md.index("## Look into this") : md.index("## Worth knowing")]
        assert m_acting.index("Bbb syndrome") < m_acting.index("Aaa syndrome")

    def test_common_before_rare_in_context_ordering(self, plausibility_result, settings):
        ctx = build_context(plausibility_result, settings)
        confirm = [
            r for r in ctx["discuss_actions"] if r.category is RecCategory.CONFIRMATORY
        ]
        refs = [r.finding_ref for r in confirm]
        assert refs == ["rs2300002", "rs2300001", "rs2300003"]

    def test_grade_still_outranks_plausibility(self, plausibility_result, settings):
        # A 1-star (PRELIMINARY) common call still sorts behind every
        # SUPPORTED finding, however rare they are.
        finding = _plausibility_finding(
            "DDD4", "rs2300004", "Ddd syndrome",
            pos=22_000_004,
            review_stars=1,
            population_af=2e-2,
        )
        result = plausibility_result.model_copy(
            update={"clinical": [*plausibility_result.clinical, finding]}
        )
        ctx = build_context(result, settings)
        confirm = [
            r for r in ctx["discuss_actions"] if r.category is RecCategory.CONFIRMATORY
        ]
        refs = [r.finding_ref for r in confirm]
        assert refs == ["rs2300002", "rs2300001", "rs2300003", "rs2300004"]

    def test_frequency_column_with_source_in_html_and_markdown(
        self, plausibility_result, settings
    ):
        html = render(plausibility_result, settings)
        md = render_markdown(plausibility_result, settings)
        for text in (html, md):
            assert "Population frequency" in text
            assert "0.02 (ClinVar AF" in text
            assert "1e-05 (gnomAD v4.1 exomes)" in text
        # md_escape renders the underscore source literally for Markdown
        assert "0.02 (ClinVar AF\\_EXAC)" in md
        assert "0.02 (ClinVar AF_EXAC)" in html

    def test_unrecorded_frequency_names_the_legacy_surveys(
        self, plausibility_result, settings
    ):
        html = render(plausibility_result, settings)
        md = render_markdown(plausibility_result, settings)
        for text in (html, md):
            assert "not recorded (ExAC, 1000 Genomes and ESP consulted)" in text

    def test_frequency_display_distinguishes_gnomad_consulted(self):
        from gene_analyser.report import population_frequency_text

        legacy = _plausibility_finding(
            "EEE5", "rs2300005", "Eee syndrome", frequency_caveat=LEGACY_CAVEAT
        )
        gnomad = _plausibility_finding(
            "FFF6", "rs2300006", "Fff syndrome", frequency_caveat=GNOMAD_CAVEAT
        )
        bare = _plausibility_finding("GGG7", "rs2300007", "Ggg syndrome")
        sourced = _plausibility_finding(
            "HHH8", "rs2300008", "Hhh syndrome",
            population_af=3.5e-3, population_af_source="ClinVar AF_TGP",
        )
        unsourced = _plausibility_finding(
            "III9", "rs2300009", "Iii syndrome",
            population_af=3.5e-3, population_af_source=None,
        )
        assert population_frequency_text(legacy) == (
            "not recorded (ExAC, 1000 Genomes and ESP consulted)"
        )
        assert population_frequency_text(gnomad) == (
            "not recorded (ExAC, 1000 Genomes, ESP and gnomAD consulted)"
        )
        assert population_frequency_text(bare) == (
            "not recorded (ExAC, 1000 Genomes and ESP consulted)"
        )
        assert population_frequency_text(sourced) == "0.0035 (ClinVar AF_TGP)"
        assert population_frequency_text(unsourced) == "0.0035 (source not recorded)"

    def test_only_the_rare_row_carries_the_calibration_sentence(
        self, plausibility_result, settings
    ):
        html = render(plausibility_result, settings)
        table_start = html.index("<h3>Directly genotyped</h3>")
        table = html[table_start : html.index("</table>", table_start)]
        rows = table.split("<tr>")
        rare_rows = [r for r in rows if "rs2300001" in r]
        common_rows = [r for r in rows if "rs2300002" in r]
        assert rare_rows and common_rows
        assert RARE_CALIBRATION in rare_rows[0]
        assert all(RARE_CALIBRATION not in r for r in common_rows)
        md = render_markdown(plausibility_result, settings)
        md_table_start = md.index("### Directly genotyped")
        end = md.find("\n## ", md_table_start)
        md_table = md[md_table_start:] if end == -1 else md[md_table_start:end]
        assert RARE_CALIBRATION in md_table
        assert md_table.count(RARE_CALIBRATION) == 1

    def test_imputed_table_shows_frequency_but_never_the_measured_warning(
        self, full_result, settings
    ):
        imputed = ClinicalFinding(
            chrom="2", pos=5000, ref="C", alt="T", rsid="rs999999",
            genotype="0/1", zygosity="heterozygous", gene="MYGENE",
            clinical_significance="Likely_pathogenic", review_stars=2,
            origin=GenotypeOrigin.IMPUTED, dr2=0.88,
            population_af=1e-5, population_af_source="gnomAD v4.1 exomes",
        )
        full_result.clinical = [imputed]
        html = render(full_result, settings)
        start = html.index("<h3>Imputed — lower confidence</h3>")
        fragment = html[start : html.index("</table>", start)]
        assert "Population frequency" in fragment
        assert "1e-05 (gnomAD v4.1 exomes)" in fragment
        assert RARE_CALIBRATION not in fragment
        md = render_markdown(full_result, settings)
        md_start = md.index("### Imputed")
        end = md.find("\n## ", md_start)
        md_fragment = md[md_start:] if end == -1 else md[md_start:end]
        assert "1e-05 (gnomAD v4.1 exomes)" in md_fragment
        assert RARE_CALIBRATION not in md
        assert RARE_CALIBRATION not in html

    def test_gp_card_shows_frequency_lines_in_sorted_order(
        self, plausibility_result, settings
    ):
        html = render_gp_card(plausibility_result, settings)
        assert "Population frequency:" in html
        assert "0.02 (ClinVar AF_EXAC)" in html
        assert "1e-05 (gnomAD v4.1 exomes)" in html
        # The common finding sorts first on the card and carries its own
        # frequency line inside its card.
        common_card = html[html.index("Bbb syndrome") : html.index("Aaa syndrome")]
        assert "Population frequency: 0.02 (ClinVar AF_EXAC)" in common_card

    def test_gp_card_omits_frequency_for_unlinked_items(self, full_result, settings):
        # The full fixture's confirmatory finding (BRCA1) has no recorded
        # frequency, so the line still prints — but a card with no clinical
        # link at all must not print one.
        ctx = build_context(full_result, settings)
        assert ctx["gp_handoff"]
        html = render_gp_card(full_result, settings)
        assert "Population frequency:" in html
        assert "not recorded (ExAC, 1000 Genomes and ESP consulted)" in html

    def _artifact(self, i):
        return ClinicalFinding(
            chrom="1", pos=i, ref="A", alt="G", rsid=f"rsART{i}",
            genotype="1/1", zygosity="homozygous_alt", gene=f"GENE{i}",
            clinical_significance="Pathogenic", review_stars=2,
            origin=GenotypeOrigin.MEASURED,
            artifact_reason="homozygote for a variant too rare to have them",
        )

    def test_artifact_rate_summary_sentence_with_five(self, full_result, settings):
        full_result.clinical = [self._artifact(i) for i in range(5)]
        sentence = (
            "5 homozygous pathogenic calls were set aside as probable "
            "genotyping errors. Several in one file is the platform showing "
            "its error rate at rare sites, not a statement about the person."
        )
        html = render(full_result, settings)
        assert sentence in html
        assert sentence in render_markdown(full_result, settings)

    def test_artifact_rate_summary_counts_homozygous_only(self, full_result, settings):
        hemi = ClinicalFinding(
            chrom="X", pos=99, ref="A", alt="G", rsid="rsHEMI",
            genotype="1", zygosity="hemizygous", gene="XGENE",
            clinical_significance="Pathogenic", review_stars=2,
            origin=GenotypeOrigin.MEASURED,
            artifact_reason="hemizygous call at an unrecorded frequency",
        )
        full_result.clinical = [self._artifact(i) for i in range(4)] + [hemi]
        ctx = build_context(full_result, settings)
        assert ctx["homozygous_artifact_count"] == 4
        assert "4 homozygous pathogenic calls were set aside" in render(full_result, settings)

    def test_artifact_rate_summary_absent_with_zero_artifacts(
        self, plausibility_result, settings
    ):
        ctx = build_context(plausibility_result, settings)
        assert ctx["homozygous_artifact_count"] == 0
        html = render(plausibility_result, settings)
        md = render_markdown(plausibility_result, settings)
        for text in (html, md):
            assert (
                "set aside as probable genotyping errors. Several in one file"
                not in text
            )

    def test_artifact_rate_summary_survives_artifact_row_cap(self, full_result, settings):
        """More artifacts than a reasonable table shows must still count fully."""
        full_result.clinical = [self._artifact(i) for i in range(8)]
        ctx = build_context(full_result, settings)
        assert ctx["homozygous_artifact_count"] == 8
        assert "8 homozygous pathogenic calls were set aside" in render(full_result, settings)


class TestContinentalFrequency:
    """Issue #289: continental gnomAD AF is display evidence beside the global figure."""

    def test_frequency_text_appends_the_matching_continental_figure(self):
        finding = _plausibility_finding(
            "GENE", "rs1", "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012, "afr": 0.0012},
        )
        assert population_frequency_text(finding, "nfe") == (
            "0.0035 (gnomAD v4.1 exomes; 0.012 in gnomAD's non-Finnish European group)"
        )
        assert population_frequency_text(finding, "afr") == (
            "0.0035 (gnomAD v4.1 exomes; 0.0012 in gnomAD's African/African American group)"
        )

    def test_frequency_text_without_a_group_is_unchanged(self):
        legacy = _plausibility_finding(
            "EEE5", "rs2300005", "Eee syndrome", frequency_caveat=LEGACY_CAVEAT
        )
        gnomad = _plausibility_finding(
            "FFF6", "rs2300006", "Fff syndrome", frequency_caveat=GNOMAD_CAVEAT
        )
        bare = _plausibility_finding("GGG7", "rs2300007", "Ggg syndrome")
        sourced = _plausibility_finding(
            "HHH8", "rs2300008", "Hhh syndrome",
            population_af=3.5e-3, population_af_source="ClinVar AF_TGP",
        )
        unsourced = _plausibility_finding(
            "III9", "rs2300009", "Iii syndrome",
            population_af=3.5e-3, population_af_source=None,
        )
        with_groups = _plausibility_finding(
            "GENE", "rs1", "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012},
        )
        assert population_frequency_text(legacy) == (
            "not recorded (ExAC, 1000 Genomes and ESP consulted)"
        )
        assert population_frequency_text(gnomad) == (
            "not recorded (ExAC, 1000 Genomes, ESP and gnomAD consulted)"
        )
        assert population_frequency_text(bare) == (
            "not recorded (ExAC, 1000 Genomes and ESP consulted)"
        )
        assert population_frequency_text(sourced) == "0.0035 (ClinVar AF_TGP)"
        assert population_frequency_text(unsourced) == "0.0035 (source not recorded)"
        assert population_frequency_text(with_groups) == "0.0035 (gnomAD v4.1 exomes)"

    def test_unknown_or_missing_group_falls_back_to_the_global_figure_only(self):
        finding = _plausibility_finding(
            "GENE", "rs1", "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012},
        )
        expected = "0.0035 (gnomAD v4.1 exomes)"
        assert population_frequency_text(finding, None) == expected
        assert population_frequency_text(finding, "fin") == expected
        empty = _plausibility_finding(
            "GENE", "rs2", "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
        )
        assert population_frequency_text(empty, "nfe") == expected

    def test_eur_maps_to_the_non_finnish_european_group_and_names_it(self):
        assert SUPERPOP_TO_GNOMAD_GROUP["EUR"] == "nfe"
        finding = _plausibility_finding(
            "GENE", "rs1", "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012},
        )
        text = population_frequency_text(
            finding, SUPERPOP_TO_GNOMAD_GROUP["EUR"]
        )
        assert "non-Finnish European" in text
        assert "0.012" in text
        assert "0.0035" in text

    def test_build_context_sets_ancestry_group_from_the_inferred_superpopulation(
        self, full_result, settings
    ):
        ctx = build_context(full_result, settings)
        assert full_result.ancestry.superpopulation == "EUR"
        assert ctx["ancestry_group"] == "nfe"

        no_ancestry = full_result.model_copy(update={"ancestry": None})
        assert build_context(no_ancestry, settings)["ancestry_group"] is None

        unknown = full_result.model_copy(
            update={
                "ancestry": AncestryResult(
                    panel="1000g", superpopulation="UNKNOWN", confidence=0.0
                )
            }
        )
        assert build_context(unknown, settings)["ancestry_group"] is None


class TestWordingFixesChunk07:
    def test_prs_table_header_says_coverage_confidence(self, full_result, settings):
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "<th>Coverage confidence</th>" in html
        assert "| Coverage confidence |" in md

    def test_plain_condition_filters_generic_conditions(self):
        finding = ClinicalFinding(
            chrom="1",
            pos=100,
            ref="A",
            alt="G",
            genotype="0/1",
            zygosity="heterozygous",
            gene="GENE1",
            conditions=["inborn genetic diseases", "Specific syndrome name", "not specified"],
            clinical_significance="Pathogenic",
            review_stars=2,
            origin=GenotypeOrigin.MEASURED,
        )
        assert plain_condition(finding) == "Specific syndrome name"

    def test_plain_condition_falls_back_to_dash_and_recommendation_to_gene(self):
        finding = ClinicalFinding(
            chrom="1",
            pos=100,
            ref="A",
            alt="G",
            genotype="0/1",
            zygosity="heterozygous",
            gene="GENE1",
            conditions=["inborn genetic diseases", "not specified"],
            clinical_significance="Pathogenic",
            review_stars=2,
            origin=GenotypeOrigin.MEASURED,
        )
        assert plain_condition(finding) == "—"
        assert recommend._plain_clinical_name(finding) == "GENE1"

    def test_vkorc1_renders_in_report_and_card(self, full_result, settings):
        vkorc1 = PgxFinding(
            gene="VKORC1",
            diplotype="-1639G>A C/T",
            drugs=["warfarin"],
            cpic_level_a_drugs=["warfarin"],
            origin=GenotypeOrigin.MEASURED,
        )
        result = full_result.model_copy(update={"pgx": [vkorc1]})
        html = render(result, settings)
        md = render_markdown(result, settings)
        card = render_card(result, settings)

        assert "increased warfarin sensitivity (one copy)" in html
        assert "genotype result, not a metaboliser class" in html
        assert "increased warfarin sensitivity (one copy)" in md
        assert "genotype result, not a metaboliser class" in md
        assert "increased warfarin sensitivity (one copy)" in card
        assert "genotype result, not a metaboliser class" in card

    def test_vkorc1_briefing_sentences(self):
        vkorc1 = PgxFinding(
            gene="VKORC1",
            diplotype="-1639G>A C/T",
            drugs=["warfarin"],
            cpic_level_a_drugs=["warfarin"],
            origin=GenotypeOrigin.MEASURED,
        )
        sentences = report_module.briefing_sentences(
            callable_pgx=[vkorc1],
            uncallable_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        assert any("VKORC1 (increased warfarin sensitivity (one copy))" in s for s in sentences)


class TestMedicinesOneChapter:
    """Chunk 10 / Issue #236: Medicines rendered once, compact untested table, tag-negatives filed with tagged."""

    @pytest.fixture
    def chunk10_result(self, provenance):
        return AnalysisResult(
            provenance=provenance,
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate metabolizer",
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="rs2395029 T (tagged)",
                    phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
                    drugs=["abacavir"],
                    tagged=True,
                    tag_negative=True,
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason=(
                        "CYP2D6 activity depends on gene deletions, duplications and CYP2D7 "
                        "hybrid alleles. Copy number is not measurable from a genotyping array."
                    ),
                    drugs=["codeine"],
                ),
                PgxFinding(
                    gene="SLCO1B1",
                    uncallable_reason=(
                        f"2 of the 2 positions that define SLCO1B1's star alleles were not "
                        f"observed in this input (rs4149056). {pgx.REFERENCE_ALLELE_SENTENCE} "
                        f"The diplotype is withheld. This is an absence of evidence, not "
                        f"evidence of a normal result."
                    ),
                    drugs=["simvastatin"],
                    defining_positions_total=2,
                    defining_positions_missing=2,
                ),
                PgxFinding(
                    gene="TPMT",
                    uncallable_reason=(
                        "PharmCAT returned no call for TPMT from this input. The positions "
                        "defining its alleles were not all covered by the array, so no "
                        "diplotype can be reported. This is an absence of evidence, not "
                        "evidence of a normal result."
                    ),
                    drugs=["azathioprine"],
                ),
            ],
        )

    def test_reference_allele_sentence_appears_once(self, chunk10_result, settings):
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)
        assert html.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1
        assert md.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1

    def test_no_recommendation_card_for_tag_negative(self, chunk10_result, settings):
        ctx = build_context(chunk10_result, settings)
        recs = [r for cat, items in ctx["grouped_recommendations"] for r in items]
        assert not any(r.gene == "HLA-B*57:01" for r in recs)
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)
        wk_start = html.index("<h2>Worth knowing</h2>")
        wk_end = html.index('<details class="report-section"', wk_start + 1)
        worth_to_number = html[wk_start:wk_end]
        assert "HLA-B*57:01" not in worth_to_number
        md_worth_end = next(
            i for i, line in enumerate(md.splitlines())
            if re.match(r"^## (?!#)", line) and line[3:] in ("Medicines", "Appendix")
        )
        worth_line = next(
            i for i, line in enumerate(md.splitlines())
            if re.match(r"^## Worth knowing", line)
        )
        worth_to_next = "\n".join(md.splitlines()[worth_line:md_worth_end])
        assert "HLA-B*57:01" not in worth_to_next

        # Filed under Tagged proxy in Medicines, not called or untested
        med_html = html.split("<h2>Medicines</h2>", 1)[1].split("<h2>", 1)[0]
        called_part = med_html[med_html.index("Called genes") : med_html.index("Tagged proxy")]
        tagged_part = med_html[med_html.index("Tagged proxy") : med_html.index("Untested genes")]
        untested_part = med_html[med_html.index("Untested genes") :]
        assert "HLA-B*57:01" in tagged_part
        assert "HLA-B*57:01" not in called_part
        assert "HLA-B*57:01" not in untested_part

        med_md = md.split("## Medicines", 1)[1].split("\n## ", 1)[0]
        called_part_md = med_md[med_md.index("### Called genes") : med_md.index("### Tagged proxy")]
        tagged_part_md = med_md[med_md.index("### Tagged proxy") : med_md.index("### Untested genes")]
        untested_part_md = med_md[med_md.index("### Untested genes") :]
        assert "HLA-B\\*57:01" in tagged_part_md
        assert "HLA-B\\*57:01" not in called_part_md
        assert "HLA-B\\*57:01" not in untested_part_md
        assert "57:01" not in called_part_md
        assert "57:01" not in untested_part_md

    def test_drug_index_lead_and_appendix(self, chunk10_result, settings):
        ctx = build_context(chunk10_result, settings)
        lead_statuses = {row["status"] for row in ctx["drug_index_lead"]}
        assert lead_statuses <= {"called", "tagged"}
        lead_drugs = {row["drug"] for row in ctx["drug_index_lead"]}
        all_drugs = {row["drug"] for row in ctx["drug_index"]}
        assert "codeine" not in lead_drugs
        assert "simvastatin" not in lead_drugs
        assert "codeine" in all_drugs
        assert "simvastatin" in all_drugs
        assert "clopidogrel" in lead_drugs
        assert "abacavir" in lead_drugs

        html = render(chunk10_result, settings)
        drug_index_sec = html.split('id="drug-index"', 1)[1].split("</section>", 1)[0]
        lead_html, fold_html = drug_index_sec.split("<details>", 1)
        assert "clopidogrel" in lead_html
        assert "abacavir" in lead_html
        assert "codeine" not in lead_html
        assert "simvastatin" not in lead_html
        assert "azathioprine" not in lead_html
        assert "codeine" in fold_html
        assert "untested" in fold_html

        md = render_markdown(chunk10_result, settings)
        marker = "<summary>Look up a drug</summary>"
        fold_start = md.index(marker)
        fold_end = md.index("</details>", fold_start)
        fold = md[fold_start:fold_end]
        fold_lines = fold.splitlines()
        table_start = next(i for i, line in enumerate(fold_lines) if line.startswith("|"))
        table_end = table_start
        while table_end < len(fold_lines) and fold_lines[table_end].startswith("|"):
            table_end += 1
        lead_md = "\n".join(fold_lines[table_start:table_end])
        rest_md = "\n".join(fold_lines[table_end:])
        assert "clopidogrel" in lead_md
        assert "abacavir" in lead_md
        assert "codeine" not in lead_md
        assert "simvastatin" not in lead_md
        assert "azathioprine" not in lead_md
        status_vals = {
            line.split("|")[3].strip()
            for line in lead_md.splitlines()
            if line.startswith("|") and "---" not in line and "Status" not in line
        }
        assert status_vals and status_vals <= {"called", "tagged"}

        h2_headings = [
            line for line in md.splitlines() if re.match(r"^## (?!#)", line)
        ]
        assert h2_headings[-1] == "## Appendix"
        appendix = md[md.rindex("## Appendix"):]
        assert "codeine" in rest_md
        assert "untested" in rest_md
        assert "codeine" in appendix
        assert "untested" in appendix

    def test_compact_untested_table_uses_short_why_and_html_has_fold(
        self, chunk10_result, settings
    ):
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)

        # "0 of 2" positions on chip
        assert "0 of 2" in html
        assert "0 of 2" in md

        # Visible table cells use short_gap_reason
        start = html.index("Untested genes")
        end = html.index("</table>", start)
        html_table = html[start:end]
        assert "Not enough of this gene was on the chip" in html_table
        assert "Needs a dedicated gene test, not this chip" in html_table
        assert "PharmCAT returned no call" not in html_table
        assert "no diplotype can be reported" not in html_table

        # HTML has long reason inside <details>
        assert "<details>" in html
        assert "PharmCAT returned no call for TPMT" in html

        # Markdown table uses short_gap_reason and does not have the long text
        md_table = md[md.index("### Untested genes") : md.index(pgx.REFERENCE_ALLELE_SENTENCE)]
        assert "Not enough of this gene was on the chip" in md_table
        assert "PharmCAT returned no call" not in md_table


class TestNamedGenotypeCardsAndLists:
    """Issue #237 / Chunk 11: cards only for noteworthy/unresolved-with-story,
    collapsed Also-checked and Could-not-be-checked lines."""

    @pytest.fixture
    def three_findings(self):
        f1 = PanelFinding(
            id="rs-ref-story",
            name="Ref Story Variant",
            gene="GENE1",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype. About the same as most people.",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
            headline="A story headline",
            story="Study observed a finding in a large cohort",
            named=False,
        )
        f2 = PanelFinding(
            id="rs-noteworthy",
            name="Noteworthy Variant",
            gene="GENE2",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Paper 2021",
            headline="Noteworthy headline",
            story="Study observed higher risk in homozygotes",
            noteworthy_genotypes=["1/1"],
            named=False,
        )
        f3 = PanelFinding(
            id="rs-named-gap",
            name="Famous Gap Variant",
            gene="GENE3",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype=None,
            interpretation="Variant not assayed on this array",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2022",
            named=True,
        )
        return [f1, f2, f3]

    def test_three_findings_card_and_named_lists(self, full_result, settings, three_findings):
        result = full_result.model_copy(update={"panel": three_findings})
        ctx = build_context(result, settings)

        # Card count: exactly one card (finding 2)
        assert len(ctx["genotype_cards"]) == 1
        assert ctx["genotype_cards"][0]["finding"].id == "rs-noteworthy"

        section = next(s for s in ctx["categories"] if s["category"] is Category.HEART_BLOOD)
        assert [f.id for f in section["also_checked"]] == ["rs-ref-story"]
        assert [f.id for f in section["could_not_check"]] == ["rs-named-gap"]
        assert section["panel_typical_rest"] == []

        html = render(result, settings)

        # Only noteworthy card renders as a snp-card
        cards = re.findall(r'<article class="snp-card"[^>]*>', html)
        assert len(cards) == 1
        assert 'data-snp="rs-noteworthy"' in cards[0]
        assert "Noteworthy Variant" in html

        chapter = html.split("<h2>Heart, blood and circulation</h2>", 1)[1].split("</details>", 1)[0]
        cards_part = chapter[:chapter.index('<p class="note also-checked">')]
        assert "Noteworthy Variant" in cards_part
        assert "Ref Story Variant" not in cards_part
        assert "Famous Gap Variant" not in cards_part

        # Also checked paragraph
        also_match = re.search(r'<p class="note also-checked">(.*?)</p>', chapter, re.DOTALL)
        assert also_match is not None
        also_p = also_match.group(1)
        assert "Ref Story Variant" in also_p
        assert "Noteworthy Variant" not in also_p
        assert "Famous Gap Variant" not in also_p

        hit_match = re.search(r'<span class="checked-hit"[^>]*data-snp="rs-ref-story"[^>]*>', also_p)
        assert hit_match is not None
        hit_tag = hit_match.group(0)
        assert 'data-search=' in hit_tag
        for token in ("rs-ref-story", "gene1", "ref story variant", "a story headline", "study observed a finding in a large cohort"):
            assert token in hit_tag.lower()

        # Could not be checked paragraph
        could_match = re.search(r'<p class="note could-not-check">(.*?)</p>', chapter, re.DOTALL)
        assert could_match is not None
        could_p = could_match.group(1)
        assert "Famous Gap Variant" in could_p
        assert "Ref Story Variant" not in could_p
        assert "Noteworthy Variant" not in could_p

        gap_match = re.search(r'<span class="checked-hit"[^>]*data-snp="rs-named-gap"[^>]*>', could_p)
        assert gap_match is not None
        gap_tag = gap_match.group(0)
        assert 'data-search=' in gap_tag
        for token in ("rs-named-gap", "gene3", "famous gap variant"):
            assert token in gap_tag.lower()

        # Finding 3 reason in fold outside the one-liner
        assert "Famous Gap Variant — Variant not assayed on this array" in chapter

        # Coverage reports 2 measured, 1 not on this chip
        assert "Catalogue: 2 measured, 0 imputed, 1 not on this chip." in html

    def test_not_an_all_clear_sentence_present_for_typical_only(self, full_result, settings):
        f1 = PanelFinding(
            id="rs-ref-story",
            name="Ref Story Variant",
            gene="GENE1",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype. About the same as most people.",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
            headline="A story headline",
            story="Study observed a finding in a large cohort",
            named=False,
        )
        result = full_result.model_copy(update={"panel": [f1]})
        html = render(result, settings)
        assert "That is not an all-clear — this catalogue does not test every variant." in html
        # Exactly once in the chapter
        assert html.count("That is not an all-clear — this catalogue does not test every variant.") == 1


class TestReportSectionContext:
    """Issue #238 slice 12a: context keys for static report sections."""

    def test_bare_result_cover_and_nav(self, settings):
        bare_result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        ctx = build_context(bare_result, settings)

        assert ctx["quality_verdict"] == "No sample-quality problems found"
        assert ctx["quality_verdict"] == QUALITY_VERDICT_OK
        assert ctx["body_chapters"] == []

        report_nav = ctx["report_nav"]
        for item in report_nav:
            assert "id" in item
            assert "label" in item
            assert "count" in item

        nav_ids = [item["id"] for item in report_nav]
        assert "look-into-this" in nav_ids
        assert "worth-knowing" in nav_ids
        assert "appendix" in nav_ids
        assert "ancestry" not in nav_ids

        assert (
            nav_ids.index("look-into-this")
            < nav_ids.index("worth-knowing")
            < nav_ids.index("appendix")
        )

        assert len(ctx["categories"]) == len(Category)

    def test_het_mt_quality_verdict_uses_sample_quality_action(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", heterozygous_mt_count=5
            )
        )
        ctx = build_context(result, settings)
        quality_actions = ctx["quality_actions"]
        assert quality_actions
        expected = quality_actions[0].headline or quality_actions[0].title
        assert ctx["quality_verdict"] == expected

    def test_build_detected_alone_is_not_the_verdict(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", build_detected=True
            )
        )
        ctx = build_context(result, settings)
        assert ctx["quality_verdict"] == "No sample-quality problems found"
        assert ctx["quality_actions"] == []
        assert ctx["no_action_notes"]

    def test_report_body_order_puts_kidney_after_metabolism(self):
        assert REPORT_BODY_ORDER == (
            Category.CANCER,
            Category.HEART_BLOOD,
            Category.METABOLISM,
            Category.KIDNEY,
            Category.BRAIN_NERVOUS,
            Category.EYES_SENSES,
            Category.IMMUNITY_INFECTION,
            Category.NUTRITION,
            Category.FITNESS_TRAITS,
        )
        assert list(REPORT_BODY_ORDER).index(Category.METABOLISM) < list(
            REPORT_BODY_ORDER
        ).index(Category.KIDNEY)
        assert list(Category).index(Category.KIDNEY) < list(Category).index(
            Category.METABOLISM
        )
        assert HAPLOGROUP_SECTION is Category.FITNESS_TRAITS
        assert CARRIER_REPORT_HEADING == "Carrier screening"
        assert ANCESTRY_REPORT_HEADING == "Ancestry and haplogroups"

    def test_cancer_prs_opens_cancer_chapter_not_heart(self, settings):
        prs = PRSFinding(
            pgs_id="PGS000004",
            trait="Breast cancer",
            score=1.23,
            percentile=75.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=300,
            variants_matched=290,
            match_rate=0.96,
            coverage_tier="reliable",
            ancestry_used="EUR",
        )
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[prs],
        )
        ctx = build_context(result, settings)

        assert len(ctx["body_chapters"]) == 1
        assert ctx["body_chapters"][0]["category"] is Category.CANCER
        assert not any(
            s["category"] is Category.HEART_BLOOD for s in ctx["body_chapters"]
        )

        nav_ids = [item["id"] for item in ctx["report_nav"]]
        assert "chapter-cancer" in nav_ids
        assert "chapter-heart_blood" not in nav_ids
        assert (
            nav_ids.index("worth-knowing")
            < nav_ids.index("chapter-cancer")
            < nav_ids.index("appendix")
        )

    def test_haplogroups_only_skips_fitness_body_chapter(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            haplogroups=HaplogroupResult(
                mt_haplogroup="H1",
                mt_sites_used=10,
                mt_tool="Haplogrep",
                y_haplogroup="R1b",
                y_sites_used=10,
                y_tool="yhaplo",
            ),
        )
        ctx = build_context(result, settings)

        assert not any(
            s["category"] is Category.FITNESS_TRAITS for s in ctx["body_chapters"]
        )
        assert HAPLOGROUP_SECTION is Category.FITNESS_TRAITS

        fitness_section = next(
            s for s in ctx["categories"] if s["category"] is Category.FITNESS_TRAITS
        )
        assert fitness_section["empty"] is False

        nav_ids = [item["id"] for item in ctx["report_nav"]]
        assert "ancestry" in nav_ids
        ancestry_nav = next(
            item for item in ctx["report_nav"] if item["id"] == "ancestry"
        )
        assert ancestry_nav["label"] == ANCESTRY_REPORT_HEADING

    def test_named_lookups_and_per_bucket_cards(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        ctx = build_context(result, settings)
        assert ctx["medicines_section"]["category"] is Category.MEDICATIONS
        assert ctx["carrier_section"]["category"] is Category.CARRIER_FAMILY
        assert ctx["data_quality_section"]["category"] is Category.DATA_QUALITY
        assert ctx["other_unsorted_section"]["category"] is Category.OTHER_UNSORTED
        assert ctx["research_only_section"]["category"] is Category.RESEARCH_ONLY

        f_cancer = PanelFinding(
            id="rs-cancer-card",
            name="Cancer Variant",
            gene="BRCA1",
            category=Category.CANCER,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Paper 2021",
            headline="Cancer headline",
            story="Study observed higher risk in homozygotes",
            noteworthy_genotypes=["1/1"],
            named=False,
        )
        f_heart = PanelFinding(
            id="rs-heart-card",
            name="Heart Variant",
            gene="APOE",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Paper 2021",
            headline="Heart headline",
            story="Study observed higher risk in homozygotes",
            noteworthy_genotypes=["1/1"],
            named=False,
        )
        result_cards = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            panel=[f_cancer, f_heart],
        )
        ctx_cards = build_context(result_cards, settings)
        cancer_bucket = next(
            s for s in ctx_cards["categories"] if s["category"] is Category.CANCER
        )
        heart_bucket = next(
            s for s in ctx_cards["categories"] if s["category"] is Category.HEART_BLOOD
        )
        assert [c["finding"].id for c in cancer_bucket["genotype_cards"]] == [
            "rs-cancer-card"
        ]
        assert [c["finding"].id for c in heart_bucket["genotype_cards"]] == [
            "rs-heart-card"
        ]
        body_cats = [s["category"] for s in ctx_cards["body_chapters"]]
        assert Category.CANCER in body_cats
        assert Category.HEART_BLOOD in body_cats
        assert body_cats.index(Category.CANCER) < body_cats.index(
            Category.HEART_BLOOD
        )


class TestReportFolds:
    def test_section_folds_count_matches_nav(self, full_result, settings):
        ctx = build_context(full_result, settings)
        html = render(full_result, settings)
        folds = re.findall(r'<details class="report-section"', html)
        expected_nav = [n for n in ctx["report_nav"] if n["id"] != "in-brief"]
        assert len(folds) == len(expected_nav)

    def test_open_attributes_on_folds(self, full_result, settings):
        html = render(full_result, settings)
        assert '<details class="report-section" id="look-into-this" open' in html
        assert '<details class="report-section" id="worth-knowing" open' in html

        for match in re.finditer(r'<details class="report-section" id="([^"]+)"([^>]*)>', html):
            section_id, rest = match.group(1), match.group(2)
            if section_id in ("look-into-this", "worth-knowing"):
                assert "open" in rest
            else:
                assert "open" not in rest

    def test_nav_jump_links_resolve(self, full_result, settings):
        html = render(full_result, settings)
        nav_match = re.search(r'<nav class="jump"[^>]*>(.*?)</nav>', html, re.DOTALL)
        assert nav_match is not None
        nav_html = nav_match.group(1)
        hrefs = re.findall(r'href="#([^"]+)"', nav_html)
        assert hrefs
        for target_id in hrefs:
            assert f'id="{target_id}"' in html

    def test_genotype_card_renders_in_its_own_chapter_fold_only(self, full_result, settings):
        full_result.panel = [_story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])]
        html = render(full_result, settings)
        start = html.index('<details class="report-section" id="chapter-nutrition"')
        next_section = html.find('<details class="report-section"', start + 1)
        if next_section == -1:
            next_section = html.find("<footer>", start)
        nutrition_chunk = html[start:next_section]
        assert '<article class="snp-card"' in nutrition_chunk
        assert "Story SNP" in nutrition_chunk
        assert '<article class="snp-card"' not in html[:start]
        assert '<article class="snp-card"' not in html[next_section:]

    def test_drug_index_placement_after_look_into_this(self, full_result, settings):
        html = render(full_result, settings)
        assert '<section id="drug-index">' in html
        assert "<h2>Look into this</h2>" in html
        assert html.index("<h2>Look into this</h2>") < html.index('<section id="drug-index">')


class TestSectionSpine:
    def test_sections_type_and_keys(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        assert "sections" in ctx
        sections = ctx["sections"]
        assert isinstance(sections, list)
        assert len(sections) > 0

        for sec in sections:
            assert isinstance(sec["key"], str)
            assert isinstance(sec["label"], str)
            assert isinstance(sec["anchor"], str)
            assert isinstance(sec["kind"], str)
            assert isinstance(sec["open_by_default"], bool)
            assert sec["section"] is None or isinstance(sec["section"], dict)
            assert isinstance(sec["items"], list)
            assert isinstance(sec["count"], int)
            assert isinstance(sec["empty"], bool)
            assert isinstance(sec["always_show"], bool)

            for item in sec["items"]:
                assert isinstance(item["kind"], str)
                assert item["ref"] is None or isinstance(item["ref"], str)
                assert isinstance(item["label"], str)

    def test_sections_order_matches_spec(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        keys = [sec["key"] for sec in ctx["sections"]]
        # Must start with in-brief, look-into-this, worth-knowing
        assert keys[:3] == ["in-brief", "look-into-this", "worth-knowing"]
        # Must end with medicines, carrier-screening, ancestry, appendix
        assert keys[-4:] == ["medicines", "carrier-screening", "ancestry", "appendix"]
        # Middle keys must be chapter-<key>
        for mid_key in keys[3:-4]:
            assert mid_key.startswith("chapter-")

    def test_section_count_equals_items_len(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        for sec in ctx["sections"]:
            assert sec["count"] == len(sec["items"])
            assert sec["empty"] == (sec["count"] == 0)

    def test_sections_by_key_matches_sections(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        sections = ctx["sections"]
        by_key = ctx["sections_by_key"]
        assert len(by_key) == len(sections)
        for sec in sections:
            assert by_key[sec["key"]] is sec

    def test_report_nav_is_projected_from_sections(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        expected_nav = [
            {"id": sec["key"], "label": sec["label"], "count": sec["count"]}
            for sec in ctx["sections"]
        ]
        assert ctx["report_nav"] == expected_nav

    def test_html_fold_data_count_attribute(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        html = render(r, s)
        for sec in ctx["sections"]:
            if sec["kind"] == "briefing":
                continue
            expected_attr = f'id="{sec["anchor"]}"'
            assert expected_attr in html
            pattern = rf'<details class="report-section" id="{re.escape(sec["anchor"])}"[^>]*data-count="{sec["count"]}"'
            assert re.search(pattern, html) is not None

    def test_html_fold_render_matches_sections_list(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        html = render(r, s)
        rendered_ids = html_section_ids(html)
        expected_ids = [
            sec["key"]
            for sec in ctx["sections"]
            if not (sec["empty"] and not sec["always_show"])
        ]
        assert rendered_ids == expected_ids

    def test_empty_sections_omitted_unless_always_show(self):
        sparse_prov = Provenance(
            sample_id="sparse",
            source="23andMe",
            source_files=["sparse.txt"],
            build_original=37,
            build_detected=True,
            snp_count=100_000,
        )
        sparse_result = AnalysisResult(
            provenance=sparse_prov,
            carrier_coverage=[],
            ancestry=None,
            haplogroups=None,
            profile=None,
        )
        s = report_settings()
        ctx = build_context(sparse_result, s)
        html = render(sparse_result, s)
        rendered_ids = html_section_ids(html)
        for sec in ctx["sections"]:
            if sec["empty"] and not sec["always_show"]:
                assert sec["key"] not in rendered_ids
            elif sec["always_show"]:
                assert sec["key"] in rendered_ids

    def test_shared_rows_in_context(self):
        r = rich_result()
        s = report_settings()
        ctx = build_context(r, s)
        for k in ("quality_tiles", "imputation_rows", "imputation_dr2_note", "ancestry_lines", "mt_qc_lines"):
            assert k in ctx
        assert isinstance(ctx["quality_tiles"], list)
        assert len(ctx["quality_tiles"]) > 0
        for tile in ctx["quality_tiles"]:
            assert "label" in tile and "value" in tile

        assert isinstance(ctx["imputation_rows"], list)
        assert len(ctx["imputation_rows"]) > 0
        for row in ctx["imputation_rows"]:
            for col in ("chrom", "input", "conformed", "dropped", "retained", "dr2"):
                assert col in row

        assert isinstance(ctx["imputation_dr2_note"], str)
        assert "DR2" in ctx["imputation_dr2_note"]

        assert isinstance(ctx["ancestry_lines"], list)
        assert len(ctx["ancestry_lines"]) > 0
        for line in ctx["ancestry_lines"]:
            assert "key" in line and "text" in line

        assert isinstance(ctx["mt_qc_lines"], list)
        assert len(ctx["mt_qc_lines"]) > 0
        for line in ctx["mt_qc_lines"]:
            assert isinstance(line, str)


class TestChunk14CardCopyDensity:
    """Issue #240: Copy density and card layout in HTML report."""

    @pytest.fixture
    def five_card_result(self) -> AnalysisResult:
        r = rich_result()
        r.pgx = []
        r.profile = None
        r.clinical = [
            ClinicalFinding(
                chrom="1",
                pos=1000 + i,
                ref="A",
                alt="G",
                rsid=f"rs8035790{i}",
                genotype="1/1",
                zygosity="homozygous_alt",
                gene=f"GENE{i}",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                conditions=[],
                origin=GenotypeOrigin.MEASURED,
                population_af=0.005,
                population_af_source="gnomAD",
                frequency_caveat="Frequency caveat text for card",
            )
            for i in range(5)
        ]
        return r

    def test_shared_caveat_rendered_once_per_section(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        counts = shared_caveat_counts(action_slice)
        assert counts[recommend.NOT_DIAGNOSTIC] == 1

    def test_exactly_one_details_fold_per_card(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        assert action_slice.count('<details class="rec-more rec-fold">') == 5

    def test_fold_contains_record_id_and_citation(self, five_card_result):
        from markupsafe import escape as jinja_escape

        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        ctx = build_context(five_card_result, s)
        cards = ctx["worth_acting_on"]
        assert len(cards) == 5
        for r in cards:
            marker = f"<code>{r.source}</code>"
            assert marker in action_slice
            assert str(jinja_escape(r.citation)) in action_slice

        fold_start = action_slice.index('<details class="rec-more rec-fold">')
        fold_end = action_slice.index("</details>", fold_start)
        first_fold = action_slice[fold_start:fold_end]
        assert f"<code>{cards[0].source}</code>" in first_fold
        assert str(jinja_escape(cards[0].citation)) in first_fold

    def test_appendix_contains_dr2_and_grch(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        appendix_slice = slices["appendix"]
        assert "DR2" in appendix_slice
        assert "GRCh" in appendix_slice

    def test_card_text_not_lost(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        assert recommend.NOT_DIAGNOSTIC in action_slice
        fold_start = action_slice.index('<details class="rec-more rec-fold">')
        fold_end = action_slice.index('</details>', fold_start)
        first_fold = action_slice[fold_start:fold_end]
        assert recommend.NOT_DIAGNOSTIC not in first_fold
        assert "Frequency caveat text for card" in first_fold

    def test_about_this_file_no_action(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        assert "No action. Listed so this is not silent." not in html
        assert html.count("No action from anything here.") == 1


class TestReportInheritance:
    def test_inheritance_text_helper_handles_missing_attribute(self):
        from gene_analyser.report import inheritance_text

        assert inheritance_text(object()) == "not recorded"

        class OldFinding:
            pass

        assert inheritance_text(OldFinding()) == "not recorded"

    def test_measured_clinical_table_shows_inheritance(self):
        s = report_settings()
        finding = ClinicalFinding(
            chrom="1",
            pos=1000,
            ref="A",
            alt="G",
            rsid="rs80357900",
            genotype="0/1",
            zygosity="heterozygous",
            gene="CFTR",
            clinical_significance="Pathogenic",
            review_stars=3,
            conditions=["Cystic fibrosis"],
            origin=GenotypeOrigin.MEASURED,
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        res = AnalysisResult(
            provenance=Provenance(sample_id="test", source="AncestryDNA"),
            clinical=[finding],
        )
        html = render(res, s)
        assert "<th>Inheritance</th>" in html
        assert "<td>autosomal recessive</td>" in html

        md = render_markdown(res, s)
        assert "| Inheritance |" in md
        assert "autosomal recessive" in md

    def test_gp_card_carries_inheritance(self):
        s = report_settings()
        finding = ClinicalFinding(
            chrom="1",
            pos=1000,
            ref="A",
            alt="G",
            rsid="rs80357900",
            genotype="0/1",
            zygosity="heterozygous",
            gene="CFTR",
            clinical_significance="Pathogenic",
            review_stars=3,
            conditions=["Cystic fibrosis"],
            origin=GenotypeOrigin.MEASURED,
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        res = AnalysisResult(
            provenance=Provenance(sample_id="test", source="AncestryDNA"),
            clinical=[finding],
        )
        gp_card = render_gp_card(res, s)
        assert "Inheritance: autosomal recessive (ClinGen gene-disease validity (Definitive))" in gp_card

    def test_default_missing_inheritance_renders_not_recorded(self):
        s = report_settings()
        finding = ClinicalFinding(
            chrom="1",
            pos=1000,
            ref="A",
            alt="G",
            rsid="rs80357900",
            genotype="0/1",
            zygosity="heterozygous",
            gene="CFTR",
            clinical_significance="Pathogenic",
            review_stars=3,
            conditions=["Cystic fibrosis"],
            origin=GenotypeOrigin.MEASURED,
        )
        res = AnalysisResult(
            provenance=Provenance(sample_id="test", source="AncestryDNA"),
            clinical=[finding],
        )
        html = render(res, s)
        assert "<td>not recorded</td>" in html

        md = render_markdown(res, s)
        assert "not recorded" in md

        gp_card = render_gp_card(res, s)
        assert "Inheritance: not recorded" in gp_card


def _visible_text(html: str) -> str:
    """Prose only: drop <script>/<style> blocks, then all tags (which takes
    class names and other attributes with them)."""
    body = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
    return re.sub(r"<[^>]+>", " ", body)


class TestSourceKindWording:
    def test_array_report_still_says_this_chip(self, full_result, settings):
        html = render(full_result, settings)
        assert "this chip" in html
        assert recommend.NOT_DIAGNOSTIC in html

    def test_wgs_report_says_this_genome(self, wgs_result, settings):
        html = render(wgs_result, settings)
        assert "this genome" in html.lower()
        assert "this chip" not in html.lower()

    def test_not_diagnostic_differs_between_array_and_wgs(
        self, full_result, wgs_result, settings
    ):
        array_html = render(full_result, settings)
        wgs_html = render(wgs_result, settings)
        array_sentence = recommend.not_diagnostic(SourceKind.ARRAY)
        wgs_sentence = recommend.not_diagnostic(SourceKind.WGS)
        assert array_sentence != wgs_sentence
        assert array_sentence in array_html
        assert wgs_sentence in wgs_html
        assert array_sentence not in wgs_html

    def test_wgs_report_never_calls_the_input_a_chip(self, wgs_result, settings):
        text = _visible_text(render(wgs_result, settings))
        assert not re.search(r"\b(chip|chips|array|arrays)\b", text, re.I)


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
        shared = (
            "also present in mother; a shared call is unlikely to be a misread"
        )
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

    def test_relative_sample_id_never_renders(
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


class TestConsumerLeadClaims:
    """File-report claims on the synthetic full_result fixture.

    Drives render() and render_markdown(). The expected strings are the
    recommendation and finding fields the shipped context already computed,
    not a second copy of the renderer.
    """

    def _first_positions(self, text: str, claims: list[str]) -> list[int]:
        import html as html_lib

        # HTML escapes apostrophes in the withhold reason; the reader still
        # sees the same sentence the context computed.
        folded = html_lib.unescape(text).casefold()
        positions: list[int] = []
        for claim in claims:
            idx = folded.find(claim.casefold())
            assert idx >= 0, claim
            positions.append(idx)
        return positions

    def test_html_and_markdown_agree_on_finding_action_and_withholding(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)

        ctx = build_context(full_result, settings)
        measured = next(c for c in full_result.clinical if c.rsid == "rs80357906")
        confirm = [
            r
            for r in ctx["recommendations"]
            if r.category is RecCategory.CONFIRMATORY and r.finding_ref == measured.rsid
        ]
        assert len(confirm) == 1
        rec = confirm[0]
        assert rec.meaning
        assert rec.action
        assert rec.found_line
        assert measured.gene in rec.found_line
        assert plain_significance(measured.clinical_significance) in rec.found_line
        assert recommend._zygosity_phrase(measured.zygosity).casefold() in rec.found_line.casefold()
        assert rec.how_sure
        assert report_module.GRADE_MEANS[rec.grade.value] in rec.how_sure
        assert "ClinVar" in rec.how_sure
        assert str(measured.review_stars) in rec.how_sure
        assert "Pathogenic" in rec.how_sure or "Pathogenic" in rec.rationale or "Pathogenic" in rec.found_line

        confirmatory_refs = {
            r.finding_ref
            for r in ctx["recommendations"]
            if r.category is RecCategory.CONFIRMATORY
        }
        assert measured.rsid in confirmatory_refs
        assert "rs999999" not in confirmatory_refs

        withheld = {p.pgs_id: reason for p, reason in ctx["withheld_prs"]}
        assert withheld["PGS000765"]
        uncallable = next(g for g in full_result.pgx if g.gene == "CYP2D6")
        assert uncallable.uncallable_reason
        assert not uncallable.diplotype

        html_1 = render(full_result, settings)
        html_2 = render(full_result, settings)
        md_1 = render_markdown(full_result, settings)
        md_2 = render_markdown(full_result, settings)
        assert html_1 == html_2
        assert md_1 == md_2

        claims = [
            "not a medical test",
            "What was found:",
            rec.found_line,
            rec.meaning,
            "What to do:",
            rec.action,
            rec.how_sure,
            ctx["measured_table_lead"],
            plain_significance(measured.clinical_significance),
            measured.zygosity,
            "PGS000765",
            withheld["PGS000765"],
            uncallable.uncallable_reason,
        ]
        html_pos = self._first_positions(html_1, claims)
        md_pos = self._first_positions(md_1, claims)
        html_order = sorted(range(len(claims)), key=lambda i: html_pos[i])
        md_order = sorted(range(len(claims)), key=lambda i: md_pos[i])
        assert html_order == md_order

        assert "Nothing about food, exercise, supplements" in html_1
        assert "Nothing about food, exercise, supplements" in md_1
        assert "Reduce the starting dose" not in html_1
        assert "Reduce the starting dose" not in md_1
        assert "rs999999" in html_1
        assert "rs999999" in md_1



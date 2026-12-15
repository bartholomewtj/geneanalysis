"""Tests for ClinVar clinical findings, limited evidence, carrier coverage, plausibility, and inheritance."""

from __future__ import annotations

import pytest

from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    CarrierCoverage,
    Category,
    ClinicalFinding,
    GenotypeOrigin,
    PanelFinding,
    PanelStatus,
    Provenance,
)
from gene_analyser.recommend import Actionability
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.report import (
    SUPERPOP_TO_GNOMAD_GROUP,
    build_context,
    plain_condition,
    plain_significance,
    population_frequency_text,
    render,
    render_gp_card,
    render_markdown,
)

from ._report_helpers import (
    GNOMAD_CAVEAT,
    LEGACY_CAVEAT,
    RARE_CALIBRATION,
    _plausibility_finding,
)
from ._report_helpers import full_result as full_result
from ._report_helpers import plausibility_result as plausibility_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings
from .rich_fixture import report_settings

HEADING = "Limited evidence (single submitter) - shown because you asked"


def _limited_clinical():
    return ClinicalFinding(
        chrom="1",
        pos=4444,
        ref="A",
        alt="G",
        rsid="rs4444444",
        genotype="0/1",
        zygosity="heterozygous",
        gene="LIMGENE",
        clinical_significance="Pathogenic",
        review_status="criteria_provided,_single_submitter",
        review_stars=1,
        origin=GenotypeOrigin.MEASURED,
        evidence_tier="limited",
    )


class TestLimitedClinicalBlock:
    def test_block_absent_when_no_limited_findings(self, full_result, settings):
        assert HEADING not in render(full_result, settings)
        assert HEADING not in render_markdown(full_result, settings)

    def test_block_present_and_collapsed_when_limited_findings_exist(
        self, full_result, settings
    ):
        result = full_result.model_copy(
            update={"clinical": [*full_result.clinical, _limited_clinical()]}
        )
        html = render(result, settings)
        assert HEADING in html
        start = html.index(HEADING)
        appendix_start = html.rfind(
            '<details class="report-section" id="appendix"', 0, start
        )
        assert appendix_start != -1
        assert " open" not in html[appendix_start:start]
        end = html.index("</details>", start)
        fragment = html[start:end]
        assert "rs4444444" in fragment and "1★" in fragment and "measured" in fragment

    def test_limited_row_is_not_in_evidence_tables(self, full_result, settings):
        result = full_result.model_copy(
            update={"clinical": [*full_result.clinical, _limited_clinical()]}
        )
        context = build_context(result, settings)
        assert context["limited_clinical"][0].rsid == "rs4444444"
        assert all(
            "rs4444444" not in {f.rsid for f in context[k]}
            for k in ("measured_clinical", "imputed_clinical", "artifact_clinical")
        )
        assert all(
            "rs4444444"
            not in {f.rsid for f in s["measured_clinical"] + s["imputed_clinical"]}
            for s in context["categories"]
        )

    def test_recommendations_and_counts_ignore_limited(self, full_result, settings):
        plain = build_context(full_result, settings)
        result = full_result.model_copy(
            update={"clinical": [*full_result.clinical, _limited_clinical()]}
        )
        limited = build_context(result, settings)
        for key in (
            "actionable_count",
            "grade_counts",
            "suppressed_prs",
            "briefing",
            "recommendations",
            "worth_acting_on",
        ):
            assert limited[key] == plain[key]

    def test_markdown_renders_the_block_only_when_nonempty(self, full_result, settings):
        result = full_result.model_copy(
            update={"clinical": [*full_result.clinical, _limited_clinical()]}
        )
        assert HEADING in render_markdown(result, settings)
        assert "<details>" in render_markdown(result, settings)
        assert "rs4444444" in render_markdown(result, settings)

    def test_limited_artifact_is_counted_not_listed(self, full_result, settings):
        finding = _limited_clinical().model_copy(
            update={"artifact_reason": "synthetic artifact"}
        )
        listed = _limited_clinical().model_copy(update={"rsid": "rs-listed"})
        result = full_result.model_copy(
            update={"clinical": [*full_result.clinical, listed, finding]}
        )
        context = build_context(result, settings)
        assert context["limited_artifact_clinical"] == [finding]
        assert context["limited_clinical"] == [listed]
        assert context["artifact_clinical"] == []
        html = render(result, settings)
        assert "rs4444444" not in html
        assert "set aside" in html


class TestCarrierCoverage:
    def _row(self, **kwargs):
        data = dict(
            gene="CFTR",
            condition="Cystic fibrosis",
            inheritance="AR",
            callable=True,
            note="coverage",
            sites_total=2,
            assayed=1,
            imputed=0,
            not_covered=1,
            findings=0,
        )
        data.update(kwargs)
        return CarrierCoverage(**data)

    def test_context_exposes_carrier_coverage(self, full_result, settings):
        row = self._row()
        context = build_context(
            full_result.model_copy(update={"carrier_coverage": [row]}), settings
        )
        assert context["carrier_coverage"] == [row]

    def test_html_renders_coverage_table_without_clear_language(
        self, full_result, settings
    ):
        row = self._row()
        html = render(
            full_result.model_copy(update={"carrier_coverage": [row]}), settings
        )
        assert "Carrier screening: what this array could see" in html
        assert "These are the pathogenic variants ClinVar lists" in html
        assert (
            "Finding nothing at the <strong>assayed</strong> sites says only that those sites were checked"
            in html
        )
        assert "Imputed counts are inferred, not tested." in html
        assert "Sites this run could read" not in html
        assert "Assayed / imputed / not covered" in html
        table = html.split('id="carrier-coverage"', 1)[1]
        assert "clear" not in table.lower() and "negative" not in table.lower()

    def test_uncallable_row_and_viewer_render(self, full_result, settings):
        row = self._row(
            gene="SMN1",
            condition="Spinal muscular atrophy",
            callable=False,
            sites_total=None,
            assayed=None,
            imputed=None,
            not_covered=None,
            note="copy number is not measured",
        )
        result = full_result.model_copy(update={"carrier_coverage": [row]})
        html = render(result, settings)
        assert "cannot be called from an array" in html
        from fastapi.testclient import TestClient

        from gene_analyser.viewer import create_app

        viewer_html = (
            TestClient(create_app("demo", loader=lambda _: result)).get("/").text
        )
        assert "Carrier screening: what this array could see" in viewer_html
        assert "cannot be called from an array" in viewer_html

    def test_landing_lead_does_not_contain_coverage_table(self, full_result, settings):
        html = render(
            full_result.model_copy(update={"carrier_coverage": [self._row()]}), settings
        )
        lead = html.split("<main", 1)[1].split('id="carrier-coverage"', 1)[0]
        assert "Carrier screening: what this array could see" not in lead


class TestClinVarPlainNames:
    """Issue #208: plain-language ClinVar condition names and clean significance in reports."""

    def test_plain_significance_helper(self):
        assert (
            plain_significance("Pathogenic/Pathogenic,_low_penetrance|risk_factor")
            == "Pathogenic/Pathogenic, low penetrance"
        )
        assert "|" not in plain_significance(
            "Pathogenic/Pathogenic,_low_penetrance|risk_factor"
        )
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

        table_start = (
            html.index("Directly genotyped")
            if "Directly genotyped" in html
            else html.index("<table>")
        )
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

        table_start = (
            html.index("Directly genotyped")
            if "Directly genotyped" in html
            else html.index("<table>")
        )
        table_html = html[table_start : html.index("</table>", table_start)]
        assert "|risk_factor" not in table_html
        assert "<td>Pathogenic/Pathogenic, low penetrance</td>" in table_html
        assert "<td>Hereditary hemochromatosis</td>" in table_html
        assert (
            "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2, Hereditary hemochromatosis"
            not in table_html
        )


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
            r
            for r in ctx["worth_acting_on"]
            if r.gene == "ZZZ9" and r.category is RecCategory.CONFIRMATORY
        ]
        assert len(confirm) == 1
        return ctx, confirm[0]

    def test_off_list_confirmatory_is_actionable_via_measured_call(self, off_list_ctx):
        ctx, confirm = off_list_ctx
        assert confirm.actionability is Actionability.ACTIONABLE
        assert confirm.actionability_source == "measured pathogenic call"

    def test_off_list_confirmatory_is_not_in_the_grouped_remainder(self, off_list_ctx):
        ctx, confirm = off_list_ctx
        grouped = [r for _group, items in ctx["grouped_recommendations"] for r in items]
        assert confirm not in grouped

    def test_off_list_confirmatory_reaches_discuss_and_gp_handoff(self, off_list_ctx):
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
        assert markdown.index("## Look into this") < markdown.index(confirm.headline)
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


class TestClinicalPlausibility:
    """Issue #230: show the plausibility the pipeline already knows."""

    def test_common_before_rare_in_look_into_this(self, plausibility_result, settings):
        html = render(plausibility_result, settings)
        acting = html[
            html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")
        ]
        assert acting.index("Bbb syndrome") < acting.index("Aaa syndrome")
        md = render_markdown(plausibility_result, settings)
        m_acting = md[md.index("## Look into this") : md.index("## Worth knowing")]
        assert m_acting.index("Bbb syndrome") < m_acting.index("Aaa syndrome")

    def test_common_before_rare_in_context_ordering(
        self, plausibility_result, settings
    ):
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
            "DDD4",
            "rs2300004",
            "Ddd syndrome",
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
            "HHH8",
            "rs2300008",
            "Hhh syndrome",
            population_af=3.5e-3,
            population_af_source="ClinVar AF_TGP",
        )
        unsourced = _plausibility_finding(
            "III9",
            "rs2300009",
            "Iii syndrome",
            population_af=3.5e-3,
            population_af_source=None,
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
            chrom="2",
            pos=5000,
            ref="C",
            alt="T",
            rsid="rs999999",
            genotype="0/1",
            zygosity="heterozygous",
            gene="MYGENE",
            clinical_significance="Likely_pathogenic",
            review_stars=2,
            origin=GenotypeOrigin.IMPUTED,
            dr2=0.88,
            population_af=1e-5,
            population_af_source="gnomAD v4.1 exomes",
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
            chrom="1",
            pos=i,
            ref="A",
            alt="G",
            rsid=f"rsART{i}",
            genotype="1/1",
            zygosity="homozygous_alt",
            gene=f"GENE{i}",
            clinical_significance="Pathogenic",
            review_stars=2,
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
            chrom="X",
            pos=99,
            ref="A",
            alt="G",
            rsid="rsHEMI",
            genotype="1",
            zygosity="hemizygous",
            gene="XGENE",
            clinical_significance="Pathogenic",
            review_stars=2,
            origin=GenotypeOrigin.MEASURED,
            artifact_reason="hemizygous call at an unrecorded frequency",
        )
        full_result.clinical = [self._artifact(i) for i in range(4)] + [hemi]
        ctx = build_context(full_result, settings)
        assert ctx["homozygous_artifact_count"] == 4
        assert "4 homozygous pathogenic calls were set aside" in render(
            full_result, settings
        )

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

    def test_artifact_rate_summary_survives_artifact_row_cap(
        self, full_result, settings
    ):
        """More artifacts than a reasonable table shows must still count fully."""
        full_result.clinical = [self._artifact(i) for i in range(8)]
        ctx = build_context(full_result, settings)
        assert ctx["homozygous_artifact_count"] == 8
        assert "8 homozygous pathogenic calls were set aside" in render(
            full_result, settings
        )


class TestContinentalFrequency:
    """Issue #289: continental gnomAD AF is display evidence beside the global figure."""

    def test_frequency_text_appends_the_matching_continental_figure(self):
        finding = _plausibility_finding(
            "GENE",
            "rs1",
            "Some condition",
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
            "HHH8",
            "rs2300008",
            "Hhh syndrome",
            population_af=3.5e-3,
            population_af_source="ClinVar AF_TGP",
        )
        unsourced = _plausibility_finding(
            "III9",
            "rs2300009",
            "Iii syndrome",
            population_af=3.5e-3,
            population_af_source=None,
        )
        with_groups = _plausibility_finding(
            "GENE",
            "rs1",
            "Some condition",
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
            "GENE",
            "rs1",
            "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012},
        )
        expected = "0.0035 (gnomAD v4.1 exomes)"
        assert population_frequency_text(finding, None) == expected
        assert population_frequency_text(finding, "fin") == expected
        empty = _plausibility_finding(
            "GENE",
            "rs2",
            "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
        )
        assert population_frequency_text(empty, "nfe") == expected

    def test_eur_maps_to_the_non_finnish_european_group_and_names_it(self):
        assert SUPERPOP_TO_GNOMAD_GROUP["EUR"] == "nfe"
        finding = _plausibility_finding(
            "GENE",
            "rs1",
            "Some condition",
            population_af=0.0035,
            population_af_source="gnomAD v4.1 exomes",
            population_af_by_group={"nfe": 0.012},
        )
        text = population_frequency_text(finding, SUPERPOP_TO_GNOMAD_GROUP["EUR"])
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
        assert (
            "Inheritance: autosomal recessive (ClinGen gene-disease validity (Definitive))"
            in gp_card
        )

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

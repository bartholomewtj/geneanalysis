"""Tests for report section architecture, categories, display lanes, folds, and plain-language copy."""

from __future__ import annotations

import re

from gene_analyser import recommend
from gene_analyser import report as report_module
from gene_analyser.models import (
    AnalysisResult,
    Category,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
)
from gene_analyser.recommend import (
    GRADE_RANK,
    Actionability,
    EvidenceGrade,
    Recommendation,
)
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.report import (
    ANCESTRY_REPORT_HEADING,
    CARRIER_REPORT_HEADING,
    HAPLOGROUP_SECTION,
    QUALITY_VERDICT_OK,
    REPORT_BODY_ORDER,
    build_context,
    plain_condition,
    render,
    render_card,
    render_markdown,
    short_gap_reason,
)

from ._report_helpers import (
    _assert_no_external_requests,
    _story_finding,
)
from ._report_helpers import full_result as full_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings
from .rich_fixture import (
    html_section_ids,
    report_settings,
    rich_result,
)


class TestCategoryFirst:
    def test_every_category_renders(self, provenance, settings):
        html = render(AnalysisResult(provenance=provenance), settings)
        md = render_markdown(AnalysisResult(provenance=provenance), settings)
        assert "<h3>Data quality</h3>" in html
        assert "## Appendix" in md
        assert "<summary>Data quality</summary>" in md
        assert not any(
            line == "## Data quality"
            for line in md.splitlines()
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
        cancer_html = (
            after_cancer.split("<h2>")[0]
            if "<h2>" in after_cancer
            else after_cancer.split("</section>")[0]
        )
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

    def test_unmatched_trait_renders_in_unsorted_appendix_after_body(
        self, provenance, settings
    ):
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
            rest = md[start + len(heading) :]
            nxt = re.search(r"^## (?!#)", rest, re.M)
            slice_ = rest[: nxt.start()] if nxt else rest
            assert "Mean FA in the splenium of the corpus callosum" not in slice_

        ctx = build_context(res, settings)
        for rec in ctx["worth_acting_on"]:
            assert "Mean FA in the splenium of the corpus callosum" not in (
                rec.title or ""
            )
            assert "Mean FA in the splenium of the corpus callosum" not in (
                rec.citation or ""
            )
        for rec in ctx["genetic_recommendations"]:
            assert "Mean FA in the splenium of the corpus callosum" not in (
                rec.title or ""
            )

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


class TestActionabilitySplit:
    """Issue #46: a short 'Look into this' block above the existing sections.

    `worth_acting_on` and the grouped remainder must partition
    `recommendations` exactly, and the two must not be silently reordered.
    """

    def test_nothing_goes_missing(self, full_result, settings):
        ctx = build_context(full_result, settings)
        grouped_total = sum(len(items) for _, items in ctx["grouped_recommendations"])
        extra_profile_items = len(
            [r for r in ctx["medication_actions"] if r not in ctx["worth_acting_on"]]
        )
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

    def test_medication_actions_lead_under_their_own_heading(
        self, full_result, settings
    ):
        """Issue #70 item 3: actionable items about a drug being taken now
        come first, under a heading, in both formats; the two blocks
        partition `worth_acting_on` in its original order."""
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        ctx = build_context(full_result, settings)
        assert ctx["medication_actions"]
        assert ctx["quality_actions"] + ctx["other_actions"] == [
            r
            for r in ctx["worth_acting_on"]
            if r.category is not RecCategory.CURRENT_MEDICATIONS
        ]
        assert [
            r for r in ctx["medication_actions"] if r in ctx["worth_acting_on"]
        ] == [
            r
            for r in ctx["worth_acting_on"]
            if r.category is RecCategory.CURRENT_MEDICATIONS
        ]
        assert all(
            r.category is RecCategory.CURRENT_MEDICATIONS
            for r in ctx["medication_actions"]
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
        grouped_items = [
            r for _, items in ctx["grouped_recommendations"] for r in items
        ]
        assert unmatched_items[0] not in grouped_items
        html = render(full_result, settings)
        assert (
            html.count("Some medications did not match a pharmacogenomic result") == 1
        )

    def test_no_medications_means_no_medication_heading(self, full_result, settings):
        full_result.profile = None
        ctx = build_context(full_result, settings)
        assert ctx["medication_actions"] == []
        assert ctx["quality_actions"] + ctx["other_actions"] == ctx["worth_acting_on"]
        assert "Touching a medication" not in render(full_result, settings)

    def test_worth_acting_on_precedes_everything_else(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        assert html.index("<h2>Look into this</h2>") < html.index(
            "<h2>Worth knowing</h2>"
        )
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
                sample_id="s",
                source="AncestryDNA",
                heterozygous_mt_count=5,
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

    def test_actionability_source_is_escaped_in_markdown(
        self, full_result, settings, monkeypatch
    ):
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

    def test_guideline_section_renders_with_distinct_markup(
        self, full_result, settings
    ):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        assert "Screening that applies to your age and sex" in html
        assert 'class="guideline-box"' in html
        assert 'class="badge guideline"' in html
        assert "not from your DNA" in html
        assert "Nothing in this section came from your DNA." in html
        guidelines_start = html.index(
            "<h3>Screening that applies to your age and sex</h3>"
        )
        guidelines_end = html.index("<h3>", guidelines_start + 1)
        guideline_slice = html[guidelines_start:guidelines_end]
        assert "age and sex based" in guideline_slice
        assert 'class="badge high"' not in guideline_slice
        assert ">established<" not in guideline_slice
        assert "Ask your GP whether this program applies to you." in guideline_slice
        assert "Book a free screening mammogram" not in html

    def test_guideline_section_appears_after_genetic_recommendations(
        self, full_result, settings
    ):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        assert html.index("Look into this") < html.index(
            "Screening that applies to your age and sex"
        )

    def test_no_guideline_titles_inside_worth_acting_on(self, full_result, settings):
        full_result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        html = render(full_result, settings)
        worth_start = html.index("<h2>Look into this</h2>")
        guidelines_start = html.index(
            "<h3>Screening that applies to your age and sex</h3>"
        )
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
        extra_profile_items = len(
            [r for r in ctx["medication_actions"] if r not in ctx["worth_acting_on"]]
        )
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
        assert len(ctx["genetic_recommendations"]) + len(
            ctx["guideline_recommendations"]
        ) == len(ctx["recommendations"])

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

    def test_hfe_het_is_in_worth_acting_on_by_measured_call(
        self, full_result, settings
    ):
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

    def test_hfe_homozygous_alt_is_in_worth_acting_on_by_measured_call(
        self, full_result, settings
    ):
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
        acting = html[
            html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")
        ]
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
        acting = html[
            html.index("<h2>Look into this</h2>") : html.index("<h2>Worth knowing</h2>")
        ]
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
        assert (
            "That is not an all-clear — this catalogue does not test every variant."
            in html
        )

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
        assert (
            len(ctx["drug_index_lead"]) < len(ctx["drug_index"])
            or len(ctx["drug_index"]) <= 3
        )

    def test_lead_count_does_not_treat_gaps_as_advice(self, full_result, settings):
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text in (html, markdown):
            assert "matched a curated list of things that can be acted on" not in text
            assert (
                "to mention" in text
                or "Nothing here is a conversation this week" in text
            )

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
        assert (
            "No polygenic scores are reportable" in markdown
            or "No polygenic scores met" in markdown
        )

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

    def test_discuss_heading_shows_without_current_medications(
        self, full_result, settings
    ):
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

    def test_lead_does_not_open_with_gap_count_or_grade_table(
        self, full_result, settings
    ):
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
        md_table = (
            md_gaps.split("<details>")[0]
            if "<details>" in md_gaps
            else md_gaps.split("\n## ")[0]
        )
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
        how = markdown[markdown.index("<summary>How this report was made</summary>") :]
        assert lead in how

    def test_genotype_cards_open_behind_a_summary(self, full_result, settings):
        full_result.panel = [
            _story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])
        ]
        html = render(full_result, settings)
        assert 'id="chapter-nutrition"' in html
        section = html[html.index('id="chapter-nutrition"') :]
        inner = section[: section.index("</details>")]
        assert "<summary>" in inner
        assert inner.index("<summary>") < inner.index("Story SNP")
        assert html.index("<h2>Look into this</h2>") < html.index(
            'id="chapter-nutrition"'
        )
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
            conditions=[
                "inborn genetic diseases",
                "Specific syndrome name",
                "not specified",
            ],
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
        assert any(
            "VKORC1 (increased warfarin sensitivity (one copy))" in s for s in sentences
        )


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
        assert body_cats.index(Category.CANCER) < body_cats.index(Category.HEART_BLOOD)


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

        for match in re.finditer(
            r'<details class="report-section" id="([^"]+)"([^>]*)>', html
        ):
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

    def test_genotype_card_renders_in_its_own_chapter_fold_only(
        self, full_result, settings
    ):
        full_result.panel = [
            _story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])
        ]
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
        assert html.index("<h2>Look into this</h2>") < html.index(
            '<section id="drug-index">'
        )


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
        for k in (
            "quality_tiles",
            "imputation_rows",
            "imputation_dr2_note",
            "ancestry_lines",
            "mt_qc_lines",
        ):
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

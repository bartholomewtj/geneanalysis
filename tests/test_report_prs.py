"""Tests for polygenic risk score gating, sex applicability, absolute risk, and presentation."""

from __future__ import annotations

import re

import pytest

from gene_analyser import recommend
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
)
from gene_analyser.report import (
    build_context,
    render,
    render_markdown,
)

from ._report_helpers import full_result as full_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings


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

        (low_weight,) = [p for p in full_result.prs if p.pgs_id == "PGS000765"]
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

    def test_absent_percentile_does_not_trigger_the_warning(
        self, full_result, settings
    ):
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
        assert (
            "<tr><th>Trait</th><th>Rank</th><th>Models</th><th>Coverage</th><th>Coverage confidence</th></tr>"
            in html
        )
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
            tr
            for tr in re.findall(r"<tr>[\s\S]*?</tr>", metabolism_html)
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
        assert (
            html.count(
                "Mention it at a GP visit only if you already talk about this condition."
            )
            == 1
        )
        assert (
            "<tr><th>Trait</th><th>Rank</th><th>Models</th><th>Chapter</th></tr>"
            in poly_block
        )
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

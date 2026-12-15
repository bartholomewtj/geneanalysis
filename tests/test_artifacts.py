"""Tests for the implausible-homozygote check.

The first run against a real AncestryDNA export returned six pathogenic
findings that were homozygous calls for variants with no recorded population
frequency at all (gene names scrubbed per the #52 rule; fixtures below use
synthetic stand-ins). Nobody is homozygous for several distinct ultra-rare
pathogenic variants and healthy. Without this check the report handed someone
a list of severe diagnoses assembled from array noise, each labelled with
ClinVar's own multi-submitter confidence.

Issue #59 removed the no-frequency half of that rule: AF_EXAC/AF_TGP/AF_ESP
are sparsely populated legacy annotations, so their absence usually means
unannotated rather than rare, and treating it as rarity silently deleted real
findings (five of the original six, the mitochondrial call already exempted
by #58). The
check now fires only on an *annotated* frequency below the floor; an
unannotated homozygous call is reported instead, with a frequency-unknown
caveat and a capped confidence (see `frequency_unknown_caveat` and
`ClinicalFinding.confidence`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser.clinvar import (
    MIN_PLAUSIBLE_HEMIZYGOTE_AF,
    MIN_PLAUSIBLE_HOMOZYGOTE_AF,
    MIN_PLAUSIBLE_HOMOZYGOTE_RATE,
    frequency_unknown_caveat,
    implausible_homozygote,
)
from gene_analyser.config import Settings
from gene_analyser.gnomad import PopulationFrequency
from gene_analyser.models import (
    AnalysisResult,
    ClinicalFinding,
    Confidence,
    GenotypeOrigin,
    Provenance,
)
from gene_analyser.recommend import Category, EvidenceGrade, from_clinical
from gene_analyser.report import build_context, render, render_markdown


def finding(**overrides) -> ClinicalFinding:
    base = dict(
        rsid="rs121913357",
        chrom="7",
        pos=140_753_336,
        ref="A",
        alt="T",
        genotype="1/1",
        zygosity="homozygous_alt",
        gene="BRAF",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["Noonan syndrome"],
        clinvar_variation_id="177775",
        origin=GenotypeOrigin.MEASURED,
        artifact_reason="implausible homozygote",
    )
    return ClinicalFinding(**{**base, **overrides})


class TestImplausibleHomozygote:
    def test_homozygote_with_no_recorded_frequency_is_not_flagged(self):
        """Issue #59: an unannotated frequency is unknown, not rare — the
        check must not fire on it."""
        assert implausible_homozygote("homozygous_alt", None) is None

    def test_homozygote_below_the_threshold_is_flagged(self):
        assert implausible_homozygote("homozygous_alt", 1e-5)

    def test_common_variant_homozygote_is_fine(self):
        """Plenty of people are homozygous for common risk alleles."""
        assert implausible_homozygote("homozygous_alt", 0.25) is None

    def test_threshold_boundary(self):
        assert (
            implausible_homozygote("homozygous_alt", MIN_PLAUSIBLE_HOMOZYGOTE_AF)
            is None
        )
        assert implausible_homozygote("homozygous_alt", MIN_PLAUSIBLE_HOMOZYGOTE_AF / 2)

    def test_heterozygote_is_never_flagged(self):
        """At frequency af, heterozygotes are orders of magnitude likelier."""
        assert implausible_homozygote("heterozygous", None) is None
        assert implausible_homozygote("heterozygous", 1e-9) is None

    def test_reason_explains_the_arithmetic(self):
        reason = implausible_homozygote("homozygous_alt", 1e-5)
        assert "genotyping error" in reason or "misread" in reason

    def test_homoplasmic_is_never_flagged(self):
        """No Hardy-Weinberg expectation for mitochondrial DNA at all."""
        assert implausible_homozygote("homoplasmic", None) is None
        assert implausible_homozygote("homoplasmic", 1e-9) is None

    def test_hemizygous_uses_frequency_not_frequency_squared(self):
        """A single copy means the expected rate is af, not af^2."""
        assert implausible_homozygote("hemizygous", 1e-4) is None
        assert implausible_homozygote("hemizygous", MIN_PLAUSIBLE_HEMIZYGOTE_AF) is None

    def test_hemizygous_below_the_floor_is_flagged(self):
        assert implausible_homozygote("hemizygous", MIN_PLAUSIBLE_HEMIZYGOTE_AF / 2)
        assert implausible_homozygote("hemizygous", None)


def surveyed(**overrides) -> PopulationFrequency:
    """A gnomAD row, defaulting to v4.1 exomes' real allele number."""
    base = dict(af=5e-4, an=1_400_000, nhomalt=40, label="gnomAD v4.1 exomes")
    return PopulationFrequency(**{**base, **overrides})


class TestMeasuredHomozygoteRate:
    """Issue #21: where gnomAD counted homozygotes, the count decides.

    `nhomalt` is an observation, af^2 is a prediction, and the prediction is
    wrong in a specific direction — it assumes random mating, which is exactly
    what a founder or population-specific pathogenic allele violates. Those are
    the variants this check meets most often, and the af^2 rule deletes their
    real homozygotes.
    """

    def test_the_rate_floor_is_derived_from_the_frequency_floor(self):
        """Issue #25: a threshold and the one it mirrors must not be separate
        literals — those drifted to 0.5 against 0.8 and nothing noticed.
        Loosening the frequency floor has to loosen the rate floor with it."""
        assert MIN_PLAUSIBLE_HOMOZYGOTE_RATE == MIN_PLAUSIBLE_HOMOZYGOTE_AF**2

    def test_counted_homozygotes_rescue_a_call_the_frequency_rejects(self):
        """The headline case. af=5e-4 is below the floor, so today this call is
        flagged and the finding disappears — but gnomAD watched 700,000 people
        and saw 40 of them carry it in two copies."""
        assert (
            implausible_homozygote(
                "homozygous_alt", 5e-4, surveyed=surveyed(nhomalt=40)
            )
            is None
        )

    def test_the_message_names_the_measurement_not_hardy_weinberg(self):
        reason = implausible_homozygote(
            "homozygous_alt", 0.2, surveyed=surveyed(nhomalt=1, an=4_000_000)
        )
        assert reason
        assert "gnomAD" in reason
        assert "Hardy-Weinberg" not in reason

    def test_it_is_a_rate_comparison_not_a_nonzero_test(self):
        """The same single observed homozygote is plausible in a survey too
        small to have found more, and implausible in one large enough that it
        should have. Pins that this is not `if nhomalt > 0: return None`."""
        assert (
            implausible_homozygote(
                "homozygous_alt", 0.2, surveyed=surveyed(nhomalt=1, an=1_400_000)
            )
            is None
        )
        assert implausible_homozygote(
            "homozygous_alt", 0.2, surveyed=surveyed(nhomalt=1, an=4_000_000)
        )

    def test_rate_threshold_boundary(self):
        """Mirrors `test_threshold_boundary`: at the floor is plausible."""
        people = 4_000_000
        at_floor = round(MIN_PLAUSIBLE_HOMOZYGOTE_RATE * people)
        assert (
            implausible_homozygote(
                "homozygous_alt",
                0.2,
                surveyed=surveyed(nhomalt=at_floor, an=people * 2),
            )
            is None
        )
        assert implausible_homozygote(
            "homozygous_alt",
            0.2,
            surveyed=surveyed(nhomalt=at_floor - 1, an=people * 2),
        )

    def test_zero_homozygotes_observed_does_not_flag_a_plausible_call(self):
        """The half of issue #21 deliberately not implemented, and the guard
        that keeps it from creeping back in. gnomAD is 730,947 people; a
        variant sitting exactly at the plausible rate yields 0.73 expected
        homozygotes there, so seeing none happens 48% of the time to calls
        this check considers fine. Acting on it would be issue #59's bug with
        a better survey behind it."""
        assert (
            implausible_homozygote(
                "homozygous_alt", 0.002, surveyed=surveyed(af=0.002, nhomalt=0)
            )
            is None
        )

    def test_zero_homozygotes_still_corroborates_a_rare_frequency(self):
        """Where the frequency floor already fires, nothing changes — the
        existing Hardy-Weinberg message stands."""
        reason = implausible_homozygote(
            "homozygous_alt", 1e-5, surveyed=surveyed(af=1e-5, nhomalt=0)
        )
        assert reason
        assert "Hardy-Weinberg" in reason

    def test_unrecorded_nhomalt_falls_through_to_the_frequency(self):
        """`.` in the table is not `0` and is not a count of anything."""
        reason = implausible_homozygote(
            "homozygous_alt", 5e-4, surveyed=surveyed(nhomalt=None)
        )
        assert reason
        assert "Hardy-Weinberg" in reason

    def test_no_gnomad_row_is_exactly_todays_behaviour(self):
        assert implausible_homozygote("homozygous_alt", 5e-4, surveyed=None)
        assert implausible_homozygote("homozygous_alt", 0.2, surveyed=None) is None
        assert implausible_homozygote("homozygous_alt", None, surveyed=None) is None

    def test_other_zygosities_ignore_the_count_entirely(self):
        """nhomalt counts homozygotes; it says nothing about one copy."""
        clears_the_floor = surveyed(nhomalt=500)
        assert (
            implausible_homozygote("heterozygous", 1e-9, surveyed=clears_the_floor)
            is None
        )
        assert (
            implausible_homozygote("homoplasmic", 1e-9, surveyed=clears_the_floor)
            is None
        )
        assert implausible_homozygote("hemizygous", 1e-9, surveyed=clears_the_floor)

    def test_an_of_zero_does_not_divide_by_zero(self):
        """A count with nothing to divide it by is not a rate. Falls through
        to the frequency, which here rejects it."""
        reason = implausible_homozygote(
            "homozygous_alt", 1e-5, surveyed=surveyed(af=1e-5, an=0, nhomalt=3)
        )
        assert reason
        assert "Hardy-Weinberg" in reason


class TestFrequencyUnknownCaveat:
    """Issue #59: the caveat that replaces the old rejection for unannotated
    homozygous calls."""

    def test_unannotated_homozygote_gets_a_caveat(self):
        assert frequency_unknown_caveat("homozygous_alt", None)

    def test_annotated_homozygote_gets_no_caveat(self):
        assert frequency_unknown_caveat("homozygous_alt", 1e-5) is None

    def test_zero_is_an_annotation_not_an_absence(self):
        """Guards against a `not population_af` truthiness bug."""
        assert frequency_unknown_caveat("homozygous_alt", 0.0) is None

    def test_heterozygous_gets_no_caveat(self):
        assert frequency_unknown_caveat("heterozygous", None) is None

    def test_hemizygous_gets_no_caveat(self):
        """Hemizygous with an unknown frequency is still an artifact (#58),
        not a caveated finding."""
        assert frequency_unknown_caveat("hemizygous", None) is None


class TestConfidence:
    def test_suspected_artifact_is_unreliable(self):
        assert finding().confidence is Confidence.UNRELIABLE

    def test_clinvar_stars_do_not_rescue_it(self):
        """Review status describes the variant, not whether the array read it right."""
        assert finding(review_stars=4).confidence is Confidence.UNRELIABLE

    def test_a_clean_call_is_unaffected(self):
        assert (
            finding(artifact_reason=None, review_stars=3).confidence is Confidence.HIGH
        )

    def test_frequency_caveat_caps_high_to_moderate(self):
        assert (
            finding(
                artifact_reason=None,
                review_stars=3,
                frequency_caveat="unknown frequency",
            ).confidence
            is Confidence.MODERATE
        )

    def test_frequency_caveat_does_not_raise_a_weak_call(self):
        """The cap only touches HIGH; it must not raise a weak call."""
        assert (
            finding(
                artifact_reason=None,
                review_stars=1,
                frequency_caveat="unknown frequency",
            ).confidence
            is Confidence.LOW
        )


class TestRecommendations:
    def test_artifact_does_not_become_a_confirmatory_test(self):
        """Sending someone to clinical genetics over a misread call is the harm."""
        out = from_clinical([finding()])
        assert all(r.category is not Category.CONFIRMATORY for r in out)

    def test_artifact_is_reported_as_data_quality(self):
        out = from_clinical([finding()])
        assert len(out) == 1
        assert out[0].category is Category.DATA_QUALITY
        assert out[0].grade is EvidenceGrade.INSUFFICIENT

    def test_action_is_explicitly_no_action(self):
        assert "No action" in from_clinical([finding()])[0].action

    def test_artifact_generates_no_family_recommendation(self):
        """Raising a probable artifact with relatives causes distress for nothing."""
        out = from_clinical([finding(zygosity="homozygous_alt")])
        assert all(r.category is not Category.FAMILY for r in out)

    def test_a_clean_finding_still_recommends_confirmation(self):
        out = from_clinical([finding(artifact_reason=None)])
        assert any(r.category is Category.CONFIRMATORY for r in out)

    def test_frequency_caveat_still_recommends_confirmation(self):
        """The regression that matters: an unannotated homozygote must not be
        pushed to DATA_QUALITY / no action."""
        out = from_clinical(
            [finding(artifact_reason=None, frequency_caveat="unknown frequency")]
        )
        assert any(r.category is Category.CONFIRMATORY for r in out)

    def test_frequency_caveat_text_reaches_the_recommendation(self):
        out = from_clinical(
            [
                finding(
                    artifact_reason=None,
                    frequency_caveat="unknown frequency caveat text",
                )
            ]
        )
        confirmatory = next(r for r in out if r.category is Category.CONFIRMATORY)
        assert "unknown frequency caveat text" in confirmatory.caveats


class TestReportSeparation:
    @pytest.fixture
    def settings(self, tmp_path: Path) -> Settings:
        return Settings(data_dir=tmp_path / "d", results_dir=tmp_path / "r")

    @pytest.fixture
    def result(self) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[
                finding(),
                finding(
                    rsid="rs1799945",
                    gene="HFE",
                    zygosity="heterozygous",
                    artifact_reason=None,
                    population_af=0.1,
                ),
            ],
        )

    def test_artifacts_are_excluded_from_the_findings_table(self, result, settings):
        context = build_context(result, settings)
        assert [c.rsid for c in context["measured_clinical"]] == ["rs1799945"]
        assert [c.rsid for c in context["artifact_clinical"]] == ["rs121913357"]

    def test_frequency_caveat_finding_lands_in_measured_not_artifact(self, settings):
        caveated = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[
                finding(
                    artifact_reason=None,
                    frequency_caveat="unknown frequency",
                )
            ],
        )
        context = build_context(caveated, settings)
        assert [c.rsid for c in context["measured_clinical"]] == ["rs121913357"]
        assert context["artifact_clinical"] == []

    def test_both_formats_name_them_as_artifacts(self, result, settings):
        for text in (render(result, settings), render_markdown(result, settings)):
            assert "artifact" in text.lower()

    def test_the_real_finding_still_appears(self, result, settings):
        assert "rs1799945" in render_markdown(result, settings)

    def test_no_artifact_section_when_there_are_none(self, settings):
        clean = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[finding(artifact_reason=None, zygosity="heterozygous")],
        )
        assert (
            "probable genotyping artifact"
            not in render_markdown(clean, settings).lower()
        )

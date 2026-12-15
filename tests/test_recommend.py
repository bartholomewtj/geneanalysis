"""Tests for the recommendation engine.

This module decides what a reader is told to *do*, so the tests are mostly
guardrails rather than examples: that nothing unsourced can be emitted, that a
polygenic association can never be dressed up as guideline-grade evidence, and
that an absent result is never presented as a normal one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from gene_analyser import pgx, recommend
from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    ClinicalFinding,
    GenotypeOrigin,
    PgxFinding,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
    SourceKind,
)
from gene_analyser.recommend import (
    MIN_HET_MT_LEAD,
    Actionability,
    Category,
    EvidenceGrade,
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


def clinical(**overrides) -> ClinicalFinding:
    base = dict(
        rsid="rs1801133",
        chrom="1",
        pos=11_856_378,
        ref="G",
        alt="A",
        genotype="0/1",
        zygosity="heterozygous",
        gene="MTHFR",
        clinical_significance="Pathogenic",
        review_stars=3,
        conditions=["Homocystinuria"],
        clinvar_variation_id="VCV000003520",
        origin=GenotypeOrigin.MEASURED,
    )
    return ClinicalFinding(**{**base, **overrides})


def prs(**overrides) -> PRSFinding:
    base = dict(
        pgs_id="PGS000125",
        trait="Type 2 diabetes",
        score=1.0,
        percentile=97.0,
        ancestry_used="EUR",
        variants_matched=80,
        variants_total=80,
        weight_mass_coverage=1.0,
        effective_coverage=1.0,
        origin=GenotypeOrigin.MEASURED,
    )
    return PRSFinding(**{**base, **overrides})


class TestSourcingGuarantee:
    """An unsourced recommendation is the failure this module exists to prevent."""

    def test_source_and_citation_are_required_fields(self):
        with pytest.raises(ValidationError):
            recommend.Recommendation(
                title="t",
                action="a",
                rationale="r",
                category=Category.SCREENING,
                grade=EvidenceGrade.PRELIMINARY,
            )

    def test_every_generated_recommendation_names_a_source(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s",
                source="AncestryDNA",
                heterozygous_mt_count=3,
                build_detected=True,
            ),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate",
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number invisible",
                    drugs=["codeine"],
                ),
            ],
        )
        recommendations = recommend.build(result, settings)
        assert recommendations
        for r in recommendations:
            assert r.source.strip()
            assert r.citation.strip()


class TestPolygenicCeiling:
    """A population association must never be presented as guideline evidence."""

    def test_polygenic_never_reaches_established(self, settings):
        for percentile in (0.5, 5.0, 95.0, 99.9):
            for ancestry in ("EUR", None):
                out = recommend.from_prs(
                    [prs(percentile=percentile, ancestry_used=ancestry)], settings
                )
                for r in out:
                    assert r.grade is not EvidenceGrade.ESTABLISHED

    def test_unmatched_percentile_drops_to_insufficient(self, settings):
        out = recommend.from_prs([prs(ancestry_used=None)], settings)
        assert out[0].grade is EvidenceGrade.INSUFFICIENT

    def test_matched_percentile_is_preliminary(self, settings):
        out = recommend.from_prs([prs(ancestry_used="EUR")], settings)
        assert out[0].grade is EvidenceGrade.PRELIMINARY

    def test_mid_range_score_produces_nothing(self, settings):
        """A 60th-percentile score is not a finding; listing it manufactures concern."""
        assert recommend.from_prs([prs(percentile=60.0)], settings) == []
        assert recommend.from_prs([prs(percentile=40.0)], settings) == []

    def test_both_tails_are_raised(self, settings):
        assert recommend.from_prs([prs(percentile=96.0)], settings)
        assert recommend.from_prs([prs(percentile=4.0)], settings)

    def test_absent_percentile_produces_nothing(self, settings):
        assert recommend.from_prs([prs(percentile=None)], settings) == []

    def test_withheld_scores_do_not_reappear(self, settings):
        """A score withheld from the report must not route around the gate here."""
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[prs(percentile=99.0, weight_mass_coverage=0.3)],
        )
        assert recommend.build(result, settings) == []


class TestPharmacogenomics:
    def test_measured_non_normal_level_a_is_established(self):
        """established is for this phenotype's CPIC Level A pair, not any measured call."""
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    cpic_level_a_drugs=["clopidogrel"],
                )
            ]
        )
        assert out[0].grade is EvidenceGrade.ESTABLISHED
        assert "clopidogrel" in out[0].rationale
        assert "CPIC" in out[0].citation

    def test_measured_star1_is_not_established(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*1",
                    phenotype="Normal Metabolizer",
                    cpic_level_a_drugs=["clopidogrel"],
                    drugs=["clopidogrel"],
                )
            ]
        )
        assert out[0].grade is not EvidenceGrade.ESTABLISHED

    def test_normal_metabolizer_does_not_lead_established(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*1",
                    phenotype="Normal Metabolizer",
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="SLCO1B1",
                    diplotype="*5/*5",
                    phenotype="Poor Function",
                    cpic_level_a_drugs=["simvastatin"],
                ),
            ],
        )
        out = recommend.build(result, settings)
        grades = {r.finding_ref: r.grade for r in out}
        assert grades["CYP2C19"] is not EvidenceGrade.ESTABLISHED
        assert grades["SLCO1B1"] is EvidenceGrade.ESTABLISHED
        pgx_recs = [r for r in out if r.category is Category.PHARMACOGENOMIC]
        assert pgx_recs[0].finding_ref == "SLCO1B1"

    def test_measured_call_without_level_a_is_not_established(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ]
        )
        assert out[0].grade is not EvidenceGrade.ESTABLISHED
        assert "CPIC Level A" not in out[0].rationale
        assert "practice guideline" in out[0].citation.lower()

    def test_imputed_call_is_downgraded(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    origin=GenotypeOrigin.IMPUTED,
                    cpic_level_a_drugs=["clopidogrel"],
                )
            ]
        )
        assert out[0].grade is EvidenceGrade.PRELIMINARY
        assert out[0].grade is not EvidenceGrade.ESTABLISHED

    def test_uncallable_gene_is_reported_not_skipped(self):
        """Silence would read as a normal result, which is the whole hazard."""
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number is invisible",
                    drugs=["codeine", "tamoxifen"],
                )
            ]
        )
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert "not a normal result" in " ".join(out[0].caveats).lower()

    def test_uncallable_gene_carries_no_dosing_advice(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number is invisible",
                    drugs=["codeine"],
                )
            ]
        )
        assert "dedicated pharmacogenomic testing" in out[0].action

    def test_uncallable_single_drug_uses_is_being_prescribed(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP3A4", uncallable_reason="no call", drugs=["quetiapine"]
                )
            ]
        )
        assert "if quetiapine is being prescribed" in out[0].meaning
        assert "are being prescribed" not in out[0].meaning

    def test_uncallable_several_drugs_keep_are_being_prescribed(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="NAT2",
                    uncallable_reason="no call",
                    drugs=["hydralazine", "isoniazid"],
                )
            ]
        )
        assert "are being prescribed" in out[0].meaning

    def test_advice_defers_to_a_prescriber(self):
        out = recommend.from_pgx(
            [PgxFinding(gene="CYP2C19", diplotype="*1/*2", phenotype="Intermediate")]
        )
        caveats = " ".join(out[0].caveats).lower()
        assert "not a reason to change an existing medication" in caveats

    def test_gene_with_no_call_at_all_is_skipped(self):
        assert recommend.from_pgx([PgxFinding(gene="CYP2C9")]) == []

    def test_coverage_refused_gene_reports_insufficient_with_coverage_reason(self):
        """Issue #40: a gene refused by the star-allele coverage audit goes
        through the same uncallable_reason path as a structural refusal."""
        reason = (
            "1 of the 2 positions that define CYP2C19's star alleles were not "
            "observed in this input (rs28399504). This is an absence of "
            "evidence, not evidence of a normal result."
        )
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    uncallable_reason=reason,
                    drugs=["clopidogrel"],
                    defining_positions_total=2,
                    defining_positions_missing=1,
                )
            ]
        )
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert out[0].rationale == reason
        assert "not a normal result" in " ".join(out[0].caveats).lower()


class TestClinical:
    def test_confirmation_is_the_action(self):
        out = recommend.from_clinical([clinical()])
        assert "accredited" in out[0].action.lower()
        assert out[0].category is Category.CONFIRMATORY

    def test_heterozygous_call_adds_a_family_recommendation(self):
        out = recommend.from_clinical([clinical(zygosity="heterozygous")])
        assert any(r.category is Category.FAMILY for r in out)

    def test_homozygous_call_has_no_family_recommendation(self):
        out = recommend.from_clinical([clinical(zygosity="homozygous_alt")])
        assert not any(r.category is Category.FAMILY for r in out)

    def test_imputed_finding_emits_no_confirmatory_or_family_rec(self):
        """#30 C: imputed P/LP stay as clinical rows, not as confirmatory recs."""
        finding = clinical(origin=GenotypeOrigin.IMPUTED)
        out = recommend.from_clinical([finding])
        assert out == []
        assert not any(r.category is Category.CONFIRMATORY for r in out)
        assert not any(r.category is Category.FAMILY for r in out)

    def test_measured_finding_still_emits_confirmatory(self):
        out = recommend.from_clinical([clinical(origin=GenotypeOrigin.MEASURED)])
        assert any(r.category is Category.CONFIRMATORY for r in out)
        assert "accredited" in out[0].action.lower()

    def test_imputed_and_measured_split_in_assembler(self, settings):
        imputed = clinical(
            rsid="rs111",
            origin=GenotypeOrigin.IMPUTED,
            clinvar_variation_id="VCV000000111",
        )
        measured = clinical(
            rsid="rs222",
            origin=GenotypeOrigin.MEASURED,
            clinvar_variation_id="VCV000000222",
        )
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[imputed, measured],
        )
        assert result.clinical == [imputed, measured]
        out = recommend.build(result, settings)
        confirmatory = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirmatory) == 1
        assert confirmatory[0].finding_ref == "rs222"
        assert all(r.finding_ref != "rs111" for r in out)

    def test_penetrance_caveat_is_always_present(self):
        """ "Pathogenic" is routinely read as "will develop"; it does not mean that."""
        out = recommend.from_clinical([clinical()])
        assert any("penetrance" in c.lower() for c in out[0].caveats)

    def test_low_star_finding_is_not_supported_grade(self):
        out = recommend.from_clinical([clinical(review_stars=1)])
        assert out[0].grade is EvidenceGrade.PRELIMINARY

    def test_raw_clndn_list_is_not_the_recommendation(self):
        """Demo rs334 dumps Beta-thalassemia / methemoglobinemia as CLNDN.

        The finding is gene + zygosity + ClinVar ID, not that disease list
        treated as a diagnosis (#29).
        """
        finding = clinical(
            rsid="rs334",
            gene="HBB",
            chrom="11",
            pos=5_248_232,
            ref="A",
            alt="T",
            zygosity="heterozygous",
            clinical_significance="Pathogenic",
            conditions=[
                "Beta-thalassemia HBB/LCRB",
                "METHEMOGLOBINEMIA,  BETA TYPE",
            ],
            clinvar_variation_id="VCV000000007",
        )
        out = recommend.from_clinical([finding])
        assert out
        for rec in out:
            blob = f"{rec.title}\n{rec.rationale}"
            assert "Beta-thalassemia" not in blob
            assert "METHEMOGLOBINEMIA" not in blob
            assert "HBB" in blob
            assert (
                "heterozygous" in blob.lower()
                or rec.category is not Category.CONFIRMATORY
            )
            assert "VCV000000007" in rec.rationale or "VCV000000007" in rec.source


RARE_HET_SENTENCE = (
    "At this frequency (about 1 in 50,000 people carry it) a misread is more "
    "likely than a real carrier call; a confirmatory test settles it either way."
)


class TestRareHetCalibration:
    """Issue #230: surface the false-positive arithmetic the module already
    makes in its own docstring. A measured heterozygous call at a population
    frequency below the threshold gets one calibrated sentence appended to
    every card it produces — never a suppression, never a re-grade."""

    def test_settings_default_is_one_e_4(self, tmp_path: Path):
        from gene_analyser.config import DEFAULT_RARE_HET_AF

        assert DEFAULT_RARE_HET_AF == 1e-4
        settings = Settings(
            data_dir=tmp_path / "data", results_dir=tmp_path / "results"
        )
        assert settings.rare_het_af == DEFAULT_RARE_HET_AF

    def test_rare_measured_het_gets_the_calibrated_sentence(self, settings):
        finding = clinical(
            population_af=1e-5, population_af_source="gnomAD v4.1 exomes"
        )
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert confirm and all(RARE_HET_SENTENCE in r.caveats for r in confirm)

    def test_sentence_is_byte_identical_to_the_helper(self, settings):
        finding = clinical(population_af=1e-5)
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        for r in out:
            if RARE_HET_SENTENCE in r.caveats:
                assert r.caveats.count(RARE_HET_SENTENCE) == 1
        assert any(RARE_HET_SENTENCE in r.caveats for r in out)

    @pytest.mark.parametrize("af", [None, 0.0, 5e-5, 1e-4, 2e-2])
    def test_no_sentence_at_or_above_threshold_or_when_absent(self, af, settings):
        finding = clinical(population_af=af)
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        for r in out:
            assert RARE_HET_SENTENCE not in r.caveats
        if af == 0.0:
            # zero frequency is still below the threshold: it must get a
            # warning worded without a denominator, not divide by zero.
            zero = [r for r in out if r.category is Category.CONFIRMATORY]
            assert zero
            assert all(
                any("no carriers were observed" in c for c in r.caveats) for r in zero
            )
            assert all("1 in 0" not in c for r in out for c in r.caveats)

    def test_common_frequency_at_the_threshold_is_not_rare(self, settings):
        # strict comparison: exactly rare_het_af counts as common.
        assert recommend.rare_het_caveat(clinical(population_af=1e-4), 1e-4) is None
        assert recommend.rare_het_caveat(clinical(population_af=1e-4 - 1e-9), 1e-4)

    def test_homozygous_call_never_gets_the_sentence(self, settings):
        finding = clinical(
            zygosity="homozygous_alt", genotype="1/1", population_af=1e-5
        )
        assert recommend.rare_het_caveat(finding, settings.rare_het_af) is None

    def test_artifact_never_gets_the_sentence(self, settings):
        finding = clinical(
            artifact_reason="homozygote for a variant too rare to have them",
            population_af=1e-5,
        )
        assert recommend.rare_het_caveat(finding, settings.rare_het_af) is None

    def test_imputed_never_gets_the_sentence(self, settings):
        finding = clinical(origin=GenotypeOrigin.IMPUTED, dr2=0.9, population_af=1e-5)
        assert recommend.rare_het_caveat(finding, settings.rare_het_af) is None

    def test_no_frequency_finding_keeps_caveat_and_gets_no_warning(self, settings):
        caveat_text = "No population frequency is recorded for this variant in ExAC."
        finding = clinical(frequency_caveat=caveat_text)
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        for r in out:
            assert RARE_HET_SENTENCE not in r.caveats
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert confirm
        assert caveat_text in confirm[0].caveats

    def test_quiet_carrier_path_carries_the_sentence(self, settings):
        finding = clinical(
            gene="HFE",
            population_af=1e-5,
            population_af_source="gnomAD v4.1 exomes",
        )
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        assert len(out) == 1
        assert out[0].category is Category.FAMILY
        assert RARE_HET_SENTENCE in out[0].caveats

    def test_quiet_carrier_without_frequency_is_unchanged(self, settings):
        plain = recommend.from_clinical([clinical(gene="HFE")])
        rare = recommend.from_clinical(
            [clinical(gene="HFE", population_af=1e-5)], rare_het_af=settings.rare_het_af
        )
        assert len(plain) == len(rare) == 1
        assert plain[0].category is rare[0].category
        assert plain[0].grade is rare[0].grade
        assert plain[0].action == rare[0].action
        assert plain[0].title == rare[0].title

    def test_family_card_also_carries_the_sentence(self, settings):
        finding = clinical(population_af=1e-5)
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        family = [r for r in out if r.category is Category.FAMILY]
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert family and confirm
        assert all(RARE_HET_SENTENCE in r.caveats for r in family + confirm)

    def test_build_passes_settings_threshold_through(self, settings, tmp_path):
        result = AnalysisResult(
            provenance=Provenance(sample_id="t", source="AncestryDNA"),
            clinical=[clinical(population_af=5e-5)],
        )
        recs = recommend.build(result, settings)
        confirm = [r for r in recs if r.category is Category.CONFIRMATORY]
        assert confirm
        assert any(
            "a misread is more likely than a real carrier call" in c
            for r in confirm
            for c in r.caveats
        )


class TestQuietCarrier:
    """#36. Common recessive hets are carrier status, not a genetics referral."""

    @pytest.mark.parametrize("gene", sorted(recommend.QUIET_CARRIER_GENES))
    def test_single_het_is_quiet(self, gene):
        out = recommend.from_clinical([clinical(gene=gene)])
        assert len(out) == 1
        rec = out[0]
        assert rec.category is Category.FAMILY
        assert rec.category is not Category.CONFIRMATORY
        assert "planning a family" in rec.action.lower()
        assert "accredited" not in rec.action.lower()
        assert "carrier status" in rec.action.lower()

    def test_list_is_exactly_the_decided_genes(self):
        assert recommend.QUIET_CARRIER_GENES == frozenset(
            {"HFE", "CFTR", "HBB", "SERPINA1"}
        )

    def test_f2_het_stays_loud(self):
        """F2 heterozygotes have personal thrombotic risk, not just carrier status."""
        out = recommend.from_clinical([clinical(gene="F2")])
        assert any(r.category is Category.CONFIRMATORY for r in out)
        assert "accredited" in out[0].action.lower()

    def test_f5_het_stays_loud(self):
        """F5 is out of the list on purpose (ClinVar tags it drug-response)."""
        out = recommend.from_clinical([clinical(gene="F5")])
        assert any(r.category is Category.CONFIRMATORY for r in out)

    def test_homozygous_hfe_stays_loud(self):
        out = recommend.from_clinical(
            [clinical(gene="HFE", zygosity="homozygous_alt", genotype="1/1")]
        )
        assert any(r.category is Category.CONFIRMATORY for r in out)
        assert not any(r.category is Category.FAMILY for r in out)
        assert "accredited" in out[0].action.lower()

    def test_compound_het_hfe_stays_loud(self):
        """Two het rows is C282Y/H63D — the disease genotype, not a carrier."""
        c282y = clinical(
            rsid="rs1800562",
            gene="HFE",
            chrom="6",
            pos=26_092_913,
            clinvar_variation_id="VCV000000009",
        )
        h63d = clinical(
            rsid="rs1799945",
            gene="HFE",
            chrom="6",
            pos=26_090_951,
            clinvar_variation_id="VCV000000010",
        )
        out = recommend.from_clinical([c282y, h63d])
        confirmatory = [r for r in out if r.category is Category.CONFIRMATORY]
        family = [r for r in out if r.category is Category.FAMILY]
        assert {r.finding_ref for r in confirmatory} == {"rs1800562", "rs1799945"}
        assert {r.finding_ref for r in family} == {"rs1800562", "rs1799945"}
        assert all("accredited" in r.action.lower() for r in confirmatory)
        assert all("planning a family" not in r.action.lower() for r in out)

    def test_imputed_partner_does_not_promote_a_carrier(self):
        """An imputed second hit is not trusted enough to treat as compound het."""
        measured = clinical(rsid="rs1800562", gene="HFE")
        imputed = clinical(
            rsid="rs1799945",
            gene="HFE",
            origin=GenotypeOrigin.IMPUTED,
            clinvar_variation_id="VCV000000010",
        )
        out = recommend.from_clinical([measured, imputed])
        assert len(out) == 1
        assert out[0].finding_ref == "rs1800562"
        assert out[0].category is Category.FAMILY
        assert "planning a family" in out[0].action.lower()

    def test_artifact_partner_does_not_promote_a_carrier(self):
        measured = clinical(rsid="rs1800562", gene="HFE")
        artifact = clinical(
            rsid="rs1799945",
            gene="HFE",
            zygosity="homozygous_alt",
            genotype="1/1",
            artifact_reason="implausible homozygote",
            clinvar_variation_id="VCV000000010",
        )
        out = recommend.from_clinical([measured, artifact])
        quiet = [r for r in out if r.finding_ref == "rs1800562"]
        assert len(quiet) == 1
        assert quiet[0].category is Category.FAMILY
        assert all(r.category is not Category.CONFIRMATORY for r in quiet)

    def test_quiet_carrier_still_names_clinvar(self):
        out = recommend.from_clinical([clinical(gene="HFE")])
        assert "VCV000003520" in out[0].source

    def test_unrelated_gene_next_to_hfe_stays_loud(self):
        hfe = clinical(rsid="rs1800562", gene="HFE")
        other = clinical(
            rsid="rs111",
            gene="MTHFR",
            clinvar_variation_id="VCV000000111",
        )
        out = recommend.from_clinical([hfe, other])
        by_ref = {r.finding_ref: r for r in out}
        assert by_ref["rs1800562"].category is Category.FAMILY
        assert "planning a family" in by_ref["rs1800562"].action.lower()
        confirmatory = [r for r in out if r.finding_ref == "rs111"]
        assert any(r.category is Category.CONFIRMATORY for r in confirmatory)

    def test_hbb_rs334_het_meaning_mentions_sickle_trait(self):
        out = recommend.from_clinical(
            [clinical(gene="HBB", rsid="rs334", genotype="0/1")]
        )
        assert len(out) == 1
        rec = out[0]
        assert rec.category is Category.FAMILY
        text = rec.meaning.lower()
        assert "sickle" in text or "hbs" in text
        assert "variant in hbb" not in text

    def test_quiet_carrier_handles_inverted_or_phased_genotype(self):
        for gt in ("1/0", "0|1", "1|0"):
            out = recommend.from_clinical(
                [clinical(gene="HBB", rsid="rs334", genotype=gt)]
            )
            assert len(out) == 1
            text = out[0].meaning.lower()
            assert "sickle" in text or "hbs" in text

    def test_hfe_rs1800562_het_meaning_mentions_c282y_and_iron_overload(self):
        out = recommend.from_clinical(
            [clinical(gene="HFE", rsid="rs1800562", genotype="0/1")]
        )
        assert len(out) == 1
        rec = out[0]
        assert rec.category is Category.FAMILY
        text = rec.meaning.lower()
        assert "c282y" in text
        assert "iron overload" in text
        assert "variant in hfe" not in text
        assert "ferritin" not in text

    def test_quiet_carrier_without_catalogue_row_uses_generic_meaning(self):
        out = recommend.from_clinical(
            [clinical(gene="HBB", rsid="rs0000000", genotype="0/1")]
        )
        assert len(out) == 1
        rec = out[0]
        assert rec.category is Category.FAMILY
        text = rec.meaning.lower()
        assert "you carry one copy of a variant in hbb" in text
        assert "planning children" in text
        assert "almost never" in text
        assert "eat" in text

    def test_het_ar_off_list_gives_carrier_copy(self):
        finding = clinical(
            gene="GJB2",
            rsid="rs80338939",
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        out = recommend.from_clinical([finding])
        assert len(out) == 1
        rec = out[0]
        assert rec.category is Category.FAMILY
        assert rec.category is not Category.CONFIRMATORY
        assert "carrier status" in rec.action.lower()
        assert "planning a family" in rec.action.lower()
        assert (
            "ClinGen gene-disease validity (Definitive) records GJB2 as autosomal recessive, "
            "so one copy is carrier status rather than the disease genotype."
        ) in rec.rationale

    def test_het_ad_gives_confirm(self):
        finding = clinical(
            gene="LDLR",
            inheritance="AD",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        out = recommend.from_clinical([finding])
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirm) == 1
        assert any(
            "ClinGen gene-disease validity (Definitive) records LDLR as autosomal dominant, "
            "so one copy is the disease genotype rather than carrier status." in c
            for c in confirm[0].caveats
        )

    def test_hom_ar_gives_confirm(self):
        finding = clinical(
            gene="GJB2",
            inheritance="AR",
            zygosity="homozygous_alt",
            genotype="1/1",
        )
        out = recommend.from_clinical([finding])
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirm) == 1
        assert "accredited" in confirm[0].action.lower()

    def test_unknown_inheritance_gives_confirm_with_the_caveat(self):
        finding = clinical(
            gene="UNKNOWN_GENE",
            inheritance="unknown",
            inheritance_source="",
        )
        out = recommend.from_clinical([finding])
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirm) == 1
        assert any("Inheritance mode is not recorded" in c for c in confirm[0].caveats)

    def test_compound_het_in_ar_gene_stays_loud(self):
        f1 = clinical(
            rsid="rs1001",
            gene="GJB2",
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        f2 = clinical(
            rsid="rs1002",
            gene="GJB2",
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        )
        out = recommend.from_clinical([f1, f2])
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirm) == 2
        for r in confirm:
            assert any(
                "Two variants in the same recessive gene were called, which is the disease genotype rather than carrier status"
                in c
                for c in r.caveats
            )

    def test_curated_list_gene_still_quiet_when_inheritance_unknown(self):
        finding = clinical(
            gene="HFE",
            inheritance="unknown",
            inheritance_source="",
        )
        out = recommend.from_clinical([finding])
        assert len(out) == 1
        assert out[0].category is Category.FAMILY

    def test_het_xl_stays_loud(self):
        finding = clinical(
            gene="G6PD",
            inheritance="XL",
            inheritance_source="bundled overrides",
        )
        out = recommend.from_clinical([finding])
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert len(confirm) == 1
        assert any(
            "This gene is X-linked. In a person with two X chromosomes one copy is usually carrier status, "
            "but some carriers do have symptoms, so this is not treated as carrier status alone."
            in c
            for c in confirm[0].caveats
        )

    def test_rare_het_line_still_reaches_the_off_list_carrier_card(self, settings):
        finding = clinical(
            gene="GJB2",
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
            population_af=1e-5,
            population_af_source="gnomAD v4.1 exomes",
        )
        out = recommend.from_clinical([finding], rare_het_af=settings.rare_het_af)
        assert len(out) == 1
        assert out[0].category is Category.FAMILY
        assert RARE_HET_SENTENCE in out[0].caveats


class TestDataQuality:
    def test_min_het_mt_lead_constant_is_five(self):
        assert MIN_HET_MT_LEAD == 5

    def test_heterozygous_mt_below_threshold_demotes_action(self):
        out = recommend.from_provenance(
            Provenance(sample_id="s", source="AncestryDNA", heterozygous_mt_count=1)
        )
        assert len(out) == 1
        assert out[0].action.casefold().startswith("no action")

    def test_heterozygous_mt_at_or_above_threshold_keeps_provisional_action(self):
        out = recommend.from_provenance(
            Provenance(sample_id="s", source="AncestryDNA", heterozygous_mt_count=5)
        )
        assert len(out) == 1
        assert out[0].action.startswith("Treat every finding")

    def test_heterozygous_mt_is_flagged(self):
        out = recommend.from_provenance(
            Provenance(sample_id="s", source="AncestryDNA", heterozygous_mt_count=12)
        )
        assert any(r.category is Category.DATA_QUALITY for r in out)

    def test_clean_sample_produces_nothing(self):
        out = recommend.from_provenance(
            Provenance(sample_id="s", source="AncestryDNA", heterozygous_mt_count=0)
        )
        assert out == []

    def test_data_quality_outranks_every_finding(self, settings):
        """A contaminated sample invalidates what follows, so it has to come first."""
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", heterozygous_mt_count=9
            ),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(gene="CYP2C19", diplotype="*1/*2", phenotype="Intermediate")
            ],
        )
        recommendations = recommend.build(result, settings)
        assert recommendations[0].category is Category.DATA_QUALITY


class TestOrdering:
    def test_categories_are_grouped_in_priority_order(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(gene="CYP2C19", diplotype="*1/*2", phenotype="Intermediate")
            ],
        )
        ranks = [
            recommend.CATEGORY_RANK[r.category]
            for r in recommend.build(result, settings)
        ]
        assert ranks == sorted(ranks)

    def test_empty_result_yields_no_recommendations(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        assert recommend.build(result, settings) == []


def _rec_tuple(r: recommend.Recommendation) -> tuple:
    return (r.category, r.grade, r.title, r.action, r.rationale, tuple(r.caveats))


class TestProfileOptionality:
    """With no profile.json, build() must be identical to today's output."""

    def test_no_profile_equals_build_without_profile_support(self, settings):
        result_with_none = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    cpic_level_a_drugs=["clopidogrel"],
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number invisible",
                    drugs=["codeine"],
                ),
            ],
            profile=None,
        )
        out = [_rec_tuple(r) for r in recommend.build(result_with_none, settings)]
        # No-profile path must equal from_pgx/from_clinical/from_prs/from_provenance
        # assembled with no medication awareness at all.
        expected = [
            _rec_tuple(r)
            for r in sorted(
                recommend.from_provenance(result_with_none.provenance)
                + recommend.from_pgx(result_with_none.pgx)
                + recommend.from_clinical(result_with_none.clinical)
                + recommend.from_prs(
                    result_with_none.reportable_prs(
                        settings.min_weight_mass_coverage,
                        settings.min_measured_fraction,
                    ),
                    settings,
                ),
                key=lambda r: r.sort_key,
            )
        ]
        assert out == expected


class TestCategoryRank:
    def test_medications_rank_between_data_quality_and_pharmacogenomic(self):
        assert (
            recommend.CATEGORY_RANK[Category.DATA_QUALITY]
            < recommend.CATEGORY_RANK[Category.CURRENT_MEDICATIONS]
            < recommend.CATEGORY_RANK[Category.PHARMACOGENOMIC]
        )

    def test_mixed_list_sorts_into_rank_order(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", heterozygous_mt_count=1
            ),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
            profile=Profile(medications=["clopidogrel 75mg"]),
        )
        ranks = [
            recommend.CATEGORY_RANK[r.category]
            for r in recommend.build(result, settings)
        ]
        assert ranks == sorted(ranks)


class TestMedicationRanking:
    def test_matched_gene_produces_one_recommendation_in_current_medications(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
            taken=["clopidogrel 75mg daily"],
        )
        assert len(out) == 1
        assert out[0].category is Category.CURRENT_MEDICATIONS
        assert "clopidogrel" in out[0].title.lower()

    def test_grade_is_unchanged_by_a_match(self):
        gene = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            cpic_level_a_drugs=["clopidogrel"],
            drugs=["clopidogrel"],
        )
        without = recommend.from_pgx([gene], taken=None)
        with_match = recommend.from_pgx([gene], taken=["clopidogrel"])
        assert without[0].grade == with_match[0].grade

    def test_uncallable_gene_with_taken_drug(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number is invisible",
                    drugs=["codeine"],
                )
            ],
            taken=["codeine phosphate 30mg"],
        )
        assert len(out) == 1
        assert out[0].category is Category.CURRENT_MEDICATIONS
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert "no result" in " ".join(out[0].caveats + [out[0].action]).lower()

    def test_matched_action_carries_no_dose_or_change_language(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
            taken=["clopidogrel 75mg"],
        )
        action = out[0].action.lower()
        for forbidden in (
            "stop taking",
            "switch to",
            "increase your dose",
            "decrease your dose",
        ):
            assert forbidden not in action

    def test_no_medication_match_stays_pharmacogenomic(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
            taken=["metformin"],
        )
        assert out[0].category is Category.PHARMACOGENOMIC


class TestTaggedPgxRecommendations:
    def test_tagged_negative_is_insufficient_and_untested_action(self):
        finding = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="rs2395029 T (tagged)",
            phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
            drugs=["abacavir"],
            tagged=True,
            tag_negative=True,
        )
        out = recommend.from_pgx([finding], taken=None)
        assert out == []

    def test_tagged_negative_with_taken_drug_refiles_to_current_medications(self):
        finding = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="rs2395029 T (tagged)",
            phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
            drugs=["abacavir"],
            tagged=True,
            tag_negative=True,
        )
        out = recommend.from_pgx([finding], taken=["abacavir 300mg"])
        assert out == []

    def test_tagged_negative_through_build_is_not_actionable(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="rs2395029 T (tagged)",
                    phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
                    drugs=["abacavir"],
                    tagged=True,
                    tag_negative=True,
                )
            ],
            profile=Profile(medications=["abacavir"]),
        )
        recs = recommend.build(result, settings)
        hla_recs = [r for r in recs if r.gene == "HLA-B*57:01"]
        assert hla_recs == []

    def test_tagged_positive_finding_normal_path_with_proxy_caveat(self):
        finding = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="rs2395029 T>G (tagged *57:01 proxy)",
            phenotype=pgx.HLA_B_5701_POSITIVE_PHENOTYPE,
            drugs=["abacavir"],
            tagged=True,
            tag_negative=False,
        )
        out = recommend.from_pgx([finding], taken=None)
        assert len(out) == 1
        rec = out[0]
        assert rec.grade is EvidenceGrade.SUPPORTED
        assert rec.negative_tag is False
        assert any("proxy" in c.lower() for c in rec.caveats)


class TestFromProfile:
    def test_no_profile_yields_nothing(self):
        assert recommend.from_profile(None, []) == []

    def test_profile_without_medications_yields_nothing(self):
        assert recommend.from_profile(Profile(age=40), []) == []

    def test_meds_but_empty_pgx_yields_the_not_checked_item(self):
        out = recommend.from_profile(Profile(medications=["metformin"]), [])
        assert len(out) == 1
        assert out[0].category is Category.CURRENT_MEDICATIONS
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert (
            "not been compared" in out[0].action.lower()
            or "no result" in out[0].action.lower()
        )

    def test_unmatched_medication_item_is_emitted(self):
        pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            )
        ]
        out = recommend.from_profile(
            Profile(medications=["clopidogrel", "metformin"]), pgx
        )
        assert len(out) == 1
        assert out[0].category is Category.CURRENT_MEDICATIONS
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert "metformin" in out[0].rationale

    def test_unmatched_medication_action_does_not_call_it_usual_outcome(self):
        pgx_findings = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            )
        ]
        out = recommend.from_profile(
            Profile(medications=["clopidogrel", "metformin"]), pgx_findings
        )
        assert len(out) == 1
        assert "usual outcome" not in out[0].action
        assert "not a clearance" in out[0].action
        assert "metformin" in out[0].rationale

    def test_no_unmatched_yields_nothing(self):
        pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            )
        ]
        out = recommend.from_profile(Profile(medications=["clopidogrel"]), pgx)
        assert out == []


class TestSexMismatch:
    def test_no_mismatch_when_no_profile(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", inferred_sex="Female"
            ),
        )
        out = recommend.build(result, settings)
        assert not any("do not match" in r.title.lower() for r in out)

    def test_mismatch_fires_on_disagreement(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", inferred_sex="Male"
            ),
            profile=Profile(sex_at_birth=SexAtBirth.FEMALE),
        )
        out = recommend.build(result, settings)
        matches = [r for r in out if "do not match" in r.title.lower()]
        assert len(matches) == 1
        assert matches[0].category is Category.DATA_QUALITY

    def test_agreement_produces_nothing(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", inferred_sex="Female"
            ),
            profile=Profile(sex_at_birth=SexAtBirth.FEMALE),
        )
        out = recommend.build(result, settings)
        assert not any("do not match" in r.title.lower() for r in out)

    def test_absent_inferred_sex_produces_nothing(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            profile=Profile(sex_at_birth=SexAtBirth.FEMALE),
        )
        out = recommend.build(result, settings)
        assert not any("do not match" in r.title.lower() for r in out)

    def test_intersex_never_fires(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", inferred_sex="Male"
            ),
            profile=Profile(sex_at_birth=SexAtBirth.INTERSEX),
        )
        out = recommend.build(result, settings)
        assert not any("do not match" in r.title.lower() for r in out)

    def test_undisclosed_never_fires(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s", source="AncestryDNA", inferred_sex="Male"
            ),
            profile=Profile(sex_at_birth=SexAtBirth.UNDISCLOSED),
        )
        out = recommend.build(result, settings)
        assert not any("do not match" in r.title.lower() for r in out)


class TestActionabilityAxis:
    """Issue #46: a second, independent axis — whether an action exists at all.

    These guard the specific way this feature could quietly go wrong: leaking
    into `EvidenceGrade`, generating new advice text, or promoting a finding
    with no curated backing.
    """

    def _full_result(self) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(
                sample_id="s",
                source="AncestryDNA",
                heterozygous_mt_count=3,
                build_detected=True,
            ),
            prs=[prs()],
            clinical=[clinical()],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate",
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number invisible",
                    drugs=["codeine"],
                ),
            ],
        )

    def test_grade_distribution_is_unchanged_by_the_axis(self, settings):
        """Any drift here means actionability leaked into grading.

        provenance: 2 data-quality items (INSUFFICIENT).
        pgx: CYP2C19 (no cpic_level_a_drugs) -> SUPPORTED; CYP2D6 uncallable -> INSUFFICIENT.
        clinical: MTHFR, measured, 3 stars, heterozygous with conditions ->
            confirmatory + family, both SUPPORTED.
        prs: 97th percentile, matched ancestry -> PRELIMINARY.
        """
        recommendations = recommend.build(self._full_result(), settings)
        assert recommend.counts_by_grade(recommendations) == {
            "supported": 3,
            "preliminary": 1,
            "insufficient": 3,
        }

    def test_curated_cpic_list_cannot_promote_a_grade(self, settings):
        """#29 guard: on the curated list, but PharmCAT supplied no level.

        The two axes must move independently: grade stays SUPPORTED (not
        ESTABLISHED) while actionability is ACTIONABLE.
        """
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    cpic_level_a_drugs=[],
                )
            ],
        )
        out = recommend.build(result, settings)
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.SUPPORTED
        assert out[0].grade is not EvidenceGrade.ESTABLISHED
        assert out[0].actionability is Actionability.ACTIONABLE

    def test_no_advice_text_changed(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
        )
        out = recommend.build(result, settings)
        assert out[0].action == (
            "Mention this to your prescriber or pharmacist if any of the "
            "affected drugs come up, and ask whether confirmatory "
            "pharmacogenomic testing is warranted first."
        )
        for r in recommend.build(self._full_result(), settings):
            assert re.search(r"\d+\s?mg", r.action) is None

    def test_polygenic_recommendation_is_never_actionable(self, settings):
        out = recommend.from_prs([prs(percentile=97.0, ancestry_used="EUR")], settings)
        assert out
        for r in out:
            assert r.gene is None
            assert r.category is Category.POLYGENIC

        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            prs=[prs(percentile=97.0, ancestry_used="EUR")],
        )
        built = recommend.build(result, settings)
        poly = [r for r in built if r.category is Category.POLYGENIC]
        assert poly
        for r in poly:
            assert r.gene is None
            assert r.actionability is Actionability.NOT_ACTIONABLE
        assert not any(r.category is Category.SCREENING for r in built)

    def test_from_prs_action_says_not_to_book_tests(self, settings):
        out = recommend.from_prs([prs(percentile=97.0, ancestry_used="EUR")], settings)
        assert out
        assert "Do not book extra tests" in out[0].action
        assert "No Australian screening program" in out[0].action
        assert "rank, not a diagnosis" in out[0].rationale

    def test_from_prs_unmatched_action_is_do_not_act(self, settings):
        out = recommend.from_prs([prs(percentile=97.0, ancestry_used=None)], settings)
        assert out
        assert out[0].action.startswith("Do not act on this rank")

    def test_from_prs_files_under_polygenic_not_screening(self, settings):
        out = recommend.from_prs([prs(percentile=97.0, ancestry_used="EUR")], settings)
        assert out
        assert all(r.category is Category.POLYGENIC for r in out)
        assert not any(r.category is Category.SCREENING for r in out)

    def test_from_prs_groups_and_emits_only_for_tail_primary(self, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.0,
            percentile=50.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        recs = recommend.from_prs([a, b], settings)
        assert len(recs) == 1
        assert recs[0].source == "PGS_A"
        assert recs[0].finding_ref == "PGS_A"
        assert recs[0].title == "Type 2 diabetes: 95th percentile"

    def test_from_prs_tail_member_under_mid_primary_emits_nothing(self, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=50.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        recs = recommend.from_prs([a, b], settings)
        assert len(recs) == 0

    def test_from_prs_two_tail_models_emits_one_from_primary(self, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.0,
            percentile=95.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.0,
            percentile=92.0,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        recs = recommend.from_prs([a, b], settings)
        assert len(recs) == 1
        assert recs[0].source == "PGS_A"
        assert recs[0].finding_ref == "PGS_A"
        assert recs[0].title == "Type 2 diabetes: 95th percentile"

    def test_uncallable_cyp2d6_is_actionable_and_still_insufficient(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number invisible",
                    drugs=["codeine"],
                )
            ],
        )
        out = recommend.build(result, settings)
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert out[0].actionability is Actionability.ACTIONABLE

    def test_gene_is_populated_on_clinical_and_pgx_only(self, settings):
        out = recommend.build(self._full_result(), settings)
        for r in out:
            if r.category in (
                Category.CONFIRMATORY,
                Category.FAMILY,
                Category.PHARMACOGENOMIC,
            ):
                assert r.gene is not None
            if r.category in (
                Category.DATA_QUALITY,
                Category.SCREENING,
                Category.POLYGENIC,
            ):
                assert r.gene is None


class TestGuidelineScreening:
    """Tests for guideline-sourced screening recommendations (issue #47)."""

    def _full_result_with_profile(self, profile: Profile) -> AnalysisResult:
        return AnalysisResult(
            provenance=Provenance(
                sample_id="s",
                source="AncestryDNA",
                heterozygous_mt_count=0,
                build_detected=False,
            ),
            clinical=[clinical()],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    cpic_level_a_drugs=["clopidogrel"],
                    drugs=["clopidogrel"],
                )
            ],
            prs=[prs(percentile=97.0, ancestry_used="EUR")],
            profile=profile,
        )

    def test_no_profile_yields_empty_list(self):
        assert recommend.from_guidelines(None) == []

    def test_no_age_yields_single_insufficient_item(self):
        out = recommend.from_guidelines(Profile(medications=["paracetamol"]))
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert out[0].category is Category.SCREENING
        assert out[0].provenance is recommend.RecommendationProvenance.DEMOGRAPHIC
        assert "Age-based screening was not checked" in out[0].title
        assert out[0].gene is None

    def test_female_age_52_yields_all_programs(self):
        profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        out = recommend.from_guidelines(profile)
        assert len(out) >= 4
        sources = [r.source for r in out]
        assert any("Bowel" in s for s in sources)
        assert any("Cervical" in s for s in sources)
        assert any("Breast" in s for s in sources)
        assert any("CVD" in s or "Cardiovascular" in s for s in sources)
        assert any("Diabetes" in s for s in sources)

    def test_male_age_52_yields_sex_neutral_only(self):
        profile = Profile(age=52, sex_at_birth=SexAtBirth.MALE)
        out = recommend.from_guidelines(profile)
        sources = [r.source for r in out]
        assert any("Bowel" in s for s in sources)
        assert any("CVD" in s or "Cardiovascular" in s for s in sources)
        assert any("Diabetes" in s for s in sources)
        assert not any("Cervical" in s for s in sources)
        assert not any("Breast" in s for s in sources)

    def test_male_age_25_yields_variant_c_note(self):
        profile = Profile(age=25, sex_at_birth=SexAtBirth.MALE)
        out = recommend.from_guidelines(profile)
        assert len(out) == 1
        assert out[0].grade is EvidenceGrade.INSUFFICIENT
        assert "No guideline-based screening applies at your age" in out[0].title

    def test_undisclosed_sex_age_52_yields_sex_neutral_and_variant_b_note(self):
        profile = Profile(age=52, sex_at_birth=SexAtBirth.UNDISCLOSED)
        out = recommend.from_guidelines(profile)
        sources = [r.source for r in out]
        assert not any("Cervical" in s for s in sources)
        assert not any("Breast" in s for s in sources)
        notes = [r for r in out if r.grade is EvidenceGrade.INSUFFICIENT]
        assert len(notes) == 1
        assert "Sex-specific screening was not checked" in notes[0].title
        assert "National Cervical Screening Program" in notes[0].rationale
        assert "BreastScreen Australia" in notes[0].rationale

    def test_program_actions_use_ask_gp_wording(self):
        profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        recs = recommend.from_guidelines(profile)
        programs = [r for r in recs if r.grade is not EvidenceGrade.INSUFFICIENT]
        assert programs
        for r in programs:
            assert r.action == "Ask your GP whether this program applies to you."

    def test_every_guideline_recommendation_invariants(self):
        profiles = [
            Profile(age=52, sex_at_birth=SexAtBirth.FEMALE),
            Profile(age=25, sex_at_birth=SexAtBirth.MALE),
            Profile(age=52, sex_at_birth=SexAtBirth.UNDISCLOSED),
        ]
        for p in profiles:
            out = recommend.from_guidelines(p)
            for r in out:
                assert r.provenance is recommend.RecommendationProvenance.DEMOGRAPHIC
                assert r.gene is None
                assert r.source.strip()
                assert r.citation.strip()
                assert re.search(r"\d+\s?mg", r.action) is None
                if r.grade is not EvidenceGrade.INSUFFICIENT:
                    assert (
                        r.action == "Ask your GP whether this program applies to you."
                    )

    def test_other_builders_default_to_genomic_provenance(self, settings):
        profile = Profile(
            age=52,
            sex_at_birth=SexAtBirth.FEMALE,
            medications=["clopidogrel"],
        )
        result = self._full_result_with_profile(profile)
        recs = recommend.build(result, settings)
        genomic = [
            r
            for r in recs
            if r.provenance is recommend.RecommendationProvenance.GENOMIC
        ]
        demographic = [
            r
            for r in recs
            if r.provenance is recommend.RecommendationProvenance.DEMOGRAPHIC
        ]
        assert len(genomic) > 0
        assert len(demographic) > 0
        for r in genomic:
            assert r.provenance is recommend.RecommendationProvenance.GENOMIC

    def test_advice_ceiling_not_moved(self):
        forbidden = ("supplement", "vitamin", "diet", "rsid", "genotype", "variant")
        for profile in [
            Profile(age=52, sex_at_birth=SexAtBirth.FEMALE),
            Profile(age=45, sex_at_birth=SexAtBirth.MALE),
        ]:
            for r in recommend.from_guidelines(profile):
                for word in forbidden:
                    assert word not in r.action.lower()

    def test_actionability_not_applied_to_demographic_rows(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            profile=Profile(age=52, sex_at_birth=SexAtBirth.FEMALE),
        )
        recs = recommend.build(result, settings)
        demographic = [
            r
            for r in recs
            if r.provenance is recommend.RecommendationProvenance.DEMOGRAPHIC
        ]
        assert len(demographic) > 0
        for r in demographic:
            assert r.actionability is Actionability.NOT_ACTIONABLE
            assert r.actionability_source == ""

    def test_hfe_heterozygous_rec_is_actionable_but_not_via_a_list(self, settings):
        """Quiet carrier keeps its copy but is actionable via the category
        rule (issue #228), never via ACMG or a curated list."""
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[clinical(gene="HFE", rsid="rs1800562", zygosity="heterozygous")],
        )
        recs = recommend.build(result, settings)
        hfe_recs = [r for r in recs if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].category is Category.FAMILY
        assert "planning a family" in hfe_recs[0].action.lower()
        assert "ACMG" not in hfe_recs[0].actionability_source
        assert hfe_recs[0].actionability is Actionability.ACTIONABLE
        assert hfe_recs[0].actionability_source == "measured pathogenic call"

    def test_hfe_homozygous_alt_rec_is_actionable_via_measured_call(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[
                clinical(
                    gene="HFE",
                    rsid="rs1800562",
                    zygosity="homozygous_alt",
                    genotype="1/1",
                )
            ],
        )
        recs = recommend.build(result, settings)
        hfe_recs = [r for r in recs if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].category is Category.CONFIRMATORY
        assert hfe_recs[0].actionability is Actionability.ACTIONABLE
        assert hfe_recs[0].actionability_source == "measured pathogenic call"

    def test_compound_het_hfe_recs_are_not_acmg_actionability(self, settings):
        c282y = clinical(
            rsid="rs1800562",
            gene="HFE",
            chrom="6",
            pos=26_092_913,
            zygosity="heterozygous",
            clinvar_variation_id="VCV000000009",
        )
        h63d = clinical(
            rsid="rs1799945",
            gene="HFE",
            chrom="6",
            pos=26_090_951,
            zygosity="heterozygous",
            clinvar_variation_id="VCV000000010",
        )
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            clinical=[c282y, h63d],
        )
        recs = recommend.build(result, settings)
        hfe_recs = [r for r in recs if r.gene == "HFE"]
        assert len(hfe_recs) == 4
        for r in hfe_recs:
            assert "ACMG" not in r.actionability_source
            assert r.actionability is Actionability.ACTIONABLE
            assert r.actionability_source == "measured pathogenic call"

    def test_grade_lives_on_entry_not_on_axis(self):
        profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        recs = recommend.from_guidelines(profile)
        bowel = [r for r in recs if "Bowel" in r.source]
        diabetes = [r for r in recs if "Diabetes" in r.source]
        assert bowel and bowel[0].grade is EvidenceGrade.ESTABLISHED
        assert diabetes and diabetes[0].grade is EvidenceGrade.SUPPORTED


class TestEverydayMeaning:
    """Ordinary-life copy: when a finding shows up, and when it does not.

    Does not add a dose. Does not replace the existing action/rationale.
    """

    def test_every_builder_fills_meaning(self, settings):
        result = AnalysisResult(
            provenance=Provenance(
                sample_id="s",
                source="AncestryDNA",
                heterozygous_mt_count=2,
                build_detected=True,
            ),
            prs=[prs()],
            clinical=[clinical(gene="HFE", rsid="rs1800562")],
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*2/*2",
                    phenotype="Poor Metabolizer",
                    drugs=["citalopram", "clopidogrel"],
                    cpic_level_a_drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="copy number invisible",
                    drugs=["codeine"],
                ),
            ],
            profile=Profile(age=52, sex_at_birth=SexAtBirth.FEMALE),
        )
        recs = recommend.build(result, settings)
        assert recs
        for r in recs:
            assert r.meaning.strip(), r.title

    def test_poor_metabolizer_says_slowly_and_not_today(self):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*2/*2",
                    phenotype="Poor Metabolizer",
                    drugs=["citalopram", "clopidogrel"],
                    cpic_level_a_drugs=["clopidogrel"],
                )
            ]
        )
        text = out[0].meaning.lower()
        assert "slowly" in text
        assert "clopidogrel" in text
        assert "how you feel today" in text
        assert "do not start, stop, or change a medicine" in text
        assert "mg" not in text
        assert "dose" not in text

    def test_taken_drug_names_the_medicine_in_meaning(self, settings):
        out = recommend.from_pgx(
            [
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*2/*2",
                    phenotype="Poor Metabolizer",
                    drugs=["citalopram", "clopidogrel"],
                    cpic_level_a_drugs=["clopidogrel"],
                )
            ],
            taken=["clopidogrel"],
        )
        assert "You take clopidogrel" in out[0].meaning
        assert "prescriber who wrote it" in out[0].meaning
        built = recommend.build(
            AnalysisResult(
                provenance=Provenance(sample_id="s", source="23andMe"),
                pgx=[
                    PgxFinding(
                        gene="CYP2C19",
                        diplotype="*2/*2",
                        phenotype="Poor Metabolizer",
                        drugs=["citalopram", "clopidogrel"],
                        cpic_level_a_drugs=["clopidogrel"],
                    )
                ],
            ),
            settings,
        )
        pgx_recs = [r for r in built if r.gene == "CYP2C19"]
        assert pgx_recs
        assert pgx_recs[0].headline.startswith("Clopidogrel")
        assert "rs" not in pgx_recs[0].headline

    def test_pgx_headline_with_taken_drug_leads_with_matched_drug(self, settings):
        gene = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            drugs=["clopidogrel", "citalopram", "escitalopram"],
            cpic_level_a_drugs=["clopidogrel"],
        )
        headline = recommend._pgx_headline(gene, taken=["escitalopram"])
        assert headline.startswith("Escitalopram")
        assert "Clopidogrel" not in headline

        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="23andMe"),
            pgx=[gene],
            profile=Profile(medications=["escitalopram 10mg"]),
        )
        built = recommend.build(result, settings)
        pgx_recs = [r for r in built if r.gene == "CYP2C19"]
        assert pgx_recs
        assert pgx_recs[0].headline.startswith("Escitalopram")
        assert "Clopidogrel" not in pgx_recs[0].headline

    def test_carrier_is_about_children_not_diet(self):
        out = recommend.from_clinical(
            [clinical(gene="HFE", rsid="rs0000000", zygosity="heterozygous")]
        )
        family = [r for r in out if r.category is Category.FAMILY]
        assert family
        text = family[0].meaning.lower()
        assert "planning children" in text
        assert "almost never" in text
        assert "eat" in text

    def test_confirm_call_is_a_lab_question_not_a_diagnosis(self):
        out = recommend.from_clinical(
            [clinical(gene="BRCA2", rsid="rs80359550", zygosity="heterozygous")]
        )
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        assert confirm
        text = confirm[0].meaning.lower()
        assert "not a diagnosis" in text
        assert "array is not that lab" in text

    def test_prs_rank_does_not_change_the_day(self, settings):
        out = recommend.from_prs(
            [prs(percentile=93.0, trait="Type 2 diabetes")], settings
        )
        text = out[0].meaning.lower()
        assert "rank" in text
        assert "not a test for the disease" in text
        assert "nothing changes" in text
        assert "type 2 diabetes" in text

    def test_clinical_titles_name_the_gene_not_the_rsid(self):
        out = recommend.from_clinical([clinical(gene="BRCA1", rsid="rs80357906")])
        assert out
        for rec in out:
            assert "BRCA1" in rec.title
            assert "rs80357906" not in rec.title
        confirm = [r for r in out if r.category is Category.CONFIRMATORY]
        family = [r for r in out if r.category is Category.FAMILY]
        assert confirm and "Confirm a BRCA1 variant" in confirm[0].title
        assert family and "BRCA1" in family[0].title
        assert family[0].finding_ref == "rs80357906"

    def test_carrier_title_names_the_gene_not_the_rsid(self):
        out = recommend.from_clinical([clinical(gene="HFE", rsid="rs1800562")])
        assert len(out) == 1
        assert "HFE" in out[0].title
        assert "rs1800562" not in out[0].title
        assert out[0].title.startswith("Carrier:")
        assert out[0].finding_ref == "rs1800562"

    def test_meaning_is_not_a_dose(self, settings):
        result = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA"),
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate Metabolizer",
                    drugs=["clopidogrel"],
                    cpic_level_a_drugs=["clopidogrel"],
                )
            ],
            clinical=[clinical()],
            prs=[prs()],
        )
        for r in recommend.build(result, settings):
            blob = r.meaning.lower()
            assert "mg" not in blob
            assert "take half" not in blob
            assert "increase the dose" not in blob
            assert "start taking" not in blob
            assert "stop taking" not in blob


class TestHeadlineCondition:
    def test_generic_conditions_are_dropped(self):
        assert (
            recommend.pick_headline_condition(
                [
                    "inborn genetic diseases",
                    "Hereditary breast and ovarian cancer",
                    "not specified",
                ],
                gene="BRCA1",
            )
            == "Hereditary breast and ovarian cancer"
        )

    def test_gene_related_disorder_dropped_when_specific_exists(self):
        assert (
            recommend.pick_headline_condition(
                ["HFE-related disorder", "Hereditary hemochromatosis"],
                gene="HFE",
            )
            == "Hereditary hemochromatosis"
        )

    def test_shortest_specific_condition_is_chosen(self):
        assert (
            recommend.pick_headline_condition(
                ["Long disease name with many words", "Short name"],
                gene="GENE",
            )
            == "Short name"
        )

    def test_all_generic_returns_none(self):
        assert (
            recommend.pick_headline_condition(
                ["inborn genetic diseases", "not specified", "not provided"],
                gene="GENE",
            )
            is None
        )

    def test_plain_clinical_name_uses_catalogue_name_if_matched(self):
        finding = clinical(
            rsid="rs1800562", gene="HFE", conditions=["HFE-related disorder"]
        )
        name = recommend._plain_clinical_name(finding)
        # HFE rs1800562 resolves to haemochromatosis plain name
        assert "haemochromatosis" in name.lower() or "hemochromatosis" in name.lower()


class TestPgxGenotypeKeyedRecommendations:
    def test_vkorc1_recommendation_and_caveat(self):
        vkorc1 = PgxFinding(
            gene="VKORC1",
            diplotype="-1639G>A C/T",
            drugs=["warfarin"],
            cpic_level_a_drugs=["warfarin"],
        )
        recs = recommend.from_pgx([vkorc1])
        assert len(recs) == 1
        rec = recs[0]
        assert "increased warfarin sensitivity (one copy)" in rec.title
        assert (
            "Warfarin — increased warfarin sensitivity (one copy)"
            in recommend._pgx_headline(vkorc1)
        )
        assert "genotype result, not a metaboliser class" in rec.caveats
        assert (
            "genotype call (increased warfarin sensitivity (one copy))" in rec.meaning
        )


class TestNotDiagnostic:
    def test_array_sentence_is_the_constant(self):
        assert recommend.not_diagnostic(SourceKind.ARRAY) == recommend.NOT_DIAGNOSTIC
        assert recommend.NOT_DIAGNOSTIC == (
            "This came from a consumer genotyping array analysed outside an accredited "
            "laboratory. It is not a diagnostic result."
        )

    def test_wgs_mentions_sequencing_and_stays_not_diagnostic(self):
        text = recommend.not_diagnostic(SourceKind.WGS)
        assert "sequencing" in text.lower()
        assert "accredited" in text.lower()
        assert "not a diagnostic result" in text.lower()
        assert "array" not in text.lower()
        assert "chip" not in text.lower()

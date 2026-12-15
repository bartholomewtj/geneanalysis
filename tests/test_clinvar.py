"""Tests for ClinVar annotation.

The central guarantee is that a finding appears only when the sample actually
carries the pathogenic allele. Reporting on position alone would tell a
homozygous-reference person they carry a pathogenic variant.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser.clinvar import (
    LIMITED_REVIEW_STARS,
    MIN_PLAUSIBLE_HOMOZYGOTE_AF,
    annotate,
    assayed_positions,
    canonical_chrom,
    is_pathogenic,
    review_status_to_stars,
    vcf_file_date,
)
from gene_analyser.config import Settings
from gene_analyser.models import Confidence, GenotypeOrigin

from .conftest import (
    CLINVAR_INFO_LINES,
    IMPUTED_INFO_LINES,
    write_af_table,
    write_gnomad_mt_vcf,
    write_text_vcf,
    write_vcf,
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


class TestLimitedEvidenceTier:
    @pytest.fixture
    def limited_fixture(self, tmp_path):
        clinvar = write_vcf(
            tmp_path / "limited-clinvar.vcf.gz",
            [
                {
                    "chrom": "22",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "rs1000",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                        "CLNDN": "standard condition",
                        "GENEINFO": "STDGENE:1",
                    },
                },
                {
                    "chrom": "22",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "id": "rs2000",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "criteria_provided,_single_submitter",
                        "CLNDN": "limited condition",
                        "GENEINFO": "LIMGENE:1",
                    },
                },
                {
                    "chrom": "22",
                    "pos": 3000,
                    "ref": "G",
                    "alt": "A",
                    "id": "rs3000",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "no_assertion_criteria_provided",
                        "CLNDN": "zero star condition",
                        "GENEINFO": "ZERO:1",
                    },
                },
            ],
            sample=None,
            contigs=("22",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "sample.vcf.gz",
            [
                {"chrom": "22", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)},
                {"chrom": "22", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 1)},
                {"chrom": "22", "pos": 3000, "ref": "G", "alt": "A", "gt": (0, 1)},
            ],
            contigs=("22",),
        )
        return sample, clinvar

    def test_flag_off_excludes_single_submitter(self, settings, limited_fixture):
        findings = annotate(
            limited_fixture[0], settings, clinvar_vcf=limited_fixture[1]
        )
        assert [f.pos for f in findings] == [1000]
        assert findings[0].evidence_tier == "standard"

    def test_flag_on_includes_single_submitter_as_limited(
        self, settings, limited_fixture
    ):
        findings = annotate(
            limited_fixture[0], settings, clinvar_vcf=limited_fixture[1], limited=True
        )
        assert [f.pos for f in findings] == [1000, 2000]
        assert findings[0].evidence_tier == "standard"
        assert findings[1].evidence_tier == "limited"
        assert findings[1].review_stars == 1

    def test_zero_star_never_appears_either_way(self, settings, limited_fixture):
        for limited in (False, True):
            assert 3000 not in {
                f.pos
                for f in annotate(
                    limited_fixture[0],
                    settings,
                    clinvar_vcf=limited_fixture[1],
                    limited=limited,
                )
            }

    def test_limited_pass_does_not_lower_the_floor(self, settings, limited_fixture):
        annotate(
            limited_fixture[0], settings, clinvar_vcf=limited_fixture[1], limited=True
        )
        assert settings.clinvar_min_review_stars == 2
        assert LIMITED_REVIEW_STARS == 1

    def test_lowered_threshold_keeps_one_star_standard(self, settings, limited_fixture):
        findings = annotate(
            limited_fixture[0],
            settings,
            clinvar_vcf=limited_fixture[1],
            min_stars=1,
            limited=True,
        )
        assert next(f for f in findings if f.pos == 2000).evidence_tier == "standard"

    def test_limited_applies_to_imputed_origin(
        self, tmp_path, settings, limited_fixture
    ):
        sample = write_vcf(
            tmp_path / "imputed.vcf.gz",
            [
                {
                    "chrom": "22",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "gt": (0, 1),
                    "info": {"IMP": True, "DR2": (0.95,)},
                }
            ],
            contigs=("22",),
            info_lines=IMPUTED_INFO_LINES,
        )
        finding = annotate(
            sample,
            settings,
            clinvar_vcf=limited_fixture[1],
            origin=GenotypeOrigin.IMPUTED,
            limited=True,
        )[0]
        assert finding.evidence_tier == "limited"
        assert finding.origin is GenotypeOrigin.IMPUTED

    def test_imputed_dr2_floor_still_drops_a_limited_call(
        self, tmp_path, settings, limited_fixture
    ):
        sample = write_vcf(
            tmp_path / "poor.vcf.gz",
            [
                {
                    "chrom": "22",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "gt": (0, 1),
                    "info": {"IMP": True, "DR2": (0.5,)},
                }
            ],
            contigs=("22",),
            info_lines=IMPUTED_INFO_LINES,
        )
        assert (
            annotate(
                sample,
                settings,
                clinvar_vcf=limited_fixture[1],
                origin=GenotypeOrigin.IMPUTED,
                limited=True,
            )
            == []
        )

    def test_limited_rows_sort_after_standard(self, settings, limited_fixture):
        findings = annotate(
            limited_fixture[0], settings, clinvar_vcf=limited_fixture[1], limited=True
        )
        assert findings[0].evidence_tier == "standard"

    def test_default_tier_is_standard(self, settings, clinvar_vcf, tmp_path):
        sample = write_vcf(
            tmp_path / "ordinary.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        assert (
            annotate(sample, settings, clinvar_vcf=clinvar_vcf)[0].evidence_tier
            == "standard"
        )


class TestReviewStatusToStars:
    def test_maps_known_statuses(self):
        assert review_status_to_stars("practice_guideline") == 4
        assert review_status_to_stars("reviewed_by_expert_panel") == 3
        assert (
            review_status_to_stars(
                "criteria_provided,_multiple_submitters,_no_conflicts"
            )
            == 2
        )
        assert review_status_to_stars("criteria_provided,_single_submitter") == 1
        assert review_status_to_stars("no_assertion_criteria_provided") == 0

    def test_unknown_and_missing_default_to_zero(self):
        assert review_status_to_stars(None) == 0
        assert review_status_to_stars("something_new") == 0


class TestIsPathogenic:
    def test_accepts_pathogenic_classes(self):
        assert is_pathogenic("Pathogenic")
        assert is_pathogenic("Likely_pathogenic")
        assert is_pathogenic("Pathogenic/Likely_pathogenic")

    def test_rejects_benign_and_uncertain(self):
        assert not is_pathogenic("Benign")
        assert not is_pathogenic("Likely_benign")
        assert not is_pathogenic("Uncertain_significance")
        assert not is_pathogenic(None)

    def test_rejects_conflicting_classifications(self):
        """Contains the substring 'pathogenicity' but is not an actionable call.

        Naive substring matching on 'athogenic' would wrongly report this as
        pathogenic, which is why classification uses an explicit allowlist.
        """
        assert not is_pathogenic("Conflicting_classifications_of_pathogenicity")

    def test_accepts_suffixed_pathogenic_forms(self):
        """ClinVar appends modifier tags after "|"; they do not undo the verdict.

        Issue #48: a genuine 2-star "Pathogenic/Likely_pathogenic|risk_factor"
        call was silently dropped by an exact-match allowlist.
        """
        assert is_pathogenic("Pathogenic/Likely_pathogenic|risk_factor")
        assert is_pathogenic("Pathogenic|risk_factor")
        assert is_pathogenic("Likely_pathogenic|association")
        assert is_pathogenic("Pathogenic|drug_response|other")
        assert is_pathogenic("Pathogenic|low_penetrance")
        assert is_pathogenic("Likely_pathogenic|low_penetrance")
        assert is_pathogenic("Pathogenic/Likely_pathogenic|low_penetrance")

    def test_suffixes_do_not_rescue_non_pathogenic_primaries(self):
        """A modifier tag on a benign or conflicting call is still not a finding."""
        assert not is_pathogenic(
            "Conflicting_classifications_of_pathogenicity|risk_factor"
        )
        assert not is_pathogenic("Benign/Likely_benign|drug_response")
        assert not is_pathogenic("Uncertain_significance|risk_factor")
        assert not is_pathogenic("risk_factor")
        assert not is_pathogenic("drug_response")

    def test_accepts_aggregate_primary_classifications(self):
        """Submitters disagreeing between two adjacent levels join them with "/".

        Issue #9. The first string here is verbatim from ClinVar record 9,
        HFE C282Y, a 2-star call carried by consumer arrays -- so this shape
        was being dropped from real reports, not just from the demo. It also
        shows why the comma split has to come first: ClinVar's own term
        "Pathogenic, low penetrance" contains a comma, and CLNSIG is Number=.
        so pysam splits the record into two pieces at it.
        """
        assert is_pathogenic("Pathogenic/Pathogenic,_low_penetrance|risk_factor")
        assert is_pathogenic("Pathogenic/Pathogenic,_low_penetrance")
        assert is_pathogenic("Likely_pathogenic,_low_penetrance")
        assert is_pathogenic("Likely_pathogenic/Likely_risk_allele")
        assert is_pathogenic("Pathogenic/Likely_pathogenic/Likely_risk_allele")

    def test_aggregates_without_a_pathogenic_component_are_rejected(self):
        """The "/" split must not turn any component into a free pass.

        ClinVar never aggregates across the benign/pathogenic divide, so a
        component-wise check stays safe -- but only while every component is
        matched against the allowlist rather than probed for a substring.
        """
        assert not is_pathogenic("Benign/Likely_benign")
        assert not is_pathogenic("Uncertain_significance/Uncertain_risk_allele")
        assert not is_pathogenic("Likely_benign/Established_risk_allele")


class TestClinvarFileDate:
    """annotate records the cached file's date; it does not re-fetch (#31)."""

    def test_yyyymmdd_is_normalized(self, tmp_path):
        path = tmp_path / "clinvar.vcf"
        path.write_text(
            "##fileformat=VCFv4.2\n##fileDate=20260801\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
            encoding="utf-8",
        )
        assert vcf_file_date(path) == "2026-08-01"

    def test_missing_file_returns_none(self, tmp_path):
        assert vcf_file_date(tmp_path / "absent.vcf.gz") is None

    def test_header_without_filedate_returns_none(self, tmp_path):
        path = tmp_path / "clinvar.vcf"
        path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\n", encoding="utf-8")
        assert vcf_file_date(path) is None


class TestSuffixedSignificanceReachesFindings:
    """The false-negative shape from issue #48, end to end (synthetic record)."""

    def test_suffixed_significance_heterozygote_is_reported(self, tmp_path, settings):
        clinvar = write_vcf(
            tmp_path / "clinvar_suffixed.vcf.gz",
            [
                {
                    "chrom": "14",
                    "pos": 5_000_000,
                    "ref": "C",
                    "alt": "T",
                    "id": "99001",
                    "info": {
                        "CLNSIG": "Pathogenic/Likely_pathogenic|risk_factor",
                        "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                        "CLNDN": "synthetic_test_condition",
                        "GENEINFO": "TTN:7273",
                        "RS": "123456",
                    },
                }
            ],
            sample=None,
            contigs=("14",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "14", "pos": 5_000_000, "ref": "C", "alt": "T", "gt": (0, 1)}],
            contigs=("14",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].gene == "TTN"
        assert findings[0].zygosity == "heterozygous"
        assert findings[0].review_stars == 2
        assert findings[0].artifact_reason is None


class TestGenotypeAwareness:
    """A variant is reported only when the sample carries the alt allele."""

    def test_heterozygous_carrier_is_reported(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf)
        assert len(findings) == 1
        assert findings[0].zygosity == "heterozygous"
        assert findings[0].gene == "BRCA1"
        assert findings[0].review_stars == 3

    def test_homozygous_alt_is_reported(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf)
        assert len(findings) == 1
        assert findings[0].zygosity == "homozygous_alt"

    def test_homozygous_reference_is_not_reported(
        self, tmp_path, settings, clinvar_vcf
    ):
        """The critical case: sitting at a pathogenic position is not carrying it."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 0)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []

    def test_no_call_is_not_reported(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (None, None)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []


class TestFiltering:
    def test_benign_variant_is_excluded(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 4000, "ref": "T", "alt": "C", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []

    def test_uncertain_significance_is_excluded(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 5000, "ref": "A", "alt": "T", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []

    def test_low_star_variant_excluded_by_default(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 3000, "ref": "G", "alt": "A", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []

    def test_low_star_variant_included_when_threshold_lowered(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 3000, "ref": "G", "alt": "A", "gt": (0, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf, min_stars=0)
        assert len(findings) == 1
        assert findings[0].review_stars == 0

    def test_different_alt_allele_does_not_match(self, tmp_path, settings, clinvar_vcf):
        """Carrying a different substitution at the same position is not the variant."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "C", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []

    def test_position_absent_from_clinvar_yields_nothing(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 999_999, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []


class TestContigNaming:
    def test_chr_prefixed_sample_matches_bare_clinvar(
        self, tmp_path, settings, clinvar_vcf
    ):
        """Samples may use 'chr1' while ClinVar uses '1'; both must reconcile."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "chr1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
            contigs=("chr1", "chr2"),
        )
        assert len(annotate(sample, settings, clinvar_vcf=clinvar_vcf)) == 1


class TestOriginAndConfidence:
    def test_measured_high_star_finding_is_high_confidence(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        finding = annotate(sample, settings, clinvar_vcf=clinvar_vcf)[0]
        assert finding.origin is GenotypeOrigin.MEASURED
        assert finding.confidence is Confidence.HIGH

    def test_imputed_finding_is_downgraded(self, tmp_path, settings, clinvar_vcf):
        """An imputed pathogenic call must never be presented as high confidence."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "gt": (0, 1),
                    "info": {"DR2": (0.95,), "IMP": True},
                }
            ],
            info_lines=IMPUTED_INFO_LINES,
        )
        finding = annotate(
            sample, settings, clinvar_vcf=clinvar_vcf, origin=GenotypeOrigin.IMPUTED
        )[0]
        assert finding.origin is GenotypeOrigin.IMPUTED
        assert finding.dr2 == pytest.approx(0.95)
        # 3-star ClinVar + DR2 0.95 is the best an imputed call can do: moderate.
        assert finding.confidence is Confidence.MODERATE

    def test_poorly_imputed_finding_is_low_confidence(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "gt": (0, 1),
                    "info": {"DR2": (0.85,), "IMP": True},
                }
            ],
            info_lines=IMPUTED_INFO_LINES,
        )
        finding = annotate(
            sample, settings, clinvar_vcf=clinvar_vcf, origin=GenotypeOrigin.IMPUTED
        )[0]
        assert finding.confidence is Confidence.LOW

    def test_sub_floor_imp_finding_is_dropped(self, tmp_path, settings, clinvar_vcf):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "gt": (0, 1),
                    "info": {"DR2": (0.3,), "IMP": True},
                },
                {
                    "chrom": "1",
                    "pos": 2000,
                    "ref": "A",
                    "alt": "G",
                    "gt": (0, 1),
                    "info": {"DR2": (0.5,), "IMP": True},
                },
                {
                    "chrom": "1",
                    "pos": 3000,
                    "ref": "G",
                    "alt": "A",
                    "gt": (0, 1),
                    "info": {"IMP": True},
                },
            ],
            info_lines=IMPUTED_INFO_LINES,
        )
        assert (
            annotate(
                sample, settings, clinvar_vcf=clinvar_vcf, origin=GenotypeOrigin.IMPUTED
            )
            == []
        )

    def test_directly_typed_site_in_imputed_vcf_keeps_measured_origin(
        self, tmp_path, settings, clinvar_vcf
    ):
        """Beagle output mixes observed and inferred sites; only IMP ones are inferred."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
            info_lines=IMPUTED_INFO_LINES,
        )
        finding = annotate(
            sample, settings, clinvar_vcf=clinvar_vcf, origin=GenotypeOrigin.IMPUTED
        )[0]
        assert finding.origin is GenotypeOrigin.MEASURED

    def test_all_findings_flag_need_for_confirmation(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        assert annotate(sample, settings, clinvar_vcf=clinvar_vcf)[0].needs_confirmation


class TestOrdering:
    def test_findings_sorted_by_review_stars_descending(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)},
                {"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 1)},
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf)
        assert [f.review_stars for f in findings] == [3, 2]


class TestMetadata:
    def test_conditions_parsed_and_placeholders_dropped(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 1)}],
        )
        finding = annotate(sample, settings, clinvar_vcf=clinvar_vcf)[0]
        assert finding.conditions == ["Cystic fibrosis"]

    def test_not_provided_condition_yields_empty_list(
        self, tmp_path, settings, clinvar_vcf
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 3000, "ref": "G", "alt": "A", "gt": (0, 1)}],
        )
        finding = annotate(sample, settings, clinvar_vcf=clinvar_vcf, min_stars=0)[0]
        assert finding.conditions == []


class TestSingleCopyCalls:
    """Issue #58: a single-copy call (a male's X, or Y, or MT) is not a
    Hardy-Weinberg homozygote. `_zygosity` must classify these separately
    (hemizygous / homoplasmic) and `implausible_homozygote` must judge them
    against the frequency itself, never its square, so a real pathogenic
    hemizygous X call at a plausible frequency is reported instead of
    rejected as an implausible-homozygote artifact.
    """

    def test_hemizygous_male_x_at_rare_af_is_reported(self, tmp_path, settings):
        """The headline case for #58: a real finding, wrongly rejected before."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                        "AF_EXAC": 1e-4,
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("X",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex="Male")
        assert len(findings) == 1
        assert findings[0].zygosity == "hemizygous"
        assert findings[0].artifact_reason is None
        assert findings[0].confidence is Confidence.HIGH

    def test_diploid_written_male_x_call_is_hemizygous(self, tmp_path, settings):
        """Beagle output can write X diploid; a 1/1 on X in a male is still one copy."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                        "AF_EXAC": 1e-4,
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
            contigs=("X",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex="Male")
        assert len(findings) == 1
        assert findings[0].zygosity == "hemizygous"
        assert findings[0].artifact_reason is None
        assert findings[0].confidence is Confidence.HIGH

    def test_mt_homoplasmic_call_is_not_hardy_weinberg_rejected(
        self, tmp_path, settings
    ):
        """MT has no Hardy-Weinberg expectation, and no recorded AF here either."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_mitochondrial_condition",
                        "GENEINFO": "MTGENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("MT",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "MT", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("MT",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex=None)
        assert len(findings) == 1
        assert findings[0].zygosity == "homoplasmic"
        assert findings[0].artifact_reason is None

    def test_autosomal_implausible_homozygote_is_still_rejected(
        self, tmp_path, settings
    ):
        """Regression guard: an annotated-rare autosomal homozygote is still
        rejected. The frequency is now explicit (AF_EXAC=1e-5) rather than
        absent, because since #59 absence no longer implies rarity — only an
        annotated frequency below the floor is flagged.
        """
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                        "AF_EXAC": 1e-5,
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].zygosity == "homozygous_alt"
        assert findings[0].artifact_reason

    def test_hemizygous_below_the_floor_is_still_rejected(self, tmp_path, settings):
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                        "AF_EXAC": 1e-6,
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("X",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex="Male")
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert "Hardy-Weinberg" not in findings[0].artifact_reason

    def test_female_x_homozygote_keeps_hardy_weinberg_arithmetic(
        self, tmp_path, settings
    ):
        """Proves sex, not just the chromosome, drives the branch."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                        "AF_EXAC": 1e-4,
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
            contigs=("X",),
        )
        findings = annotate(
            sample, settings, clinvar_vcf=clinvar, inferred_sex="Female"
        )
        assert len(findings) == 1
        assert findings[0].zygosity == "homozygous_alt"
        assert findings[0].artifact_reason

    def test_unknown_sex_diploid_x_call_stays_homozygous(self, tmp_path, settings):
        """Proves the conservative default: no sex evidence, no hemizygous guess."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                        "AF_EXAC": 1e-4,
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
            contigs=("X",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex=None)
        assert len(findings) == 1
        assert findings[0].zygosity == "homozygous_alt"
        assert findings[0].artifact_reason

    def test_heterozygous_male_x_call_is_untouched(self, tmp_path, settings):
        """Guards the explicitly out-of-scope path: het pass-through is unchanged."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
            contigs=("X",),
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, inferred_sex="Male")
        assert len(findings) == 1
        assert findings[0].zygosity == "heterozygous"


class TestMitochondrialFrequency:
    """Issue #244: homoplasmic calls get a per-variant frequency check from
    the gnomAD v3.1 mitochondrial sites VCF when one is installed. Without
    it, the #58 exemption stands.
    """

    def _clinvar(self, tmp_path: Path) -> Path:
        return write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_mitochondrial_condition",
                        "GENEINFO": "MTGENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("MT",),
            info_lines=CLINVAR_INFO_LINES,
        )

    def _sample(self, tmp_path: Path) -> Path:
        return write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "MT", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("MT",),
        )

    def test_af_hom_below_the_floor_is_flagged(self, tmp_path, settings):
        """AF_hom = 1e-6 is below MIN_PLAUSIBLE_HEMIZYGOTE_AF; a real gnomAD
        MT file cannot carry a non-zero AF_hom this small (1/56,434 = 1.8e-5),
        so this branch is pinned with a fixture."""
        mt = write_gnomad_mt_vcf(
            tmp_path / "gnomad.mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 1e-6,
                    "ac_hom": 1,
                    "an": 56_434,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_mt_vcf=mt,
        )
        assert len(findings) == 1
        assert findings[0].zygosity == "homoplasmic"
        assert findings[0].artifact_reason
        assert "56,434" in findings[0].artifact_reason
        assert findings[0].population_af_source == "gnomAD v3.1 mtDNA"

    def test_af_hom_above_the_floor_is_not_flagged(self, tmp_path, settings):
        mt = write_gnomad_mt_vcf(
            tmp_path / "gnomad.mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 2e-3,
                    "ac_hom": 113,
                    "an": 56_434,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_mt_vcf=mt,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None

    def test_no_mt_source_is_unchanged(self, tmp_path, settings):
        """#58 regression guard: without an MT VCF the call is not flagged."""
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
        )
        assert len(findings) == 1
        assert findings[0].zygosity == "homoplasmic"
        assert findings[0].artifact_reason is None

    def test_zero_homoplasmic_observations_in_a_large_survey_is_flagged(
        self, tmp_path, settings
    ):
        mt = write_gnomad_mt_vcf(
            tmp_path / "gnomad.mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.0,
                    "ac_hom": 0,
                    "an": 56_434,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_mt_vcf=mt,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert "56,434" in findings[0].artifact_reason
        assert findings[0].population_af_source == "gnomAD v3.1 mtDNA"

    def test_zero_observations_in_a_small_survey_are_not_flagged(
        self, tmp_path, settings
    ):
        """The branch that would otherwise fire on 0.0 < 1e-5."""
        mt = write_gnomad_mt_vcf(
            tmp_path / "gnomad.mt.vcf.gz",
            [
                {
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.0,
                    "ac_hom": 0,
                    "an": 100,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_mt_vcf=mt,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None

    def test_mt_source_installed_but_no_row_at_this_position_is_not_flagged(
        self, tmp_path, settings
    ):
        """gnomAD excludes artefact-prone regions; absence is not evidence."""
        mt = write_gnomad_mt_vcf(
            tmp_path / "gnomad.mt.vcf.gz",
            [
                {
                    "pos": 2000,
                    "ref": "A",
                    "alt": "G",
                    "af_hom": 0.0,
                    "ac_hom": 0,
                    "an": 56_434,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_mt_vcf=mt,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None


class TestUnknownFrequency:
    """Issue #59: absence of AF_EXAC/AF_TGP/AF_ESP means the frequency is
    unknown, not that the variant is rare. A homozygous call with no AF
    annotation must be reported (with a frequency-unknown caveat and capped
    confidence), not rejected as an implausible-homozygote artifact.
    """

    def test_homozygote_with_no_af_annotation_is_reported(self, tmp_path, settings):
        """The headline case for #59: a real finding, wrongly rejected before."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].zygosity == "homozygous_alt"
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is not None
        assert "No population frequency" in findings[0].frequency_caveat
        assert findings[0].confidence is Confidence.MODERATE

    def test_homozygote_annotated_below_the_floor_is_still_rejected(
        self, tmp_path, settings
    ):
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                        "AF_EXAC": 1e-5,
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert findings[0].frequency_caveat is None
        assert findings[0].confidence is Confidence.UNRELIABLE

    def test_zero_frequency_is_an_annotation_not_an_absence(self, tmp_path, settings):
        """Proves the code distinguishes 0.0 from None rather than leaning on
        truthiness."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                        "AF_TGP": 0.0,
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert findings[0].frequency_caveat is None

    def test_annotated_common_homozygote_has_neither(self, tmp_path, settings):
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                        "AF_EXAC": 0.2,
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is None
        assert findings[0].confidence is Confidence.HIGH

    def test_heterozygous_call_with_no_af_gets_no_caveat(self, tmp_path, settings):
        """Guards the explicitly out-of-scope heterozygous path."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_condition",
                        "GENEINFO": "GENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is None
        assert findings[0].artifact_reason is None


class TestGnomadFrequency:
    """Issue #4: a local gnomAD table as a fourth, much more complete source of
    population frequency. Every ClinVar record here carries none of the three
    legacy AF fields — the 93.9% case the issue exists for — so any plausible
    frequency in these tests came from gnomAD alone.
    """

    def _clinvar(self, tmp_path: Path, *, extra_info: dict | None = None) -> Path:
        info = {
            "CLNSIG": "Pathogenic",
            "CLNREVSTAT": "reviewed_by_expert_panel",
            "CLNDN": "Some_condition",
            "GENEINFO": "GENE:1",
        }
        info.update(extra_info or {})
        return write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": info,
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )

    def test_gnomad_zero_row_flags_the_homozygote(self, tmp_path, settings):
        """The headline case: this behaviour does not exist without gnomAD."""
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert "gnomAD" in findings[0].artifact_reason
        assert "1,400,000" in findings[0].artifact_reason
        assert findings[0].frequency_caveat is None
        assert findings[0].confidence is Confidence.UNRELIABLE

    def test_gnomad_frequency_above_the_floor_is_reported_plainly(
        self, tmp_path, settings
    ):
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 500,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is None
        assert findings[0].population_af == 0.02
        assert "gnomAD" in findings[0].population_af_source
        assert findings[0].confidence is Confidence.HIGH

    def test_gnomad_frequency_below_the_floor_carries_hardy_weinberg_wording(
        self, tmp_path, settings
    ):
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 1e-5,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert "Hardy-Weinberg" in findings[0].artifact_reason
        assert "never seen once" not in findings[0].artifact_reason

    def test_no_gnomad_row_for_this_key_gets_the_gnomad_consulted_caveat(
        self, tmp_path, settings
    ):
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            # A row exists in the table, but not at the position looked up.
            [
                {
                    "chrom": "1",
                    "pos": 2000,
                    "ref": "C",
                    "alt": "T",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 500,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat
        assert "gnomAD" in findings[0].frequency_caveat

    def test_no_table_at_all_reproduces_todays_behaviour(self, tmp_path, settings):
        """The compatibility guard for every existing user; do not skip it."""
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        findings = annotate(
            sample,
            settings,
            clinvar_vcf=clinvar,
            gnomad_table=tmp_path / "does-not-exist.tsv.gz",
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is not None
        assert "gnomAD" not in findings[0].frequency_caveat
        assert findings[0].confidence is Confidence.MODERATE

    def test_max_across_sources_wins_when_gnomad_says_rarer(self, tmp_path, settings):
        """gnomAD and ClinVar disagree; the maximum wins, which is the
        conservative direction — the check fires on a *low* frequency."""
        clinvar = self._clinvar(tmp_path, extra_info={"AF_TGP": 0.002})
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].population_af == pytest.approx(0.002)

    def test_gnomad_can_rescue_a_call_clinvar_alone_would_flag(
        self, tmp_path, settings
    ):
        """A finding suppressed today that should not be."""
        clinvar = self._clinvar(tmp_path, extra_info={"AF_EXAC": 1e-5})
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.03,
                    "an": 1_400_000,
                    "nhomalt": 500,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None

    def test_group_frequencies_reach_the_finding(self, tmp_path, settings):
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 500,
                    "groups": {"afr": (0.0012, 38_400), "nfe": (0.031, 1_200_000)},
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].population_af_by_group == {
            "afr": 0.0012,
            "nfe": 0.031,
        }

    def test_continental_columns_do_not_change_the_plausibility_verdict(
        self, tmp_path, settings
    ):
        """Same sample, two tables: one with group columns, one without.

        Continental AF is below MIN_PLAUSIBLE_HOMOZYGOTE_AF while the
        grpmax/global `af` is above it. If the gate were later routed
        through the group figure this would flag the call; it must not.
        """
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )
        above = MIN_PLAUSIBLE_HOMOZYGOTE_AF * 20  # 0.02
        below = MIN_PLAUSIBLE_HOMOZYGOTE_AF / 100  # 1e-5
        with_groups = write_af_table(
            tmp_path / "with.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": above,
                    "an": 1_400_000,
                    "nhomalt": 0,
                    "groups": {"afr": (below, 38_400)},
                }
            ],
        )
        without_groups = write_af_table(
            tmp_path / "without.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": above,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
            version=1,
        )
        a = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=with_groups)[0]
        b = annotate(
            sample, settings, clinvar_vcf=clinvar, gnomad_table=without_groups
        )[0]
        assert a.population_af == b.population_af
        assert a.population_af_source == b.population_af_source
        assert a.artifact_reason == b.artifact_reason
        assert a.frequency_caveat == b.frequency_caveat
        assert a.artifact_reason is None
        assert a.population_af_by_group == {"afr": below}
        assert b.population_af_by_group == {}

    def test_heterozygous_call_with_gnomad_zero_row_is_untouched(
        self, tmp_path, settings
    ):
        """Guards the out-of-scope path: only all-alt calls are judged."""
        clinvar = self._clinvar(tmp_path)
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(sample, settings, clinvar_vcf=clinvar, gnomad_table=gnomad)
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is None

    def test_hemizygous_male_x_with_gnomad_af_improves_over_unknown_frequency(
        self, tmp_path, settings
    ):
        """Proves the #58 branch improves rather than regresses: today's rule
        flags a hemizygous call with no recorded frequency, but a plausible
        gnomAD frequency clears it."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_X_linked_condition",
                        "GENEINFO": "XGENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("X",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("X",),
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "X",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.02,
                    "an": 1_400_000,
                    "nhomalt": 500,
                }
            ],
        )
        findings = annotate(
            sample,
            settings,
            clinvar_vcf=clinvar,
            gnomad_table=gnomad,
            inferred_sex="Male",
        )
        assert len(findings) == 1
        assert findings[0].zygosity == "hemizygous"
        assert findings[0].artifact_reason is None

    def test_mt_homoplasmic_call_stays_exempt_even_with_a_gnomad_zero_row(
        self, tmp_path, settings
    ):
        """The MT exemption is unconditional against the nuclear table, not
        unconditional: a gnomAD MT sites VCF is a different source (#244)."""
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "reviewed_by_expert_panel",
                        "CLNDN": "Some_mitochondrial_condition",
                        "GENEINFO": "MTGENE:1",
                    },
                }
            ],
            sample=None,
            contigs=("MT",),
            info_lines=CLINVAR_INFO_LINES,
        )
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "MT", "pos": 1000, "ref": "A", "alt": "G", "gt": "1"}],
            contigs=("MT",),
        )
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(
            sample,
            settings,
            clinvar_vcf=clinvar,
            gnomad_table=gnomad,
            inferred_sex=None,
        )
        assert len(findings) == 1
        assert findings[0].zygosity == "homoplasmic"
        assert findings[0].artifact_reason is None

    def test_nhomalt_zero_and_none_produce_different_artifact_text(
        self, tmp_path, settings
    ):
        """Pins the one place `nhomalt` is used, ahead of the follow-up that
        replaces the AF^2 inference with a direct nhomalt test."""
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )

        clinvar_zero = self._clinvar(tmp_path)
        gnomad_zero = write_af_table(
            tmp_path / "gnomad-zero.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        zero_findings = annotate(
            sample, settings, clinvar_vcf=clinvar_zero, gnomad_table=gnomad_zero
        )

        clinvar_none = self._clinvar(tmp_path)
        gnomad_none = write_af_table(
            tmp_path / "gnomad-none.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 0.0,
                    "an": 1_400_000,
                    "nhomalt": None,
                }
            ],
        )
        none_findings = annotate(
            sample, settings, clinvar_vcf=clinvar_none, gnomad_table=gnomad_none
        )

        assert zero_findings[0].artifact_reason != none_findings[0].artifact_reason
        assert "no homozygote among them" in zero_findings[0].artifact_reason
        assert "no homozygote among them" not in none_findings[0].artifact_reason


class TestMeasuredHomozygoteRate:
    """Issue #21: gnomAD's own homozygote count decides, where it has one.

    The first two tests differ in exactly one table field, which is the
    cleanest statement of what this change does: a variant too rare for
    Hardy-Weinberg to allow a homozygote is reported anyway once gnomAD says
    it has seen homozygotes, and rejected as before when it has not.
    """

    def _clinvar(self, tmp_path: Path, *, extra_info: dict | None = None) -> Path:
        info = {
            "CLNSIG": "Pathogenic",
            "CLNREVSTAT": "reviewed_by_expert_panel",
            "CLNDN": "Some_condition",
            "GENEINFO": "GENE:1",
        }
        info.update(extra_info or {})
        return write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "1",
                    "info": info,
                }
            ],
            sample=None,
            contigs=("1",),
            info_lines=CLINVAR_INFO_LINES,
        )

    def _sample(self, tmp_path: Path) -> Path:
        return write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
        )

    def test_counted_homozygotes_rescue_a_call_the_frequency_rejects(
        self, tmp_path, settings
    ):
        """A finding today's rule deletes. af=5e-4 is below the floor, but
        gnomAD saw 40 homozygotes among 700,000 people."""
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 5e-4,
                    "an": 1_400_000,
                    "nhomalt": 40,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_table=gnomad,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None
        assert findings[0].frequency_caveat is None
        assert findings[0].confidence is Confidence.HIGH

    def test_the_same_row_with_no_counted_homozygotes_is_still_rejected(
        self, tmp_path, settings
    ):
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 5e-4,
                    "an": 1_400_000,
                    "nhomalt": 0,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path),
            gnomad_table=gnomad,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason
        assert "Hardy-Weinberg" in findings[0].artifact_reason
        assert findings[0].confidence is Confidence.UNRELIABLE

    def test_the_count_outranks_a_clinvar_frequency_too(self, tmp_path, settings):
        """Whichever source supplied the frequency, an observation beats a
        prediction made from it."""
        gnomad = write_af_table(
            tmp_path / "gnomad.tsv.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "af": 5e-4,
                    "an": 1_400_000,
                    "nhomalt": 40,
                }
            ],
        )
        findings = annotate(
            self._sample(tmp_path),
            settings,
            clinvar_vcf=self._clinvar(tmp_path, extra_info={"AF_EXAC": 5e-4}),
            gnomad_table=gnomad,
        )
        assert len(findings) == 1
        assert findings[0].artifact_reason is None


class TestAssayedPositions:
    def test_canonical_chrom_normalizes_names(self):
        assert canonical_chrom("chr1") == "1"
        assert canonical_chrom("1") == "1"
        assert canonical_chrom("chrX") == "X"
        assert canonical_chrom("X") == "X"
        assert canonical_chrom("chrM") == "MT"
        assert canonical_chrom("M") == "MT"
        assert canonical_chrom("chrMT") == "MT"
        assert canonical_chrom("MT") == "MT"

    def test_assayed_positions_extracts_positions_including_homref(self, tmp_path):
        vcf = write_vcf(
            tmp_path / "sample.vcf.gz",
            [
                {"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G", "gt": (0, 1)},
                {"chrom": "1", "pos": 200, "ref": "C", "alt": "T", "gt": (1, 1)},
                {"chrom": "chrM", "pos": 300, "ref": "G", "alt": ".", "gt": (0, 0)},
            ],
            contigs=("chr1", "1", "chrM"),
        )
        positions = assayed_positions(vcf)
        assert positions == {("1", 100), ("1", 200), ("MT", 300)}


class TestAnnotateInheritance:
    def test_annotate_populates_inheritance_from_clingen(self, tmp_path, settings):
        sample = write_vcf(
            tmp_path / "sample.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "12345",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                        "GENEINFO": "CUSTOMGENE:9999",
                        "CLNDN": "Test_Disease",
                    },
                }
            ],
            sample=None,
            info_lines=(
                '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="x">',
                '##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="x">',
                '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="x">',
                '##INFO=<ID=CLNDN,Number=.,Type=String,Description="x">',
            ),
        )
        clingen_csv = tmp_path / "clingen.csv"
        clingen_csv.write_text(
            "GENE SYMBOL,MOI,CLASSIFICATION\nCUSTOMGENE,AR,Definitive\n",
            encoding="utf-8",
        )
        findings = annotate(
            sample,
            settings,
            clinvar_vcf=clinvar,
            clingen_table=clingen_csv,
        )
        assert len(findings) == 1
        assert findings[0].inheritance == "AR"
        assert (
            findings[0].inheritance_source
            == "ClinGen gene-disease validity (Definitive)"
        )

    def test_annotate_without_clingen_table_defaults_to_unknown(
        self, tmp_path, settings
    ):
        sample = write_vcf(
            tmp_path / "sample.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        clinvar = write_vcf(
            tmp_path / "clinvar.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "A",
                    "alt": "G",
                    "id": "12345",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                        "GENEINFO": "CUSTOMGENE:9999",
                        "CLNDN": "Test_Disease",
                    },
                }
            ],
            sample=None,
            info_lines=(
                '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="x">',
                '##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="x">',
                '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="x">',
                '##INFO=<ID=CLNDN,Number=.,Type=String,Description="x">',
            ),
        )
        findings = annotate(
            sample,
            settings,
            clinvar_vcf=clinvar,
            clingen_table=tmp_path / "absent.csv",
        )
        assert len(findings) == 1
        assert findings[0].inheritance == "unknown"
        assert findings[0].inheritance_source == ""

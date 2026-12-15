"""Tests for PharmCAT report parsing.

The behaviour that matters is refusal: genes whose clinically relevant variation
is structural must be reported as uncallable rather than given a confident
diplotype derived from the subset of positions an array happens to cover.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from gene_analyser import pgx
from gene_analyser.actionability import normalise_gene
from gene_analyser.config import Settings
from gene_analyser.models import Confidence, GenotypeOrigin, PgxFinding, SourceKind
from gene_analyser.pgx import (
    HLA_B_5701_NEGATIVE_PHENOTYPE,
    HLA_B_5701_POSITIVE_PHENOTYPE,
    HLA_B_5701_TAG,
    HLA_B_REMAINING_UNCALLABLE,
    HLA_B_REMAINING_UNCALLABLE_POSITIVE,
    MT_RNR1_NEGATIVE_PHENOTYPE,
    MT_RNR1_POSITIVE_PHENOTYPE,
    MT_RNR1_TAG,
    STRUCTURALLY_UNCALLABLE,
    PgxError,
    TagObservation,
    apply_tagged_calls,
    find_report_json,
    lookup_tag_in_vcf,
    measured_tag,
    parse_report,
    tagged_hla_b_5701,
    tagged_mt_rnr1,
)
from gene_analyser.source_words import source_words

from .conftest import IMPUTED_INFO_LINES, write_text_vcf, write_vcf


def write_report(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "sample.report.json"
    path.write_text(json.dumps(payload))
    return path


class TestGeneParsing:
    def test_extracts_diplotype_and_phenotype(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2C19",
                            "sourceDiplotypes": [
                                {
                                    "label": "*1/*2",
                                    "phenotypes": ["Intermediate Metabolizer"],
                                }
                            ],
                        }
                    ]
                }
            },
        )
        findings = {f.gene: f for f in parse_report(report)}
        assert findings["CYP2C19"].diplotype == "*1/*2"
        assert findings["CYP2C19"].phenotype == "Intermediate Metabolizer"

    def test_handles_flat_gene_list_shape(self, tmp_path):
        """PharmCAT's schema has varied across versions."""
        report = write_report(
            tmp_path,
            {"genes": [{"gene": "TPMT", "diplotypes": [{"label": "*1/*1"}]}]},
        )
        assert {f.gene for f in parse_report(report)} >= {"TPMT"}

    def test_handles_gene_reports_shape(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "geneReports": [
                    {"geneSymbol": "DPYD", "diplotypes": [{"label": "*1/*1"}]}
                ]
            },
        )
        assert {f.gene for f in parse_report(report)} >= {"DPYD"}

    def test_unknown_shape_yields_no_crash(self, tmp_path):
        report = write_report(tmp_path, {"unexpected": "structure"})
        findings = parse_report(report)
        # Structurally uncallable genes are still reported: their absence is
        # itself the finding.
        assert {f.gene for f in findings} == set(STRUCTURALLY_UNCALLABLE)


class TestStructurallyUncallableGenes:
    def test_cyp2d6_is_never_given_a_diplotype(self, tmp_path):
        """Even when PharmCAT emits a call, array data cannot support it.

        CYP2D6 activity is driven by gene deletions, duplications and CYP2D7
        hybrids. Copy number is invisible to an array, so a reported *1/*1 would
        mean 'no evidence of variants we can see', not 'normal metabolizer'.
        """
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2D6",
                            "sourceDiplotypes": [
                                {"label": "*1/*1", "phenotypes": ["Normal Metabolizer"]}
                            ],
                        }
                    ]
                }
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2D6"]
        assert finding.diplotype is None
        assert finding.phenotype is None
        assert finding.uncallable_reason is not None
        assert "copy number" in finding.uncallable_reason.lower()
        assert finding.confidence is Confidence.UNRELIABLE

    def test_uncallable_genes_present_even_when_absent_from_report(self, tmp_path):
        report = write_report(tmp_path, {"genes": {"CPIC": []}})
        genes = {f.gene for f in parse_report(report)}
        assert "CYP2D6" in genes
        assert "HLA-B" in genes

    def test_default_hla_b_refusal_names_allopurinol_and_5801(self):
        reason = STRUCTURALLY_UNCALLABLE["HLA-B"]
        assert "58:01" in reason
        assert "allopurinol" in reason.lower()
        assert "57:01" in reason
        assert "15:02" in reason

    def test_uncallable_gene_carries_no_dosing_advice(self, tmp_path):
        """Dosing advice depends on a diplotype that was never determined."""
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {"gene": "CYP2D6", "sourceDiplotypes": [{"label": "*1/*1"}]}
                    ]
                },
                "drugs": [
                    {
                        "name": "codeine",
                        "relatedGenes": ["CYP2D6"],
                        "guidelines": [
                            {
                                "annotations": [
                                    {"drugRecommendation": "Use standard dose."}
                                ]
                            }
                        ],
                    }
                ],
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2D6"]
        assert finding.recommendations == []
        # The drug association is still shown, so the reader learns codeine is
        # affected by a gene this data cannot resolve.
        assert "codeine" in finding.drugs


class TestDrugAssociation:
    def test_drugs_and_recommendations_attach_to_gene(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {"gene": "CYP2C19", "sourceDiplotypes": [{"label": "*1/*2"}]}
                    ]
                },
                "drugs": [
                    {
                        "name": "clopidogrel",
                        "relatedGenes": [{"symbol": "CYP2C19"}],
                        "guidelines": [
                            {
                                "annotations": [
                                    {
                                        "drugRecommendation": "Consider alternative therapy."
                                    }
                                ]
                            }
                        ],
                    }
                ],
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2C19"]
        assert finding.drugs == ["clopidogrel"]
        assert finding.recommendations == ["Consider alternative therapy."]

    def test_duplicate_drugs_are_not_repeated(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {"gene": "CYP2C19", "sourceDiplotypes": [{"label": "*1/*1"}]}
                    ]
                },
                "drugs": [
                    {"name": "clopidogrel", "relatedGenes": ["CYP2C19"]},
                    {"name": "clopidogrel", "relatedGenes": ["CYP2C19"]},
                ],
            },
        )
        assert {f.gene: f for f in parse_report(report)}["CYP2C19"].drugs == [
            "clopidogrel"
        ]

    def test_cpic_level_a_pair_is_recorded(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2C19",
                            "sourceDiplotypes": [{"label": "*1/*2"}],
                        }
                    ]
                },
                "drugs": {
                    "CPIC Guideline Annotation": {
                        "clopidogrel": {
                            "name": "clopidogrel",
                            "relatedGenes": ["CYP2C19"],
                            "cpicLevel": "A",
                            "guidelines": [
                                {
                                    "annotations": [
                                        {
                                            "drugRecommendation": "Consider alternative therapy."
                                        }
                                    ]
                                }
                            ],
                        }
                    }
                },
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2C19"]
        assert finding.drugs == ["clopidogrel"]
        assert finding.cpic_level_a_drugs == ["clopidogrel"]

    def test_dpwg_row_is_not_a_level_a_pair(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2C19",
                            "sourceDiplotypes": [{"label": "*1/*2"}],
                        }
                    ]
                },
                "drugs": {
                    "DPWG Guideline Annotation": {
                        "clopidogrel": {
                            "name": "clopidogrel",
                            "relatedGenes": ["CYP2C19"],
                            "guidelines": [
                                {
                                    "source": "DPWG",
                                    "annotations": [
                                        {"drugRecommendation": "DPWG text."}
                                    ],
                                }
                            ],
                        }
                    }
                },
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2C19"]
        assert "clopidogrel" in finding.drugs
        assert finding.cpic_level_a_drugs == []

    def test_cpic_without_a_level_field_is_not_invented_as_level_a(self, tmp_path):
        """If PharmCAT JSON has no level, do not guess. Refuse established (#29)."""
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2C19",
                            "sourceDiplotypes": [{"label": "*1/*2"}],
                        }
                    ]
                },
                "drugs": {
                    "CPIC Guideline Annotation": {
                        "clopidogrel": {
                            "name": "clopidogrel",
                            "relatedGenes": ["CYP2C19"],
                        }
                    }
                },
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2C19"]
        assert "clopidogrel" in finding.drugs
        assert finding.cpic_level_a_drugs == []

    def test_related_drugs_level_a_is_recorded(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "CYP2C19",
                            "sourceDiplotypes": [{"label": "*1/*2"}],
                            "relatedDrugs": [
                                {
                                    "name": "clopidogrel",
                                    "source": "CPIC",
                                    "cpicLevel": "A",
                                }
                            ],
                        }
                    ]
                }
            },
        )
        finding = {f.gene: f for f in parse_report(report)}["CYP2C19"]
        assert finding.cpic_level_a_drugs == ["clopidogrel"]

    def test_drug_for_unknown_gene_is_ignored(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {"gene": "CYP2C19", "sourceDiplotypes": [{"label": "*1/*1"}]}
                    ]
                },
                "drugs": [{"name": "warfarin", "relatedGenes": ["VKORC1"]}],
            },
        )
        assert (
            "warfarin" not in {f.gene: f for f in parse_report(report)}["CYP2C19"].drugs
        )


class TestConfidence:
    def test_imputed_call_is_low_confidence(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [{"gene": "TPMT", "sourceDiplotypes": [{"label": "*1/*1"}]}]
                }
            },
        )
        finding = {
            f.gene: f for f in parse_report(report, origin=GenotypeOrigin.IMPUTED)
        }["TPMT"]
        assert finding.confidence is Confidence.LOW

    def test_measured_call_is_moderate_not_high(self, tmp_path):
        """Array-based star-allele calling is never high confidence: the array
        covers only some of the positions that define each allele."""
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [{"gene": "TPMT", "sourceDiplotypes": [{"label": "*1/*1"}]}]
                }
            },
        )
        assert {f.gene: f for f in parse_report(report)}[
            "TPMT"
        ].confidence is Confidence.MODERATE


class TestSuppliedReport:
    """`docker run` is unavailable from inside a container, so the stage has to
    accept a report produced alongside it."""

    def test_supplied_report_is_parsed_without_running_pharmcat(
        self, tmp_path, monkeypatch
    ):
        def explode(*args, **kwargs):
            raise AssertionError("PharmCAT must not be invoked when a report is given")

        monkeypatch.setattr(pgx, "run_pharmcat", explode)

        report = tmp_path / "supplied.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "CYP2C19",
                                "sourceDiplotypes": [{"label": "*1/*2"}],
                            }
                        ]
                    }
                }
            )
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        assert any(f.gene == "CYP2C19" for f in findings)

    def test_missing_supplied_report_is_an_actionable_error(self, tmp_path):
        with pytest.raises(pgx.PgxError, match="not found"):
            pgx.analyse(
                tmp_path / "unused.vcf.gz",
                "s",
                Settings(),
                report_json=tmp_path / "absent.json",
            )

    def test_cyp2d6_is_still_suppressed_from_a_supplied_report(self, tmp_path):
        """The refusal lives in parsing, so it must survive this path too."""
        report = tmp_path / "supplied.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {"gene": "CYP2D6", "sourceDiplotypes": [{"label": "*1/*1"}]}
                        ]
                    }
                }
            )
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        cyp2d6 = next(f for f in findings if f.gene == "CYP2D6")
        assert cyp2d6.diplotype is None
        assert cyp2d6.uncallable_reason


class TestPharmcatVersion:
    def test_pinned_image_tag_is_the_version(self):
        assert pgx.version_from_image("pgkb/pharmcat:3.4.0") == "3.4.0"

    def test_latest_tag_is_not_a_version(self):
        assert pgx.version_from_image("pgkb/pharmcat:latest") is None

    def test_report_json_version_is_read(self, tmp_path):
        path = write_report(tmp_path, {"pharmcatVersion": "3.4.0", "genes": {}})
        assert pgx.version_from_report(path) == "3.4.0"

    def test_image_tag_wins_over_report(self, tmp_path):
        path = write_report(tmp_path, {"pharmcatVersion": "3.3.0"})
        assert pgx.resolve_version("pgkb/pharmcat:3.4.0", path) == "3.4.0"


class TestFindReportJson:
    def test_locates_report(self, tmp_path):
        path = write_report(tmp_path, {"genes": {}})
        assert find_report_json(tmp_path) == path

    def test_raises_with_directory_contents_when_absent(self, tmp_path):
        (tmp_path / "other.txt").write_text("x")
        with pytest.raises(PgxError, match="No PharmCAT report"):
            find_report_json(tmp_path)


def _empty_report(tmp_path: Path) -> Path:
    return write_report(tmp_path, {"genes": {"CPIC": []}})


class TestMeasuredTag:
    """A tagged call is refused unless the defining SNP was assayed."""

    def test_absent_site_is_not_treated_as_reference(self):
        assert measured_tag([], MT_RNR1_TAG) is None
        assert (
            measured_tag(
                [{"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": "0/0"}],
                MT_RNR1_TAG,
            )
            is None
        )

    def test_imp_flagged_row_is_not_measured(self):
        assert (
            measured_tag(
                [
                    {
                        "chrom": "MT",
                        "pos": 1555,
                        "ref": "A",
                        "alt": "G",
                        "gt": "1",
                        "imp": True,
                    }
                ],
                MT_RNR1_TAG,
            )
            is None
        )

    def test_hom_ref_alt_dot_is_measured_negative(self):
        obs = measured_tag(
            [{"chrom": "MT", "pos": 1555, "ref": "A", "alt": ".", "gt": "0"}],
            MT_RNR1_TAG,
        )
        assert obs is not None
        assert obs.alt_copies == 0

    def test_alt_present_is_measured_positive(self):
        obs = measured_tag(
            [{"chrom": "6", "pos": 31_464_003, "ref": "T", "alt": "G", "gt": "0/1"}],
            HLA_B_5701_TAG,
        )
        assert obs is not None
        assert obs.alt_copies == 1

    def test_no_call_genotype_is_not_a_tag(self):
        assert (
            measured_tag(
                [{"chrom": "MT", "pos": 1555, "ref": "A", "alt": "G", "gt": "./."}],
                MT_RNR1_TAG,
            )
            is None
        )

    def test_lookup_in_vcf_skips_imputed_and_reads_assayed_hom_ref(self, tmp_path):
        imputed = write_vcf(
            tmp_path / "imp.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1555,
                    "ref": "A",
                    "alt": "G",
                    "gt": (1,),
                    "info": {"IMP": True},
                }
            ],
            contigs=("MT",),
            info_lines=IMPUTED_INFO_LINES,
        )
        assert lookup_tag_in_vcf(imputed, MT_RNR1_TAG) is None

        assayed = write_text_vcf(
            tmp_path / "assayed.vcf.gz",
            [{"chrom": "MT", "pos": 1555, "ref": "A", "alt": ".", "gt": "0"}],
            contigs=("MT",),
        )
        obs = lookup_tag_in_vcf(assayed, MT_RNR1_TAG)
        assert obs is not None
        assert obs.alt_copies == 0


class TestTaggedMtRnr1:
    def test_positive_wording(self):
        finding = tagged_mt_rnr1(TagObservation(site=MT_RNR1_TAG, alt_copies=1))
        assert finding.gene == "MT-RNR1"
        assert finding.tagged is True
        assert finding.tag_negative is False
        assert finding.uncallable_reason is None
        assert finding.diplotype is not None
        assert "1555" in finding.diplotype
        assert finding.phenotype == MT_RNR1_POSITIVE_PHENOTYPE
        blob = f"{finding.phenotype} {finding.diplotype}".lower()
        assert "not at risk" not in blob

    def test_negative_wording_is_snp_not_detected_not_not_at_risk(self):
        finding = tagged_mt_rnr1(TagObservation(site=MT_RNR1_TAG, alt_copies=0))
        assert finding.phenotype == MT_RNR1_NEGATIVE_PHENOTYPE
        assert "this SNP not detected" in finding.phenotype
        assert "other variants not tested" in finding.phenotype
        assert "not at risk" not in finding.phenotype.lower()
        assert finding.tagged is True
        assert finding.tag_negative is True


class TestTaggedHlaB5701:
    def test_positive_states_european_accuracy(self):
        finding = tagged_hla_b_5701(TagObservation(site=HLA_B_5701_TAG, alt_copies=1))
        assert finding.gene == "HLA-B*57:01"
        assert finding.tagged is True
        assert finding.tag_negative is False
        assert finding.phenotype == HLA_B_5701_POSITIVE_PHENOTYPE
        assert "99%" in finding.phenotype
        assert "European" in finding.phenotype
        assert "abacavir" in [d.lower() for d in finding.drugs]
        blob = f"{finding.phenotype} {finding.diplotype}".lower()
        assert "hla-b clear" not in blob

    def test_negative_is_not_hla_b_clear(self):
        finding = tagged_hla_b_5701(TagObservation(site=HLA_B_5701_TAG, alt_copies=0))
        assert finding.phenotype == HLA_B_5701_NEGATIVE_PHENOTYPE
        assert "not HLA-B clear" in finding.phenotype
        assert "99%" in finding.phenotype
        assert "European" in finding.phenotype
        # The phrase "HLA-B clear" may appear only as a negation.
        assert "not HLA-B clear" in finding.phenotype
        assert finding.phenotype.lower().count("hla-b clear") == 1
        assert finding.tag_negative is True

    def test_flucloxacillin_included_when_in_existing_drugs(self):
        existing = PgxFinding(
            gene="HLA-B",
            drugs=["abacavir", "flucloxacillin", "allopurinol"],
            origin=GenotypeOrigin.MEASURED,
        )
        finding = tagged_hla_b_5701(
            TagObservation(site=HLA_B_5701_TAG, alt_copies=1), existing=existing
        )
        assert "abacavir" in finding.drugs
        assert "flucloxacillin" in finding.drugs
        assert "allopurinol" not in finding.drugs

    def test_flucloxacillin_not_invented_when_absent_from_existing_drugs(self):
        existing = PgxFinding(
            gene="HLA-B",
            drugs=["abacavir", "allopurinol"],
            origin=GenotypeOrigin.MEASURED,
        )
        finding = tagged_hla_b_5701(
            TagObservation(site=HLA_B_5701_TAG, alt_copies=1), existing=existing
        )
        assert "abacavir" in finding.drugs
        assert "flucloxacillin" not in finding.drugs
        assert "allopurinol" not in finding.drugs


class TestApplyTaggedCalls:
    def test_unassayed_emits_no_tagged_call(self, tmp_path):
        findings = parse_report(_empty_report(tmp_path))
        by_gene = {f.gene: f for f in apply_tagged_calls(findings, [])}
        assert "HLA-B*57:01" not in by_gene
        mt = by_gene.get("MT-RNR1")
        assert mt is None or mt.tagged is False
        assert by_gene["HLA-B"].uncallable_reason
        assert by_gene["HLA-B"].diplotype is None
        assert by_gene["CYP2D6"].diplotype is None
        assert by_gene["HLA-A"].uncallable_reason

    def test_measured_tags_replace_mt_rnr1_and_add_hla_proxy(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "MT-RNR1",
                            "sourceDiplotypes": [
                                {
                                    "label": "Unknown/Unknown",
                                    "phenotypes": ["No Result"],
                                }
                            ],
                            "relatedDrugs": ["gentamicin"],
                        },
                        {
                            "gene": "CYP2D6",
                            "sourceDiplotypes": [
                                {"label": "*1/*1", "phenotypes": ["Normal Metabolizer"]}
                            ],
                        },
                    ]
                }
            },
        )
        parsed = parse_report(report)
        out = apply_tagged_calls(
            parsed,
            [
                TagObservation(site=MT_RNR1_TAG, alt_copies=0),
                TagObservation(site=HLA_B_5701_TAG, alt_copies=0),
            ],
        )
        by_gene = {f.gene: f for f in out}
        assert by_gene["MT-RNR1"].tagged is True
        assert by_gene["MT-RNR1"].uncallable_reason is None
        assert "this SNP not detected" in by_gene["MT-RNR1"].phenotype
        assert "other variants not tested" in by_gene["MT-RNR1"].phenotype
        assert "not at risk" not in by_gene["MT-RNR1"].phenotype.lower()
        assert by_gene["HLA-B*57:01"].tagged is True
        assert "not HLA-B clear" in by_gene["HLA-B*57:01"].phenotype
        assert by_gene["HLA-B"].uncallable_reason == HLA_B_REMAINING_UNCALLABLE
        assert by_gene["HLA-B"].diplotype is None
        assert by_gene["HLA-A"].uncallable_reason
        assert by_gene["HLA-A"].diplotype is None
        assert by_gene["CYP2D6"].diplotype is None
        assert by_gene["CYP2D6"].uncallable_reason

    def test_analyse_uses_vcf_and_refuses_unassayed_tag(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            pgx,
            "run_pharmcat",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("PharmCAT must not run")
            ),
        )
        report = _empty_report(tmp_path)
        # VCF has neither tag site.
        vcf = write_vcf(
            tmp_path / "geno.vcf.gz",
            [{"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": (0, 1)}],
            contigs=("1", "MT", "6"),
        )
        findings = pgx.analyse(vcf, "s", Settings(), report_json=report)
        by_gene = {f.gene: f for f in findings}
        assert "HLA-B*57:01" not in by_gene
        assert by_gene["HLA-B"].tagged is False
        assert by_gene["HLA-B"].uncallable_reason
        assert by_gene["CYP2D6"].diplotype is None

    def test_analyse_emits_tagged_calls_from_measured_vcf(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            pgx,
            "run_pharmcat",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("PharmCAT must not run")
            ),
        )
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "MT-RNR1",
                            "sourceDiplotypes": [
                                {
                                    "label": "Unknown/Unknown",
                                    "phenotypes": ["No Result"],
                                }
                            ],
                        }
                    ]
                }
            },
        )
        # Two-record VCF: assayed MT ref, assayed HLA-B tag alt.
        # write_text_vcf for MT ALT='.'; write_vcf for HLA then... one VCF.
        vcf = write_text_vcf(
            tmp_path / "geno.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1555,
                    "id": "rs267606617",
                    "ref": "A",
                    "alt": ".",
                    "gt": "0",
                },
                {
                    "chrom": "6",
                    "pos": 31_464_003,
                    "id": "rs2395029",
                    "ref": "T",
                    "alt": "G",
                    "gt": "0/1",
                },
            ],
            contigs=("MT", "6"),
        )
        findings = pgx.analyse(vcf, "s", Settings(), report_json=report)
        by_gene = {f.gene: f for f in findings}
        assert by_gene["MT-RNR1"].tagged is True
        assert by_gene["MT-RNR1"].phenotype == MT_RNR1_NEGATIVE_PHENOTYPE
        assert by_gene["HLA-B*57:01"].tagged is True
        assert by_gene["HLA-B*57:01"].phenotype == HLA_B_5701_POSITIVE_PHENOTYPE
        assert "European" in by_gene["HLA-B*57:01"].phenotype
        assert "99%" in by_gene["HLA-B*57:01"].phenotype
        assert by_gene["HLA-B"].uncallable_reason == HLA_B_REMAINING_UNCALLABLE_POSITIVE
        assert by_gene["HLA-A"].uncallable_reason
        assert by_gene["CYP2D6"].diplotype is None

    def test_positive_tag_remaining_reason_and_drug_separation(self):
        existing = PgxFinding(
            gene="HLA-B",
            drugs=["abacavir", "flucloxacillin", "allopurinol"],
            uncallable_reason=STRUCTURALLY_UNCALLABLE["HLA-B"],
            origin=GenotypeOrigin.MEASURED,
        )
        out = apply_tagged_calls(
            [existing], [TagObservation(site=HLA_B_5701_TAG, alt_copies=1)]
        )
        by_gene = {f.gene: f for f in out}
        assert by_gene["HLA-B*57:01"].drugs == ["abacavir", "flucloxacillin"]
        assert by_gene["HLA-B"].drugs == ["allopurinol"]
        assert by_gene["HLA-B"].uncallable_reason == HLA_B_REMAINING_UNCALLABLE_POSITIVE
        assert "negative" not in by_gene["HLA-B"].uncallable_reason.lower()


class TestGenotypeKeyed:
    def test_vkorc1_parsed_as_callable_without_phenotype(self, tmp_path):
        report = write_report(
            tmp_path,
            {
                "genes": {
                    "CPIC": [
                        {
                            "gene": "VKORC1",
                            "sourceDiplotypes": [
                                {"label": "-1639G>A C/T", "phenotypes": ["n/a"]}
                            ],
                            "relatedDrugs": [
                                {"name": "warfarin", "source": "CPIC", "cpicLevel": "A"}
                            ],
                        }
                    ]
                }
            },
        )
        findings = {f.gene: f for f in parse_report(report)}
        vkorc1 = findings["VKORC1"]
        assert vkorc1.uncallable_reason is None
        assert vkorc1.diplotype == "-1639G>A C/T"
        assert vkorc1.phenotype is None
        assert vkorc1.drugs == ["warfarin"]

    def test_vkorc1_phrases(self):
        finding_ct = PgxFinding(gene="VKORC1", diplotype="-1639G>A C/T")
        assert (
            pgx.genotype_keyed_phrase(finding_ct)
            == "increased warfarin sensitivity (one copy)"
        )
        assert pgx.is_genotype_keyed_typical(finding_ct) is False

        finding_cc = PgxFinding(gene="VKORC1", diplotype="C/C")
        assert (
            pgx.genotype_keyed_phrase(finding_cc)
            == "usual warfarin sensitivity at this site"
        )
        assert pgx.is_genotype_keyed_typical(finding_cc) is True

        finding_tt = PgxFinding(gene="VKORC1", diplotype="T/T")
        assert (
            pgx.genotype_keyed_phrase(finding_tt)
            == "increased warfarin sensitivity (two copies)"
        )
        assert pgx.is_genotype_keyed_typical(finding_tt) is False

    def test_ifnl3_phrases(self):
        finding_ct = PgxFinding(gene="IFNL3", diplotype="C/T")
        assert (
            pgx.genotype_keyed_phrase(finding_ct)
            == "reduced interferon-response genotype (one copy)"
        )
        assert pgx.is_genotype_keyed_typical(finding_ct) is False

        finding_cc = PgxFinding(gene="IFNL3", diplotype="C/C")
        assert (
            pgx.genotype_keyed_phrase(finding_cc)
            == "favourable interferon-response genotype"
        )
        assert pgx.is_genotype_keyed_typical(finding_cc) is True

    def test_non_genotype_keyed_returns_none(self):
        cyp = PgxFinding(
            gene="CYP2C19", diplotype="*1/*1", phenotype="Normal Metabolizer"
        )
        assert pgx.genotype_keyed_phrase(cyp) is None
        assert pgx.is_genotype_keyed_typical(cyp) is False


class TestSourceKindReasons:
    def test_array_reasons_are_unchanged(self):
        reasons = pgx.structurally_uncallable(source_words(SourceKind.ARRAY))
        assert reasons == pgx.STRUCTURALLY_UNCALLABLE
        assert "array" in reasons["CYP2D6"].lower()
        assert "array" in reasons["HLA-B"].lower()

    def test_wgs_reasons_do_not_say_array(self):
        reasons = pgx.structurally_uncallable(source_words(SourceKind.WGS))
        for text in reasons.values():
            assert "array" not in text.lower()
            assert "chip" not in text.lower()
        assert "this analysis" in reasons["CYP2D6"].lower()
        assert "this analysis" in reasons["HLA-B"].lower()

    def test_parse_report_wgs_kind_does_not_say_array(self, tmp_path):
        report = write_report(tmp_path, {"unexpected": "structure"})
        findings = {f.gene: f for f in parse_report(report, source_kind=SourceKind.WGS)}
        assert "array" not in findings["CYP2D6"].uncallable_reason.lower()
        assert "array" not in findings["HLA-B"].uncallable_reason.lower()
        array_findings = {f.gene: f for f in parse_report(report)}
        assert (
            array_findings["CYP2D6"].uncallable_reason
            == pgx.STRUCTURALLY_UNCALLABLE["CYP2D6"]
        )


class TestFdaLabelFlags:
    """Offline FDA boxed-warning / dosage-section flags (issue #291)."""

    def test_shipped_table_loads_and_validates(self):
        table = pgx.load_fda_labels()
        assert table.pair_count == len(table.entries)
        assert table.citation.strip()
        assert table.notes.strip()
        genes = [entry.gene for entry in table.entries]
        assert all(normalise_gene(gene) == gene for gene in genes)
        keys = [(e.gene, e.drug, e.section) for e in table.entries]
        assert len(set(keys)) == len(keys)
        allowed = {pgx.FdaLabelSection.BOXED_WARNING, pgx.FdaLabelSection.DOSAGE}
        for entry in table.entries:
            assert entry.section in allowed
            assert entry.summary.strip()
            assert entry.checked.strip()

    def test_empty_or_unknown_gene_yields_no_flags(self):
        assert pgx.fda_label_flags([]) == []
        absent = PgxFinding(
            gene="CYP3A5",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=["tacrolimus"],
        )
        assert pgx.fda_label_flags([absent]) == []

    def test_cyp2c19_clopidogrel_is_a_boxed_warning(self):
        finding = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            drugs=["clopidogrel"],
        )
        flags = pgx.fda_label_flags([finding])
        assert len(flags) == 1
        assert flags[0].gene == "CYP2C19"
        assert flags[0].regulator == "US FDA"
        assert flags[0].boxed_warning_drugs == ("clopidogrel",)
        assert flags[0].dose_section_drugs == ()

    def test_table_never_introduces_a_drug_not_on_the_finding(self):
        finding = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            drugs=["voriconazole"],
        )
        assert pgx.fda_label_flags([finding]) == []

    def test_tagged_hla_b_5701_matches_table_hla_b(self):
        finding = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="rs2395029 T (tagged)",
            drugs=["abacavir"],
            tagged=True,
        )
        flags = pgx.fda_label_flags([finding])
        assert len(flags) == 1
        assert flags[0].gene == "HLA-B*57:01"
        assert flags[0].boxed_warning_drugs == ("abacavir",)

    def test_uncallable_finding_yields_no_flag(self):
        finding = PgxFinding(
            gene="CYP2D6",
            uncallable_reason="copy number invisible",
            drugs=["codeine", "tramadol"],
        )
        assert pgx.fda_label_flags([finding]) == []

    def test_label_table_code_path_is_offline(self):
        source = (
            inspect.getsource(pgx.load_fda_labels)
            + inspect.getsource(pgx._fda_labels_cached)
            + inspect.getsource(pgx.fda_label_flags)
        )
        lowered = source.lower()
        for token in ("openfda", "urllib", "requests", "http"):
            assert token not in lowered, token
        assert pgx.FDA_LABELS_PATH.is_file()
        assert pgx.FDA_LABELS_PATH.parent == Path(pgx.__file__).parent

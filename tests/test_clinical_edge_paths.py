"""Characterization tests for clinical edge paths the suite did not reach.

`clinvar.annotate` and `recommend.from_clinical` were split into helpers
without changing behaviour. Branch coverage of the suite at the time showed a
handful of their paths were never executed: a sample record with no ALT, a
carried call whose chromosome ClinVar does not have, a ClinVar record at the
same position with a different REF, a ClinVar record with no GENEINFO, a quiet
carrier with a frequency caveat, and a heterozygote in a gene with mixed
inheritance. These pin what those paths do today, so a later edit cannot
change them silently. The match funnel logged at INFO is pinned too, since
its counters are threaded through the helpers.

Synthetic VCFs only, built with the shared conftest helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from gene_analyser.clinvar import annotate
from gene_analyser.config import Settings
from gene_analyser.models import ClinicalFinding, GenotypeOrigin, SourceKind
from gene_analyser.recommend import (
    PENETRANCE_VARIES,
    Category,
    from_clinical,
)
from gene_analyser.source_words import source_words

from .conftest import CLINVAR_INFO_LINES, write_text_vcf, write_vcf


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


def _clinvar(path: Path, records: list[dict]) -> Path:
    return write_vcf(
        path,
        records,
        sample=None,
        contigs=("1", "2"),
        info_lines=CLINVAR_INFO_LINES,
    )


_BRCA1_AT_1000 = {
    "chrom": "1",
    "pos": 1000,
    "ref": "A",
    "alt": "G",
    "id": "12345",
    "info": {
        "CLNSIG": "Pathogenic",
        "CLNREVSTAT": "reviewed_by_expert_panel",
        "CLNDN": "Hereditary_breast_ovarian_cancer_syndrome",
        "GENEINFO": "BRCA1:672",
    },
}


def _clinvar_log(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "gene_analyser.clinvar" and r.getMessage().startswith("ClinVar:")
    ]


class TestAnnotateSkips:
    def test_record_with_no_alt_is_not_a_carried_site(
        self, tmp_path, settings, clinvar_vcf, caplog
    ):
        sample = write_text_vcf(
            tmp_path / "s.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": "0/1"},
            ],
        )
        with caplog.at_level(logging.INFO, logger="gene_analyser.clinvar"):
            findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf)
        assert [f.pos for f in findings] == [2000]
        assert _clinvar_log(caplog) == [
            "ClinVar: 1 carried sites, 1 matched a ClinVar record, 1 pathogenic at "
            ">=2 stars (dropped 0 sub-floor IMP; 0 additional at 1 star under the "
            "limited-evidence pass)"
        ]

    def test_chromosome_missing_from_clinvar_is_carried_but_never_matched(
        self, tmp_path, settings, clinvar_vcf, caplog
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "3", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
            contigs=("1", "2", "3"),
        )
        with caplog.at_level(logging.INFO, logger="gene_analyser.clinvar"):
            assert annotate(sample, settings, clinvar_vcf=clinvar_vcf) == []
        assert _clinvar_log(caplog) == [
            "ClinVar: 1 carried sites, 0 matched a ClinVar record, 0 pathogenic at "
            ">=2 stars (dropped 0 sub-floor IMP; 0 additional at 1 star under the "
            "limited-evidence pass)"
        ]

    def test_same_position_with_a_different_ref_is_not_the_variant(
        self, tmp_path, settings, caplog
    ):
        clinvar = _clinvar(
            tmp_path / "clinvar.vcf.gz",
            [{**_BRCA1_AT_1000, "ref": "AT", "alt": "A"}],
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        with caplog.at_level(logging.INFO, logger="gene_analyser.clinvar"):
            assert annotate(sample, settings, clinvar_vcf=clinvar) == []
        assert "1 carried sites, 0 matched a ClinVar record" in _clinvar_log(caplog)[0]

    def test_funnel_counts_carried_matched_and_reported(
        self, tmp_path, settings, clinvar_vcf, caplog
    ):
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [
                {"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)},
                {"chrom": "1", "pos": 2000, "ref": "C", "alt": "T", "gt": (0, 0)},
                {"chrom": "1", "pos": 3000, "ref": "G", "alt": "A", "gt": (0, 1)},
                {"chrom": "1", "pos": 4000, "ref": "T", "alt": "C", "gt": (1, 1)},
            ],
        )
        with caplog.at_level(logging.INFO, logger="gene_analyser.clinvar"):
            findings = annotate(sample, settings, clinvar_vcf=clinvar_vcf)
        assert [f.pos for f in findings] == [1000]
        assert _clinvar_log(caplog) == [
            "ClinVar: 3 carried sites, 3 matched a ClinVar record, 1 pathogenic at "
            ">=2 stars (dropped 0 sub-floor IMP; 0 additional at 1 star under the "
            "limited-evidence pass)"
        ]


class TestAnnotateWithoutGeneInfo:
    def test_record_without_geneinfo_has_unknown_inheritance(self, tmp_path, settings):
        info = {k: v for k, v in _BRCA1_AT_1000["info"].items() if k != "GENEINFO"}
        clinvar = _clinvar(
            tmp_path / "clinvar.vcf.gz", [{**_BRCA1_AT_1000, "info": info}]
        )
        sample = write_vcf(
            tmp_path / "s.vcf.gz",
            [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        )
        [finding] = annotate(sample, settings, clinvar_vcf=clinvar)
        assert finding.gene is None
        assert finding.inheritance == "unknown"
        assert finding.inheritance_source == ""
        assert finding.rsid is None


def _finding(**overrides) -> ClinicalFinding:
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


class TestFromClinicalEdgePaths:
    def test_quiet_carrier_keeps_its_frequency_caveat_after_penetrance(self):
        finding = _finding(gene="CFTR", frequency_caveat="Frequency unrecorded.")
        [rec] = from_clinical([finding])
        assert rec.category is Category.FAMILY
        assert rec.caveats == [
            source_words(SourceKind.ARRAY).not_diagnostic,
            PENETRANCE_VARIES,
            "Frequency unrecorded.",
        ]

    def test_mixed_inheritance_heterozygote_gets_confirm_and_family_cards(self):
        finding = _finding(gene="GENEX", inheritance="mixed")
        confirm, family = from_clinical([finding])
        assert confirm.category is Category.CONFIRMATORY
        assert confirm.caveats[:2] == [
            source_words(SourceKind.ARRAY).not_diagnostic,
            PENETRANCE_VARIES,
        ]
        assert confirm.caveats[2] == (
            "More than one inheritance mode is recorded for this gene, so one "
            "copy may or may not be enough to cause the condition. A clinician "
            "can establish which applies here."
        )
        assert len(confirm.caveats) == 3
        assert family.category is Category.FAMILY
        assert family.finding_ref == confirm.finding_ref == "rs1801133"

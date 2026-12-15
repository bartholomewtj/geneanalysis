"""Shared fixtures and helper builders for the split ``test_report_*.py`` suite."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    GenotypeOrigin,
    ImputationQC,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Provenance,
    PRSFinding,
    SourceKind,
)


def _story_finding(**kwargs):
    data = dict(
        id="rs-story",
        name="Story SNP",
        gene="GENE",
        category=Category.NUTRITION,
        tier="preliminary",
        genotype="0/1",
        interpretation="A genotype",
        status=PanelStatus.MEASURED,
        citation="Paper 2020",
        function="Gene function",
        story="Paper finding",
        headline="Headline",
    )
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
                recommendations=[
                    "Reduce the starting dose to 25 mg daily and monitor."
                ],
            ),
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="CYP2D6 activity depends on gene deletions...",
                drugs=["codeine", "tramadol"],
            ),
        ],
    )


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
                "AAA1",
                "rs2300001",
                "Aaa syndrome",
                pos=22_000_001,
                population_af=1e-5,
                population_af_source="gnomAD v4.1 exomes",
            ),
            _plausibility_finding(
                "BBB2",
                "rs2300002",
                "Bbb syndrome",
                pos=22_000_002,
                population_af=2e-2,
                population_af_source="ClinVar AF_EXAC",
            ),
            _plausibility_finding(
                "CCC3",
                "rs2300003",
                "Ccc syndrome",
                pos=22_000_003,
            ),
        ],
    )

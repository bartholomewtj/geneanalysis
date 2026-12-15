"""Deterministic rich AnalysisResult fixture and helpers for section parity tests.

Exercises every section kind, every chapter type, and every finding kind so that
the test spine can assert complete 1:1 coverage between HTML and Markdown.
"""

from __future__ import annotations

import re
from pathlib import Path

from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    CarrierCoverage,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
)


def report_settings(tmp_path: Path | None = None) -> Settings:
    base = tmp_path or Path("/tmp/rich_test")
    return Settings(data_dir=base / "data", results_dir=base / "results")


def rich_result() -> AnalysisResult:
    """Return a deterministic AnalysisResult containing every kind of section and item."""
    prov = Provenance(
        sample_id="rich_sample",
        source="23andMe",
        source_files=["rich_sample_genome.txt"],
        build_original=37,
        build_detected=True,
        snp_count=650_000,
        duplicate_positions_removed=500,
        chip="GSA v3",
        inferred_sex="Female",
        heterozygous_mt_count=2,
    )

    imputation = ImputationQC(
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
            ),
            ChromosomeImputationQC(
                chrom="2",
                sites_input=40_000,
                sites_conformed=39_500,
                sites_dropped_conform=500,
                sites_imputed=2_500_000,
                sites_retained=1_100_000,
                mean_dr2=0.92,
            ),
        ],
    )

    ancestry = AncestryResult(
        panel="1000g",
        superpopulation="EUR",
        confidence=0.98,
        probabilities={"EUR": 0.98, "SAS": 0.01},
        mixture={"EUR": 0.95, "SAS": 0.05},
        coverage=0.85,
        n_variants_used=4_000,
        panel_superpopulations={"1000g": "EUR", "HGDP": "EUR"},
    )

    haplogroups = HaplogroupResult(
        mt_haplogroup="H2a2a1",
        mt_quality="0.95",
        mt_sites_used=15,
        mt_tool="Haplogrep",
        mt_tool_version="3.3.2",
        mt_tree="phylotree-rcrs@17.2",
        y_haplogroup=None,
        y_reason="no Y calls",
        y_sites_used=0,
        y_tool="yhaplo",
    )

    profile = Profile(
        age=44,
        sex_at_birth=SexAtBirth.FEMALE,
        medications=["clopidogrel", "simvastatin"],
    )

    prs = [
        PRSFinding(
            pgs_id="PGS000004",
            trait="Breast cancer",
            score=1.85,
            percentile=92.0,
            weight_mass_coverage=0.95,
            effective_coverage=0.95,
            variants_total=313,
            variants_matched=300,
            match_rate=0.96,
            coverage_tier="reliable",
        ),
        PRSFinding(
            pgs_id="PGS000013",
            trait="Coronary artery disease",
            score=0.45,
            percentile=55.0,
            weight_mass_coverage=0.90,
            effective_coverage=0.90,
            variants_total=1000,
            variants_matched=920,
            match_rate=0.92,
            coverage_tier="reliable",
        ),
        PRSFinding(
            pgs_id="PGS000765",
            trait="Suppressed trait",
            score=0.5,
            percentile=50.0,
            weight_mass_coverage=0.30,
            effective_coverage=0.30,
            variants_total=500,
            variants_matched=150,
            coverage_tier="unreliable",
        ),
    ]

    clinical = [
        ClinicalFinding(
            chrom="17",
            pos=41197708,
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
            chrom="19",
            pos=11200000,
            ref="C",
            alt="T",
            rsid="rs1234567",
            genotype="0/1",
            zygosity="heterozygous",
            gene="LDLR",
            clinical_significance="Likely_pathogenic",
            review_status="criteria_provided,_multiple_submitters,_no_conflicts",
            review_stars=2,
            conditions=["Familial hypercholesterolemia"],
            origin=GenotypeOrigin.IMPUTED,
            dr2=0.92,
        ),
        ClinicalFinding(
            chrom="13",
            pos=32900000,
            ref="T",
            alt="C",
            rsid="rs999888",
            genotype="1/1",
            zygosity="homozygous_alt",
            gene="BRCA2",
            clinical_significance="Pathogenic",
            review_status="reviewed_by_expert_panel",
            review_stars=3,
            conditions=["Hereditary breast ovarian cancer syndrome"],
            origin=GenotypeOrigin.MEASURED,
            artifact_reason="Homozygous rare call",
        ),
        ClinicalFinding(
            chrom="7",
            pos=117199644,
            ref="ATCT",
            alt="A",
            rsid="rs113993960",
            genotype="0/1",
            zygosity="heterozygous",
            gene="CFTR",
            clinical_significance="Pathogenic",
            review_status="reviewed_by_expert_panel",
            review_stars=3,
            conditions=["Cystic fibrosis"],
            origin=GenotypeOrigin.MEASURED,
        ),
        ClinicalFinding(
            chrom="11",
            pos=5248232,
            ref="G",
            alt="A",
            rsid="rs334",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HBB",
            clinical_significance="Pathogenic",
            review_status="criteria_provided,_single_submitter",
            review_stars=1,
            conditions=["Sickle cell anemia"],
            origin=GenotypeOrigin.MEASURED,
        ),
    ]

    pgx_findings = [
        PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            drugs=["clopidogrel"],
            recommendations=["Alternative antiplatelet therapy recommended."],
        ),
        PgxFinding(
            gene="SLCO1B1",
            diplotype="*5/*5",
            phenotype="Poor Function",
            drugs=["simvastatin"],
            recommendations=["Prescribe lower dose or alternative statin."],
        ),
        PgxFinding(
            gene="VKORC1",
            diplotype="-1639G>A",
            phenotype="Intermediate Warfarin Sensitivity",
            drugs=["warfarin"],
        ),
        PgxFinding(
            gene="CYP2D6",
            uncallable_reason="CYP2D6 activity depends on structural variation not assayed by this chip.",
            drugs=["codeine", "tramadol"],
        ),
        PgxFinding(
            gene="TPMT",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=["azathioprine"],
        ),
        PgxFinding(
            gene="DPYD",
            phenotype="Indeterminate",
            drugs=["fluorouracil"],
        ),
    ]

    carrier_cov = [
        CarrierCoverage(
            gene="CFTR",
            condition="Cystic fibrosis",
            inheritance="Autosomal recessive",
            callable=True,
            note="Coverage across CFTR common pathogenic variants.",
            assayed=5,
            imputed=2,
            not_covered=10,
            sites_total=17,
            findings=1,
        ),
    ]

    panel = [
        PanelFinding(
            id="rs-caffeine",
            name="Caffeine Metabolism",
            rsid="rs762551",
            gene="CYP1A2",
            category=Category.NUTRITION,
            tier="preliminary",
            genotype="A/A",
            interpretation="Fast caffeine metaboliser",
            status=PanelStatus.MEASURED,
            citation="Cornelis 2006",
            function="Encodes CYP1A2 which clears caffeine",
            headline="Fast caffeine metabolism",
            story="Study showed fast clearance of dietary caffeine.",
            noteworthy_genotypes=["A/A"],
        ),
        PanelFinding(
            id="rs-muscle",
            name="Muscle Performance",
            rsid="rs1815739",
            gene="ACTN3",
            category=Category.FITNESS_TRAITS,
            tier="supported",
            genotype="C/T",
            interpretation="Mixed muscle fibre types",
            status=PanelStatus.MEASURED,
            citation="Yang 2003",
        ),
        PanelFinding(
            id="rs-lactose",
            name="Lactase Persistence",
            rsid="rs4988235",
            gene="MCM6",
            category=Category.NUTRITION,
            tier="supported",
            genotype="T/T",
            interpretation="Lactase persistent (able to digest lactose in adulthood)",
            status=PanelStatus.IMPUTED,
            citation="Enattah 2002",
            dr2=0.95,
        ),
        PanelFinding(
            id="rs-typical",
            name="Typical Taste Variant",
            rsid="rs713598",
            gene="TAS2R38",
            category=Category.NUTRITION,
            tier="supported",
            genotype="C/C",
            interpretation="Normal bitter taste perception",
            status=PanelStatus.MEASURED,
            citation="Bufe 2005",
        ),
        PanelFinding(
            id="rs-untested",
            name="Untested Sensory Variant",
            rsid="rs123999",
            gene="OR7D4",
            category=Category.NUTRITION,
            tier="preliminary",
            interpretation="Not tested on this chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Keller 2007",
        ),
        PanelFinding(
            id="rs-curiosity",
            name="Asparagus Odour Detection",
            rsid="rs13373837",
            gene="OR2M7",
            category=Category.EYES_SENSES,
            tier="curiosity",
            genotype="G/G",
            interpretation="Can detect asparagus metabolites in urine",
            status=PanelStatus.MEASURED,
            citation="Pelchat 2011",
        ),
    ]

    return AnalysisResult(
        provenance=prov,
        imputation=imputation,
        ancestry=ancestry,
        haplogroups=haplogroups,
        profile=profile,
        prs=prs,
        clinical=clinical,
        pgx=pgx_findings,
        carrier_coverage=carrier_cov,
        panel=panel,
    )


def html_section_ids(html: str) -> list[str]:
    """Return the ordered list of section IDs present in rendered HTML."""
    pattern = re.compile(
        r'(?:<div class="briefing" id="([^"]+)"|<details class="report-section" id="([^"]+)")'
    )
    ids: list[str] = []
    for match in pattern.finditer(html):
        sec_id = match.group(1) or match.group(2)
        if sec_id:
            ids.append(sec_id)
    return ids


def html_section_slices(html: str) -> dict[str, str]:
    """Return {section_id: slice_content} for each section in rendered HTML."""
    ids = html_section_ids(html)
    slices: dict[str, str] = {}
    positions: list[tuple[str, int]] = []
    for sid in ids:
        briefing_m = re.search(rf'<div class="briefing" id="{re.escape(sid)}"', html)
        if briefing_m:
            positions.append((sid, briefing_m.start()))
            continue
        details_m = re.search(
            rf'<details class="report-section" id="{re.escape(sid)}"', html
        )
        if details_m:
            positions.append((sid, details_m.start()))

    for i, (sid, start) in enumerate(positions):
        if i + 1 < len(positions):
            end = positions[i + 1][1]
        else:
            footer_pos = html.find("<footer", start)
            end = footer_pos if footer_pos != -1 else len(html)
        slices[sid] = html[start:end]
    return slices


def markdown_section_slices(md: str) -> dict[str, str]:
    """Return {heading_label: slice_content} split on '^## ' in rendered Markdown."""
    matches = list(re.finditer(r"^##\s+(.+)$", md, re.MULTILINE))
    slices: dict[str, str] = {}
    for i, match in enumerate(matches):
        label = match.group(1).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        slices[label] = md[start:end]
    return slices


def identifiers(text: str) -> set[str]:
    """Extract rsIDs, PGS IDs, and gene symbols from a text block."""
    ids = set(re.findall(r"\b(rs\d+|PGS\d+)\b", text))
    genes = re.findall(r"<code>([A-Z0-9_-]+)</code>|`([A-Z0-9_-]+)`", text)
    for g1, g2 in genes:
        symbol = g1 or g2
        if symbol:
            ids.add(symbol)
    return ids


def shared_caveat_counts(text: str) -> dict[str, int]:
    """How many times each shared caveat appears in a slice of a report.

    Pass one section slice from html_section_slices/markdown_section_slices.
    A value above 1 means a caveat is being repeated per card again.
    """
    from gene_analyser import recommend

    return {c: text.count(c) for c in recommend.SHARED_CAVEATS}

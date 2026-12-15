"""Write docs/demo/display-preview.html — a synthetic filled landing page.

The 5,020-row demo export leaves polygenic scores and ancestry empty, so it
cannot show the briefing / drug-index / gaps layout. This builds a synthetic
AnalysisResult that does, renders landing.html.j2, and writes a self-contained
HTML file. Not anyone's DNA.

    python scripts/render_display_preview.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    Confidence,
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
from gene_analyser.report import build_context, template_environment

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo" / "display-preview.html"

UNCALLABLE = [
    (
        "CYP2D6",
        "CYP2D6 activity depends on copy number an array cannot see.",
        ["codeine", "tramadol", "atomoxetine"],
    ),
    (
        "CYP2C9",
        "Defining positions were not all covered by the array.",
        ["warfarin", "celecoxib"],
    ),
    (
        "SLCO1B1",
        "Defining positions were not all covered by the array.",
        ["atorvastatin", "simvastatin"],
    ),
    (
        "DPYD",
        "Defining positions were not all covered by the array.",
        ["fluorouracil", "capecitabine"],
    ),
    (
        "TPMT",
        "Defining positions were not all covered by the array.",
        ["azathioprine", "mercaptopurine"],
    ),
    (
        "HLA-B",
        "HLA typing is not possible from this array.",
        ["abacavir", "carbamazepine", "allopurinol"],
    ),
    (
        "G6PD",
        "Defining positions were not all covered by the array.",
        ["dapsone", "primaquine"],
    ),
    (
        "UGT1A1",
        "Defining positions were not all covered by the array.",
        ["irinotecan", "atazanavir"],
    ),
]


def result() -> AnalysisResult:
    return AnalysisResult(
        provenance=Provenance(
            sample_id="display-preview",
            source="23andMe",
            source_files=["constructed preview (not a pipeline run)"],
            build_original=37,
            build_detected=True,
            snp_count=600_000,
            chip="Illumina GSA",
            inferred_sex="female",
            synthetic=True,
            analysed_at=datetime(2026, 8, 21),
        ),
        prs=[
            PRSFinding(
                pgs_id="PGS000001",
                trait="Coronary artery disease",
                score=1.41,
                percentile=93.0,
                ancestry_used="EUR",
                weight_mass_coverage=0.92,
                variants_total=1000,
                variants_matched=980,
                variants_maf_filled=20,
                confidence=Confidence.HIGH,
            ),
            PRSFinding(
                pgs_id="PGS000002",
                trait="Type 2 diabetes",
                score=0.40,
                percentile=48.0,
                ancestry_used="EUR",
                weight_mass_coverage=0.88,
                variants_total=800,
                variants_matched=790,
                confidence=Confidence.MODERATE,
            ),
            PRSFinding(
                pgs_id="PGS000003",
                trait="LDL cholesterol",
                score=1.10,
                percentile=91.0,
                ancestry_used="EUR",
                weight_mass_coverage=0.90,
                variants_total=400,
                variants_matched=390,
                confidence=Confidence.HIGH,
            ),
            PRSFinding(
                pgs_id="PGS000004",
                trait="Breast cancer",
                score=2.1,
                percentile=92.0,
                ancestry_used="EUR",
                weight_mass_coverage=0.40,
                variants_total=500,
                variants_matched=200,
                confidence=Confidence.LOW,
            ),
        ],
        clinical=[
            ClinicalFinding(
                gene="BRCA1",
                chrom="17",
                pos=43044295,
                ref="C",
                alt="T",
                rsid="rs80357906",
                genotype="0/1",
                zygosity="heterozygous",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Hereditary breast and ovarian cancer syndrome"],
                origin=GenotypeOrigin.MEASURED,
            ),
            ClinicalFinding(
                gene="HFE",
                chrom="6",
                pos=26092913,
                ref="G",
                alt="A",
                rsid="rs1800562",
                genotype="0/1",
                zygosity="heterozygous",
                clinical_significance="Pathogenic",
                review_stars=2,
                conditions=["Hereditary haemochromatosis"],
                origin=GenotypeOrigin.MEASURED,
            ),
        ],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel", "citalopram", "escitalopram"],
                cpic_level_a_drugs=["clopidogrel"],
                defining_positions_total=12,
                defining_positions_missing=0,
            ),
            PgxFinding(
                gene="ABCG2",
                diplotype="rs2231142 G/G",
                phenotype="Normal Function",
                drugs=["allopurinol", "rosuvastatin"],
                defining_positions_total=1,
                defining_positions_missing=0,
            ),
            *[
                PgxFinding(gene=gene, uncallable_reason=reason, drugs=drugs)
                for gene, reason, drugs in UNCALLABLE
            ],
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T/T",
                phenotype="This SNP not detected; other variants not tested",
                drugs=["abacavir"],
                tagged=True,
                tag_negative=True,
            ),
        ],
        panel=[
            PanelFinding(
                id="lct-test",
                name="Lactase persistence tag",
                gene="LCT",
                category=Category.NUTRITION,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of the European lactase-persistence allele. Usually enough for adult lactose digestion.",
                status=PanelStatus.MEASURED,
                citation="Enattah 2002",
                rsid="rs4988235",
            ),
            PanelFinding(
                id="rs1815739",
                name="ACTN3 R577X",
                gene="ACTN3",
                category=Category.FITNESS_TRAITS,
                tier="preliminary",
                genotype="1/1",
                interpretation="Two copies of the X allele, so no alpha-actinin-3 is made in fast-twitch muscle fibres.",
                status=PanelStatus.MEASURED,
                citation="Yang 2003, Am J Hum Genet",
                rsid="rs1815739",
                function="ACTN3 helps anchor actin filaments in fast skeletal muscle fibres.",
                headline="The “sprinter gene”, which explains very little.",
                story="Yang’s study compared elite white Australian athletes with white controls. RR was 50% of sprint and power athletes versus 30% of controls, while XX was 6% versus 18%; the study reported group differences, not a prediction for one person.",
                topics=["fitness"],
                noteworthy_genotypes=["1/1"],
                for_you="In one Australian study, this call showed up less often among sprint and power athletes than among controls. About one in five Europeans have it. It does not say how you will perform.",
            ),
            PanelFinding(
                id="rs762551",
                name="CYP1A2 caffeine metabolism tag",
                gene="CYP1A2",
                category=Category.NUTRITION,
                tier="preliminary",
                genotype="0/1",
                interpretation="One copy of the slower-metabolism allele.",
                status=PanelStatus.MEASURED,
                citation="Sachse 1999, Br J Clin Pharmacol",
                rsid="rs762551",
                function="CYP1A2 is a liver enzyme that metabolises caffeine and other compounds.",
                headline="A caffeine-metabolism difference that appeared only in smokers.",
                story="Sachse’s study examined 185 healthy Caucasian non-smokers and 51 smokers in Berlin. The urinary ratio did not differ significantly between genotypes in non-smokers, while the 5-hour plasma ratio differed in smokers (P = 0.008), with means of 1.37 for A/A, 0.88 for C/A and 0.82 for C/C; this was a pharmacokinetic group comparison, not a clinical call.",
                topics=["caffeine_alcohol"],
                for_you="If you smoke, caffeine processing sat between the two homozygote groups in one small Berlin study. In non-smokers that study found no difference. Not a caffeine rule.",
            ),
            PanelFinding(
                id="rs9939609",
                name="FTO BMI tag",
                gene="FTO",
                category=Category.METABOLISM,
                tier="preliminary",
                genotype="0/1",
                interpretation="One copy of A, the BMI-raising allele. A small effect.",
                status=PanelStatus.MEASURED,
                citation="Frayling 2007, Science",
                rsid="rs9939609",
                function="FTO is involved in energy balance, although the mechanism behind its common BMI association is not simple.",
                headline="A common weight variant, and still a small one.",
                story="Frayling’s seven adult population-based studies found a median per-study BMI difference of about 0.36 kg/m2 per A copy, across 19,424 white European adults. Across 13 cohorts and 38,759 white European participants, the pooled obesity odds ratio was 1.31 per copy: a population association, not a verdict about an individual.",
                topics=["weight_blood_sugar"],
                noteworthy_genotypes=["1/1"],
                for_you="You have a slightly higher chance of obesity, and a little higher weight on average, than people with no copies of this allele, in European-ancestry studies. Small effect. Not a diagnosis.",
            ),
            PanelFinding(
                id="f5-leiden",
                name="Factor V Leiden",
                gene="F5",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of factor V Leiden. Associated with higher venous thrombosis risk.",
                status=PanelStatus.MEASURED,
                citation="Bertina 1994, Nature",
                rsid="rs6025",
            ),
        ],
        ancestry=AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.97,
            probabilities={"EUR": 0.97},
            coverage=0.88,
            n_variants_used=4000,
        ),
        haplogroups=HaplogroupResult(
            mt_haplogroup="H",
            mt_quality="0.95",
            mt_sites_used=4,
            mt_tree="phylotree-rcrs@17.2",
            y_reason="not determined from this input",
        ),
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
        profile=Profile(
            age=55,
            sex_at_birth=SexAtBirth.FEMALE,
            medications=["clopidogrel", "escitalopram"],
        ),
    )


def main() -> None:
    settings = Settings()
    html = (
        template_environment()
        .get_template("landing.html.j2")
        .render(**build_context(result(), settings))
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

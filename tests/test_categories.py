"""Unit tests for chapter mapping and category classification (issue #234)."""

import pytest

from gene_analyser import recommend
from gene_analyser.categories import (
    CLINICAL_GENE_CATEGORY,
    category_for_clinical,
    category_for_prs,
)
from gene_analyser.config import Settings
from gene_analyser.models import (
    Category,
    ClinicalFinding,
    GenotypeOrigin,
    PRSFinding,
)

TRAIT_TABLE: list[tuple[str, Category]] = [
    # Medications
    ("Warfarin dose", Category.MEDICATIONS),
    ("Statin use", Category.MEDICATIONS),
    ("CYP2C19 activity", Category.MEDICATIONS),
    ("Pharmacogenomic response", Category.MEDICATIONS),
    # Carrier / reproductive / Mendelian
    ("Cystic fibrosis", Category.CARRIER_FAMILY),
    ("Carrier screening for SMA", Category.CARRIER_FAMILY),
    ("Sickle cell", Category.CARRIER_FAMILY),
    ("Beta thalassemia", Category.CARRIER_FAMILY),
    ("Alpha-1 antitrypsin deficiency", Category.CARRIER_FAMILY),
    ("Hereditary hemochromatosis", Category.CARRIER_FAMILY),
    # Cancer
    ("Breast cancer", Category.CANCER),
    ("Ovarian cancer", Category.CANCER),
    ("Prostate cancer", Category.CANCER),
    ("Colorectal cancer", Category.CANCER),
    ("Cutaneous melanoma", Category.CANCER),
    ("Lynch syndrome", Category.CANCER),
    ("Non-Hodgkin lymphoma", Category.CANCER),
    ("Chronic lymphocytic leukaemia", Category.CANCER),
    ("Acute myeloid leukemia", Category.CANCER),
    ("Glioma", Category.CANCER),
    ("Lung carcinoma", Category.CANCER),
    ("Ewing sarcoma", Category.CANCER),
    ("Multiple myeloma", Category.CANCER),
    ("Malignant neoplasm", Category.CANCER),
    ("Brain tumour", Category.CANCER),
    ("Pituitary tumor", Category.CANCER),
    # Heart, blood, clotting
    ("Coronary artery disease", Category.HEART_BLOOD),
    ("Atrial fibrillation", Category.HEART_BLOOD),
    ("Cardiac arrhythmia", Category.HEART_BLOOD),
    ("Ischemic stroke", Category.HEART_BLOOD),
    ("Venous thromboembolism", Category.HEART_BLOOD),
    ("Pulmonary embolism", Category.HEART_BLOOD),
    ("Deep vein thrombosis", Category.HEART_BLOOD),
    ("Brugada syndrome", Category.HEART_BLOOD),
    ("QT interval", Category.HEART_BLOOD),
    ("Coagulation factor levels", Category.HEART_BLOOD),
    ("LDL cholesterol", Category.HEART_BLOOD),
    ("Systolic blood pressure", Category.HEART_BLOOD),
    # Kidney and urinary
    ("Chronic kidney disease", Category.KIDNEY),
    ("IgA nephropathy", Category.KIDNEY),
    ("Renal function", Category.KIDNEY),
    ("Estimated glomerular filtration rate", Category.KIDNEY),
    ("eGFR creatinine", Category.KIDNEY),
    ("Serum urate", Category.KIDNEY),
    ("Uric acid", Category.KIDNEY),
    ("Gout", Category.METABOLISM),
    # Metabolism
    ("Type 2 diabetes", Category.METABOLISM),
    ("BMI", Category.METABOLISM),
    ("Fatty liver disease", Category.METABOLISM),
    ("Hepatic fat content", Category.METABOLISM),
    ("Cirrhosis", Category.METABOLISM),
    ("Bilirubin levels", Category.METABOLISM),
    ("Porphyrins", Category.METABOLISM),
    # Brain and nervous system
    ("Alzheimer's disease", Category.BRAIN_NERVOUS),
    ("Multiple sclerosis", Category.BRAIN_NERVOUS),
    ("Narcolepsy", Category.BRAIN_NERVOUS),
    ("Insomnia", Category.BRAIN_NERVOUS),
    ("Sleep duration", Category.BRAIN_NERVOUS),
    # Eyes and senses
    ("Age-related macular degeneration", Category.EYES_SENSES),
    ("Glaucoma", Category.EYES_SENSES),
    # Immunity and infection
    ("Celiac disease", Category.IMMUNITY_INFECTION),
    ("Crohn's disease", Category.IMMUNITY_INFECTION),
    ("Rheumatoid arthritis", Category.IMMUNITY_INFECTION),
    ("Systemic lupus erythematosus", Category.IMMUNITY_INFECTION),
    ("Asthma", Category.IMMUNITY_INFECTION),
    ("Eczema", Category.IMMUNITY_INFECTION),
    ("Allergic rhinitis", Category.IMMUNITY_INFECTION),
    ("Total IgE", Category.IMMUNITY_INFECTION),
    # Nutrition
    ("Lactose tolerance", Category.NUTRITION),
    ("Coffee consumption", Category.NUTRITION),
    ("Vitamin D levels", Category.NUTRITION),
    ("Alcohol intake", Category.NUTRITION),
    # Fitness and appearance
    ("Height", Category.FITNESS_TRAITS),
    ("Baldness", Category.FITNESS_TRAITS),
    ("Earwax type", Category.FITNESS_TRAITS),
    # Ordering guards
    ("Urinary tract infection", Category.IMMUNITY_INFECTION),  # infection beats tract
    ("Diabetic kidney disease", Category.KIDNEY),  # kidney rule precedes diabetes
    ("Renal cell carcinoma", Category.CANCER),  # cancer precedes kidney
]


@pytest.mark.parametrize(("trait", "expected_category"), TRAIT_TABLE)
def test_prs_category_mapping(trait: str, expected_category: Category) -> None:
    finding = PRSFinding(pgs_id="PGS000001", trait=trait, score=1.0)
    assert category_for_prs(finding) is expected_category


def test_known_traps_produce_no_false_chapter() -> None:
    # "statin" inside "Cystatin C" must not match Category.MEDICATIONS
    cystatin = PRSFinding(pgs_id="PGS000001", trait="Cystatin C", score=1.0)
    assert category_for_prs(cystatin) is Category.OTHER_UNSORTED
    assert category_for_prs(cystatin) is not Category.MEDICATIONS

    # "cad" inside "Cadmium" must not match Category.HEART_BLOOD
    cadmium = PRSFinding(pgs_id="PGS000002", trait="Cadmium", score=1.0)
    assert category_for_prs(cadmium) is Category.OTHER_UNSORTED
    assert category_for_prs(cadmium) is not Category.HEART_BLOOD

    # "ms" inside "Mscore" must not match Category.BRAIN_NERVOUS
    mscore = PRSFinding(pgs_id="PGS000003", trait="Mscore", score=1.0)
    assert category_for_prs(mscore) is Category.OTHER_UNSORTED
    assert category_for_prs(mscore) is not Category.BRAIN_NERVOUS

    # "cad" inside "Cascade" must not match Category.HEART_BLOOD
    cascade = PRSFinding(pgs_id="PGS000005", trait="Cascade", score=1.0)
    assert category_for_prs(cascade) is Category.OTHER_UNSORTED
    assert category_for_prs(cascade) is not Category.HEART_BLOOD

    # Kidney score that mentions Cystatin C alongside eGFR matches KIDNEY via egfr
    combined = PRSFinding(
        pgs_id="PGS000004",
        trait="Estimated glomerular filtration rate (eGFR), creatinine and Cystatin C",
        score=1.0,
    )
    assert category_for_prs(combined) is Category.KIDNEY


@pytest.mark.parametrize(
    "trait",
    [
        "Mean FA in the splenium of the corpus callosum",
        "OD in thalamus",
        "White matter hyperintensity volume",
        "Difficulty not smoking for 1 day",
        "Corticospinal tract volume",
    ],
)
def test_research_traits_route_to_research_only(trait: str) -> None:
    finding = PRSFinding(pgs_id="PGS000001", trait=trait, score=1.0)
    assert category_for_prs(finding) is Category.RESEARCH_ONLY


CANCER_GENES = [
    "BRCA1",
    "BRCA2",
    "PALB2",
    "ATM",
    "CHEK2",
    "TP53",
    "MLH1",
    "MSH2",
    "MSH6",
    "PMS2",
    "EPCAM",
    "APC",
    "MUTYH",
    "CDH1",
    "PTEN",
    "STK11",
    "RB1",
    "VHL",
    "RET",
    "MEN1",
    "SDHB",
    "SDHC",
    "SDHD",
    "BAP1",
    "CDKN2A",
    "WT1",
]


@pytest.mark.parametrize("gene", CANCER_GENES)
def test_moved_cancer_genes(gene: str) -> None:
    assert CLINICAL_GENE_CATEGORY[gene] is Category.CANCER


@pytest.mark.parametrize("gene", ["NF1", "NF2", "TSC1", "TSC2"])
def test_nf_and_tsc_genes_stay_with_carrier_family(gene: str) -> None:
    assert CLINICAL_GENE_CATEGORY[gene] is Category.CARRIER_FAMILY


def test_clinical_mapping_end_to_end() -> None:
    # Known cancer gene
    finding_brca = ClinicalFinding(
        chrom="17",
        pos=43044295,
        ref="G",
        alt="A",
        genotype="0/1",
        zygosity="heterozygous",
        gene="BRCA1",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["Hereditary breast and ovarian cancer syndrome"],
        origin=GenotypeOrigin.MEASURED,
    )
    assert category_for_clinical(finding_brca) is Category.CANCER

    # Unknown gene, no cancer conditions -> CARRIER_FAMILY default
    finding_unknown = ClinicalFinding(
        chrom="1",
        pos=12345,
        ref="C",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        gene="UNKNOWNGENE",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["Some non-specific syndrome"],
        origin=GenotypeOrigin.MEASURED,
    )
    assert category_for_clinical(finding_unknown) is Category.CARRIER_FAMILY

    # Unknown gene, cancer condition in blob -> Category.CANCER via _PRS_RULES
    finding_unknown_cancer = ClinicalFinding(
        chrom="1",
        pos=12345,
        ref="C",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        gene="UNKNOWNGENE",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["Hereditary breast and ovarian cancer syndrome"],
        origin=GenotypeOrigin.MEASURED,
    )
    assert category_for_clinical(finding_unknown_cancer) is Category.CANCER


def test_research_traits_raise_no_recommendation() -> None:
    settings = Settings()
    finding = PRSFinding(
        pgs_id="PGS000001",
        trait="Mean FA in the splenium of the corpus callosum",
        score=2.5,
        percentile=99.0,
        weight_mass_coverage=0.95,
        effective_coverage=0.95,
        variants_total=100,
        variants_matched=95,
        match_rate=0.95,
        variants_maf_filled=0,
        variants_assumed_hom_ref=0,
        coverage_tier="reliable",
        ancestry_used="EUR",
    )
    recs = recommend.from_prs([finding], settings)
    assert recs == []


def test_persisted_category_override_wins() -> None:
    finding = PRSFinding(
        pgs_id="PGS000001",
        trait="Breast cancer",
        score=1.0,
        category=Category.KIDNEY,
    )
    assert category_for_prs(finding) is Category.KIDNEY

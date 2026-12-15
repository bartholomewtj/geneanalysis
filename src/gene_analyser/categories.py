"""Map existing finding types onto the report's life-domain categories.

One module-level mapping, not scattered conditionals. Unknown clinical
genes default to carrier-and-family (Mendelian findings are usually
about relatives); unknown polygenic traits default to other/unsorted
so they cannot silently land in a medical section or fitness.
"""

from __future__ import annotations

import re

from .models import Category, ClinicalFinding, PanelFinding, PgxFinding, PRSFinding

# Gene symbol → category. Uppercased keys.
CLINICAL_GENE_CATEGORY: dict[str, Category] = {
    # Heart, blood, iron, clotting
    "HFE": Category.HEART_BLOOD,
    "F5": Category.HEART_BLOOD,
    "F2": Category.HEART_BLOOD,
    "PROC": Category.HEART_BLOOD,
    "PROS1": Category.HEART_BLOOD,
    "SERPINC1": Category.HEART_BLOOD,
    "VWF": Category.HEART_BLOOD,
    "LDLR": Category.HEART_BLOOD,
    "APOB": Category.HEART_BLOOD,
    "PCSK9": Category.HEART_BLOOD,
    "LDLRAP1": Category.HEART_BLOOD,
    "MYBPC3": Category.HEART_BLOOD,
    "MYH7": Category.HEART_BLOOD,
    "TNNT2": Category.HEART_BLOOD,
    "TNNI3": Category.HEART_BLOOD,
    "KCNQ1": Category.HEART_BLOOD,
    "KCNH2": Category.HEART_BLOOD,
    "SCN5A": Category.HEART_BLOOD,
    "LMNA": Category.HEART_BLOOD,
    "TTN": Category.HEART_BLOOD,
    "TPM1": Category.HEART_BLOOD,
    # Carrier / reproductive / Mendelian
    "CFTR": Category.CARRIER_FAMILY,
    "HBB": Category.CARRIER_FAMILY,
    "HBA1": Category.CARRIER_FAMILY,
    "HBA2": Category.CARRIER_FAMILY,
    "SERPINA1": Category.CARRIER_FAMILY,
    "LIPA": Category.CARRIER_FAMILY,
    "GJB2": Category.CARRIER_FAMILY,
    "GJB6": Category.CARRIER_FAMILY,
    "HEXA": Category.CARRIER_FAMILY,
    "PAH": Category.CARRIER_FAMILY,
    "BTD": Category.CARRIER_FAMILY,
    "SMN1": Category.CARRIER_FAMILY,
    "ASPA": Category.CARRIER_FAMILY,
    "FANCC": Category.CARRIER_FAMILY,
    "BLM": Category.CARRIER_FAMILY,
    "IKBKAP": Category.CARRIER_FAMILY,
    "ELP1": Category.CARRIER_FAMILY,
    "GBA": Category.CARRIER_FAMILY,
    "GBA1": Category.CARRIER_FAMILY,
    # Neurofibromatosis and tuberous sclerosis: multi-system syndromes a
    # reader already looks for under Carrier status and family.
    "NF1": Category.CARRIER_FAMILY,
    "NF2": Category.CARRIER_FAMILY,
    "TSC1": Category.CARRIER_FAMILY,
    "TSC2": Category.CARRIER_FAMILY,
    # Cancer predisposition
    "BRCA1": Category.CANCER,
    "BRCA2": Category.CANCER,
    "PALB2": Category.CANCER,
    "ATM": Category.CANCER,
    "CHEK2": Category.CANCER,
    "TP53": Category.CANCER,
    "MLH1": Category.CANCER,
    "MSH2": Category.CANCER,
    "MSH6": Category.CANCER,
    "PMS2": Category.CANCER,
    "EPCAM": Category.CANCER,
    "APC": Category.CANCER,
    "MUTYH": Category.CANCER,
    "CDH1": Category.CANCER,
    "PTEN": Category.CANCER,
    "STK11": Category.CANCER,
    "RB1": Category.CANCER,
    "VHL": Category.CANCER,
    "RET": Category.CANCER,
    "MEN1": Category.CANCER,
    "SDHB": Category.CANCER,
    "SDHC": Category.CANCER,
    "SDHD": Category.CANCER,
    "BAP1": Category.CANCER,
    "CDKN2A": Category.CANCER,
    "WT1": Category.CANCER,
    # Metabolism
    "GCK": Category.METABOLISM,
    "HNF1A": Category.METABOLISM,
    "HNF4A": Category.METABOLISM,
    "LPL": Category.METABOLISM,
    "APOA5": Category.METABOLISM,
    "APOC2": Category.METABOLISM,
    "PNPLA3": Category.METABOLISM,
    # Brain
    "APP": Category.BRAIN_NERVOUS,
    "PSEN1": Category.BRAIN_NERVOUS,
    "PSEN2": Category.BRAIN_NERVOUS,
    "MAPT": Category.BRAIN_NERVOUS,
    "GRN": Category.BRAIN_NERVOUS,
    "C9ORF72": Category.BRAIN_NERVOUS,
    "SNCA": Category.BRAIN_NERVOUS,
    "LRRK2": Category.BRAIN_NERVOUS,
    "PRNP": Category.BRAIN_NERVOUS,
    "HTT": Category.BRAIN_NERVOUS,
    "SOD1": Category.BRAIN_NERVOUS,
    "MECP2": Category.BRAIN_NERVOUS,
    "FMR1": Category.BRAIN_NERVOUS,
    "DMD": Category.BRAIN_NERVOUS,
    # Eyes / senses
    "ABCA4": Category.EYES_SENSES,
    "RHO": Category.EYES_SENSES,
    "MYO7A": Category.EYES_SENSES,
    "USH2A": Category.EYES_SENSES,
    # Immunity
    "MEFV": Category.IMMUNITY_INFECTION,
    "NLRP3": Category.IMMUNITY_INFECTION,
    "NOD2": Category.IMMUNITY_INFECTION,
    "SERPING1": Category.IMMUNITY_INFECTION,
    # Nutrition
    "LCT": Category.NUTRITION,
    "MCM6": Category.NUTRITION,
    "ALDH2": Category.NUTRITION,
    "ADH1B": Category.NUTRITION,
    "MTHFR": Category.NUTRITION,
    "BCO1": Category.NUTRITION,
    # Medications
    "CYP2C19": Category.MEDICATIONS,
    "CYP2C9": Category.MEDICATIONS,
    "CYP2D6": Category.MEDICATIONS,
    "CYP3A5": Category.MEDICATIONS,
    "CYP4F2": Category.MEDICATIONS,
    "VKORC1": Category.MEDICATIONS,
    "SLCO1B1": Category.MEDICATIONS,
    "DPYD": Category.MEDICATIONS,
    "TPMT": Category.MEDICATIONS,
    "NUDT15": Category.MEDICATIONS,
    "UGT1A1": Category.MEDICATIONS,
    "G6PD": Category.MEDICATIONS,
    "HLA-A": Category.MEDICATIONS,
    "HLA-B": Category.MEDICATIONS,
    "MT-RNR1": Category.MEDICATIONS,
    "CACNA1S": Category.MEDICATIONS,
    "RYR1": Category.MEDICATIONS,
    "IFNL3": Category.MEDICATIONS,
    "IFNL4": Category.MEDICATIONS,
}

# First matching keyword wins. Order is most-specific first.
_PRS_RULES: tuple[tuple[re.Pattern[str], Category], ...] = (
    # 1. Medications
    (
        re.compile(
            r"\bdrugs?\b|\bwarfarin\b|\bclopidogrel\b|\bstatins?\b|\bcyp\d|\bpharmaco",
            re.I,
        ),
        Category.MEDICATIONS,
    ),
    # 2. Carrier / reproductive / Mendelian
    (
        re.compile(
            r"\bcarriers?\b|\bcystic fibrosis\b|\bsickle\b|\bthalass|\balpha-1\b|\bhemochromatosis\b",
            re.I,
        ),
        Category.CARRIER_FAMILY,
    ),
    # 3. Cancer (was the CARRIER_FAMILY-pointing cancer rule)
    (
        re.compile(
            r"\bbreast\b|\bovarian\b|\bprostate\b|\bcolorectal\b|\bcancers?\b|\bmelanoma\b|\blynch\b"
            r"|\blymphoma\b|\bleukaemia\b|\bleukemia\b|\bglioma\b|\bcarcinoma\b|\bsarcoma\b"
            r"|\bmyeloma\b|\bneoplasm|\btumours?\b|\btumors?\b",
            re.I,
        ),
        Category.CANCER,
    ),
    # 4. Heart, blood, clotting
    (
        re.compile(
            r"\bcoronary\b|\bcad\b|\batrial\b|\bstrokes?\b|\bthromb|\blipids?\b|\bcholesterol\b"
            r"|\bldl\b|\bhdl\b|\btriglycerides?\b|\bblood pressure\b|\bhypertension\b|\bhearts?\b"
            r"|\bmyocardial|\baortas?\b|\bbrugada\b|\bqt\b|\barrhythm|\bfibrillation\b"
            r"|\bcoagulation\b|\bembolisms?\b|\bvenous\b",
            re.I,
        ),
        Category.HEART_BLOOD,
    ),
    # 5. Kidney and urinary (new)
    (
        re.compile(
            r"\bnephropathy\b|\bkidneys?\b|\brenal\b|\bglomerul|\begfr\b|\burates?\b|\buric\b",
            re.I,
        ),
        Category.KIDNEY,
    ),
    # 6. Metabolism (uric/urate removed; gout stays; liver family added)
    (
        re.compile(
            r"\bdiabetes\b|\bt2d\b|\bt1d\b|\bobesity\b|\bbmi\b|\bbody mass\b|\bgout\b|\bglucose\b"
            r"|\binsulin\b|\bfatty liver\b|\bnafld\b|\bhepatic\b|\blivers?\b|\bcirrhosis\b"
            r"|\bporphyrin|\bbilirubin\b",
            re.I,
        ),
        Category.METABOLISM,
    ),
    # 7. Brain and nervous (sleep family added)
    (
        re.compile(
            r"\balzheimer|\bparkinson|\bdementia\b|\bdepress|\bschizophren|\bbipolar\b|\bautism\b"
            r"|\bmigraine\b|\bepilepsy\b|\bms\b|\bmultiple sclerosis\b|\bals\b|\bcognitive\b"
            r"|\bnarcolepsy\b|\bsleep\b|\binsomnia\b",
            re.I,
        ),
        Category.BRAIN_NERVOUS,
    ),
    # 8. Eyes and senses
    (
        re.compile(
            r"\bmacular\b|\bglaucoma\b|\bmyopia\b|\bcataracts?\b|\bhearing\b|\btinnitus\b"
            r"|\beyes?\b|\bretina\b|\bretinal\b|\bretinopathy\b",
            re.I,
        ),
        Category.EYES_SENSES,
    ),
    # 9. Immunity and infection (IgE / eczema added)
    (
        re.compile(
            r"\bceliac\b|\bcrohn|\bcolitis\b|\bibd\b|\blupus\b|\brheumat|\bpsoria|\basthma\b"
            r"|\ballerg|\bhiv\b|\bhepatitis\b|\binfection|\bautoimmun|\bige\b|\beczema\b",
            re.I,
        ),
        Category.IMMUNITY_INFECTION,
    ),
    # 10. Nutrition
    (
        re.compile(
            r"\bvitamins?\b|\bcaffeine\b|\balcohols?\b|\blactose\b|\biron\b|\bfolate\b|\bb12\b|\bcalcium\b|\bcoffee\b",
            re.I,
        ),
        Category.NUTRITION,
    ),
    # 11. Fitness and appearance (fallback no longer lands here)
    (
        re.compile(
            r"\bheight\b|\bgrip\b|\bathletic|\bbald|\bhairs?\b|\bskin\b|\bpigment|\bfreckles?\b|\bearwax\b|\bsneeze\b",
            re.I,
        ),
        Category.FITNESS_TRAITS,
    ),
)

_RESEARCH_RULES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwhite matter\b", re.I),
    re.compile(r"\bod in\b", re.I),
    re.compile(r"\bfa in\b", re.I),
    re.compile(r"\btract\b", re.I),
    re.compile(r"\bdifficulty not smoking\b", re.I),
)


def category_for_clinical(finding: ClinicalFinding) -> Category:
    if finding.category is not None:
        return finding.category
    if finding.artifact_reason:
        return Category.DATA_QUALITY
    symbol = (finding.gene or "").split(":")[0].strip().upper()
    if symbol in CLINICAL_GENE_CATEGORY:
        return CLINICAL_GENE_CATEGORY[symbol]
    blob = " ".join(
        [finding.gene or "", finding.clinical_significance or "", *finding.conditions]
    )
    for pattern, category in _PRS_RULES:
        if pattern.search(blob):
            return category
    return Category.CARRIER_FAMILY


def category_for_prs(finding: PRSFinding) -> Category:
    if finding.category is not None:
        return finding.category
    blob = f"{finding.trait or ''} {finding.pgs_id}"
    for pattern, category in _PRS_RULES:
        if pattern.search(blob):
            return category
    for pattern in _RESEARCH_RULES:
        if pattern.search(blob):
            return Category.RESEARCH_ONLY
    return Category.OTHER_UNSORTED


def category_for_pgx(finding: PgxFinding) -> Category:
    if finding.category is not None:
        return finding.category
    return Category.MEDICATIONS


def category_for_panel(finding: PanelFinding) -> Category:
    if finding.status is finding.status.ARTIFACT:
        return Category.DATA_QUALITY
    return finding.category


__all__ = [
    "CLINICAL_GENE_CATEGORY",
    "category_for_clinical",
    "category_for_panel",
    "category_for_pgx",
    "category_for_prs",
]

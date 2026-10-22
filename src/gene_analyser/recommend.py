"""Stage 7 — turn findings into recommendations, each tied to its evidence.

This is the stage where a genomics tool most easily starts lying, so the rules
are narrow and enforced by construction:

  - **Every recommendation names its source.** A recommendation with no
    `source` cannot be built; the field is required. If nothing citable
    supports an action, the action is not emitted.

  - **The grade describes the evidence, not the finding.** A CPIC guideline and
    a polygenic association are not the same kind of claim, and `EvidenceGrade`
    keeps them visibly apart. Nothing derived from a polygenic score can be
    graded ESTABLISHED, and that ceiling is applied in code rather than left to
    whoever writes the text.

  - **Actions are conversations and confirmatory tests, never treatment.** The
    input is read outside an accredited laboratory. The
    honest action for a pathogenic call is "confirm it", and for a drug-gene
    result "your prescriber should see this" — not a dose. A single
    heterozygous call in an autosomal recessive gene is "mention if
    planning a family", not a genetics appointment (#36, #243). No recommendation
    here tells anyone to start, stop or change anything.

  - **Absent evidence is reported, not skipped.** A gene that could not be
    called still produces a recommendation, because "we could not see this"
    is information a reader needs in order to not assume the opposite.

Four recommendation sources are combined: CPIC pharmacogenomics, ClinVar
pathogenic variants, PGS Catalog polygenic scores, and curated Australian
population screening guidelines keyed to profile age and sex (issue #47).
Guideline items carry `provenance = DEMOGRAPHIC` to keep them visibly apart
from genomic findings.

What deliberately does not appear: diet, exercise, supplement and "optimisation"
advice keyed to individual variants. That is the staple output of consumer
genomics and it is not supported by the evidence these inputs provide.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field

from . import guidelines, medications
from .actionability import Actionability, classify
from .catalogue import validate
from .categories import category_for_prs
from .config import DEFAULT_RARE_HET_AF, Settings
from .models import (
    AnalysisResult,
    Category as ReportCategory,
    ClinicalFinding,
    Confidence,
    FamilyCrossChecks,
    GenotypeOrigin,
    PgxFinding,
    PRSFinding,
    Profile,
    Provenance,
    SexAtBirth,
    SourceKind,
)
from .source_words import SourceWords, source_words

logger = logging.getLogger(__name__)


class EvidenceGrade(StrEnum):
    """How strong the evidence behind a recommendation is.

    Ordered worst to best by `RANK` below. The distinction that matters most is
    ESTABLISHED vs everything else: only a clinical practice guideline earns it.
    """

    ESTABLISHED = "established"
    """A clinical practice guideline covers this gene-drug or gene-condition
    pair — CPIC for pharmacogenomics. The evidence is graded by the guideline
    body, not here."""

    SUPPORTED = "supported"
    """Expert-curated database consensus, chiefly a multi-submitter ClinVar
    classification with no conflicts. Strong, but not a practice guideline."""

    PRELIMINARY = "preliminary"
    """A statistical association across a population — polygenic scores. Real,
    but explains a modest share of who develops a trait and rarely changes
    individual management."""

    CURIOSITY = "curiosity"
    """Real but individually meaningless, or purely fun. Catalogue only.
    Never a recommendation, and rendered "for interest only — not health
    information" so it cannot be mistaken for a medical result."""

    INSUFFICIENT = "insufficient"
    """Reported so a gap is visible: a gene that could not be called, or a
    result whose input quality undermines it. Never a basis for action, and
    that is the point."""


GRADE_RANK: dict[EvidenceGrade, int] = {
    EvidenceGrade.ESTABLISHED: 0,
    EvidenceGrade.SUPPORTED: 1,
    EvidenceGrade.PRELIMINARY: 2,
    EvidenceGrade.CURIOSITY: 3,
    EvidenceGrade.INSUFFICIENT: 4,
}


class Category(StrEnum):
    DATA_QUALITY = "data quality"
    CURRENT_MEDICATIONS = "current medications"
    PHARMACOGENOMIC = "pharmacogenomic"
    CONFIRMATORY = "confirmatory testing"
    FAMILY = "family and reproductive"
    SCREENING = "screening discussion"
    POLYGENIC = "polygenic risk"


# Ordered by how much the reader should act on them first. Data quality leads
# because a contamination signal invalidates everything below it, and a reader
# who acts on findings from a bad sample is worse off than one who acts on none.
# Current medications sits directly under data quality, above every other
# pharmacogenomic result: a drug-gene finding about a drug already being
# swallowed daily is the one thing in this report that could plausibly change
# a prescription this week.
CATEGORY_RANK: dict[Category, int] = {
    Category.DATA_QUALITY: 0,
    Category.CURRENT_MEDICATIONS: 1,
    Category.PHARMACOGENOMIC: 2,
    Category.CONFIRMATORY: 3,
    Category.FAMILY: 4,
    Category.SCREENING: 5,
    Category.POLYGENIC: 6,
}

def not_diagnostic(kind: SourceKind = SourceKind.ARRAY) -> str:
    return source_words(kind).not_diagnostic


# Kept: the array sentence, for callers that have no source kind and for
# the "strip any shared caveat" helpers.
NOT_DIAGNOSTIC = not_diagnostic(SourceKind.ARRAY)
NOT_DAILY_LIFE = (
    "Nothing about food, exercise, supplements, or how you feel today. "
    "You do not start, stop, or change a medicine on your own."
)
PENETRANCE_VARIES = (
    "Carrying a variant classified as pathogenic is not the same as "
    "having, or going on to develop, the condition. Penetrance varies "
    "widely and is often much lower than the classification suggests."
)

ALL_NOT_DIAGNOSTIC: tuple[str, ...] = tuple(
    not_diagnostic(k) for k in SourceKind
)


def shared_caveats(kind: SourceKind = SourceKind.ARRAY) -> tuple[str, ...]:
    return (not_diagnostic(kind), PENETRANCE_VARIES, NOT_DAILY_LIFE)


# Rendered once per section by report.py, not once per card. Order is the
# order they appear in a section note.
SHARED_CAVEATS: tuple[str, ...] = shared_caveats(SourceKind.ARRAY)


class RecommendationProvenance(StrEnum):
    """Where a recommendation came from — a third axis, beside grade and
    actionability.

    GENOMIC: this person's genotypes produced it. Every source that existed
    before issue #47 is genomic, including the profile-driven items, which are
    all statements *about* the genetic analysis (an unmatched medication, a
    recorded sex disagreeing with the genotype-inferred one).

    DEMOGRAPHIC: a population guideline applies because of age or sex, and the
    genome had no part in it. A bowel-screening reminder inside a genetic
    report reads as though the DNA prompted it unless something says otherwise
    — this field is that something, and `report.build_context` renders the two
    in separate sections because of it.

    Grade does not encode this. A national screening program is a clinical
    practice guideline and genuinely reaches ESTABLISHED; the grade describes
    evidence strength, not where the item came from.
    """

    GENOMIC = "genomic"
    DEMOGRAPHIC = "demographic"


class Recommendation(BaseModel):
    """One evidence-linked suggestion, and what it is not.

    `source` and `citation` are required rather than optional. An unsourced
    recommendation is the failure mode this whole module exists to prevent, so
    it is made unrepresentable instead of discouraged.
    """

    title: str
    action: str = Field(description="What to do. A conversation or a test, never a dose.")
    rationale: str = Field(description="Why the finding implies the action.")
    meaning: str = Field(
        default="",
        description="What this finding means in ordinary life: when it comes "
        "up, and what does not change day to day. Never a dose. Empty only on "
        "hand-built test fixtures; every builder fills it.",
    )
    headline: str = Field(
        default="",
        description="Surface name, drug or condition first. Gene and rsID "
        "stay in lab detail. Filled in build(); empty on hand-built fixtures.",
    )
    category: Category
    grade: EvidenceGrade
    source: str = Field(description="The specific record, e.g. 'ClinVar VCV000012345'.")
    citation: str = Field(description="Human-readable provenance for the source.")
    finding_ref: str = Field(default="", description="Which finding this came from.")
    gene: str | None = Field(
        default=None,
        description="Gene symbol this came from, when there is one. Polygenic "
        "and provenance recommendations have none.",
    )
    actionability: Actionability = Field(
        default=Actionability.NOT_ACTIONABLE,
        description="Whether an action exists at all — a second axis, "
        "independent of grade. Set once in build(); never guessed.",
    )
    actionability_source: str = Field(
        default="",
        description="The basis for the actionability label: either the name "
        "of the curated list that matched (e.g. 'ACMG SF (v3.2)') or a "
        "decisive categorical basis such as 'measured pathogenic call' "
        "(issue #228) or 'data quality'. Empty when nothing matched.",
    )
    negative_tag: bool = Field(
        default=False,
        description="Set by from_pgx for a negative tag proxy; forces NOT_ACTIONABLE.",
    )
    provenance: RecommendationProvenance = Field(
        default=RecommendationProvenance.GENOMIC,
        description="Whether the genome produced this or a population "
        "guideline did. Defaults to genomic because every source but "
        "from_guidelines is; from_guidelines sets it explicitly.",
    )
    caveats: list[str] = Field(default_factory=list)
    how_sure: str = Field(
        default="",
        description="Plain-language certainty for the card: what the grade "
        "means, then ClinVar stars or CPIC level, then a frequency when one "
        "was recorded. Filled in report.build_context; empty on hand-built fixtures.",
    )
    found_line: str = Field(
        default="",
        description="What was found, in ordinary words: copy count, gene, and "
        "ClinVar classification, or the medicine-gene call. Filled in "
        "report.build_context. Empty when this card is not a genotype.",
    )

    @property
    def sort_key(self) -> tuple[int, int, str]:
        return (CATEGORY_RANK[self.category], GRADE_RANK[self.grade], self.title)


CPIC_CITATION = (
    "CPIC (Clinical Pharmacogenetics Implementation Consortium) guideline, "
    "applied by PharmCAT. cpicpgx.org"
)
PHARMCAT_CITATION = (
    "PharmCAT reporter. This call does not have a CPIC Level A pair attached, "
    "so it is not graded as a practice guideline. pharmcat.org"
)
CLINVAR_CITATION = (
    "ClinVar, NCBI. Review status is ClinVar's own star rating for how well the "
    "classification is supported. ncbi.nlm.nih.gov/clinvar"
)
PGS_CITATION = (
    "PGS Catalog score, computed by just-prs. Percentiles are population "
    "statistics, not individual predictions. pgscatalog.org"
)


def _clinical_grade(finding: ClinicalFinding) -> EvidenceGrade:
    """Grade a ClinVar finding on review status, capped for imputed calls.

    Mirrors `ClinicalFinding.confidence` rather than reimplementing it: an
    imputed call is never better than PRELIMINARY here, because imputation is
    least accurate for exactly the rare variants clinical annotation concerns.
    """
    if finding.origin is GenotypeOrigin.IMPUTED:
        return EvidenceGrade.PRELIMINARY
    if finding.review_stars >= 2:
        return EvidenceGrade.SUPPORTED
    return EvidenceGrade.PRELIMINARY


def _describe(finding: ClinicalFinding) -> str:
    """Gene + zygosity + ClinVar ID. Not the raw CLNDN disease list (#29)."""
    gene = finding.gene or f"{finding.chrom}:{finding.pos}"
    clinvar_id = (
        finding.clinvar_variation_id
        or finding.rsid
        or f"{finding.chrom}:{finding.pos}"
    )
    return f"{gene} ({finding.zygosity}, ClinVar {clinvar_id})"


# Common recessive carrier genes. Heterozygous calls here get the quieter
# "mention if planning a family" action instead of confirmatory testing (#36).
# The list is curated; do not infer inheritance from ClinVar text. F2 is
# excluded because heterozygotes have personal thrombotic risk. F5 is
# excluded because ClinVar tags it drug-response.
QUIET_CARRIER_GENES = frozenset({"HFE", "CFTR", "HBB", "SERPINA1"})

# Surface names for the curated carrier list. Gene symbols stay in lab detail.
_CARRIER_PLAIN = {
    "HFE": "haemochromatosis (iron overload)",
    "CFTR": "cystic fibrosis",
    "HBB": "a haemoglobin disorder",
    "SERPINA1": "alpha-1 antitrypsin (lung and liver protein)",
}


def _gene_symbol(finding: ClinicalFinding) -> str | None:
    if not finding.gene:
        return None
    symbol = finding.gene.strip().upper()
    return symbol or None


def _measured_het_counts(findings: list[ClinicalFinding]) -> dict[str, int]:
    """Count measured, non-artifact heterozygous rows per gene.

    Two het rows in the same gene is a compound het — HFE C282Y/H63D is the
    disease genotype, not carrier status. Imputed and artifact rows do not
    count: they emit no recommendation and must not promote a single
    measured carrier to the loud path.
    """
    counts: dict[str, int] = {}
    for finding in findings:
        if finding.artifact_reason:
            continue
        if finding.origin is GenotypeOrigin.IMPUTED:
            continue
        if finding.zygosity != "heterozygous":
            continue
        symbol = _gene_symbol(finding)
        if symbol is None:
            continue
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def _inheritance_mode(finding: ClinicalFinding) -> str:
    """The recorded mode, or 'unknown'. Reads the field, never the table -
    annotate already resolved it, and a finding loaded from an older
    clinical.json must keep today's behaviour."""
    return getattr(finding, "inheritance", "unknown") or "unknown"


def _is_quiet_carrier(
    finding: ClinicalFinding, het_counts: dict[str, int]
) -> bool:
    """True for a single measured het that is carrier status.

    Two ways to qualify, and the second is issue #243: the gene is on the
    curated list (#36), or the recorded inheritance mode is autosomal
    recessive wherever that came from. A second measured het in the same
    gene is a compound het and stays loud either way.
    """
    if finding.artifact_reason or finding.origin is GenotypeOrigin.IMPUTED:
        return False
    if finding.zygosity != "heterozygous":
        return False
    symbol = _gene_symbol(finding)
    if symbol is None:
        return False
    if het_counts.get(symbol, 0) != 1:
        return False
    return symbol in QUIET_CARRIER_GENES or _inheritance_mode(finding) == "AR"


def _clinical_gene(finding: ClinicalFinding) -> str:
    """Gene symbol for copy. Falls back to 'this gene', never an rsID."""
    return finding.gene or "this gene"


def _clinical_title(kind: str, finding: ClinicalFinding, variant: str) -> str:
    """Everyday headline. The rsID stays in rationale and source, not here."""
    gene = finding.gene
    if kind == "carrier":
        return (
            f"Carrier: one copy of a variant in {gene}"
            if gene
            else f"Carrier: one copy of {variant}"
        )
    if kind == "confirm":
        return (
            f"Confirm a {gene} variant before acting on it"
            if gene
            else f"Confirm {variant} before acting on it"
        )
    if kind == "family":
        return (
            f"Discuss family implications of a {gene} variant"
            if gene
            else f"Discuss family implications of {variant}"
        )
    raise ValueError(kind)


_GENERIC_CONDITIONS = frozenset(
    {"inborn genetic diseases", "not specified", "not provided"}
)


def pick_headline_condition(
    conditions: Sequence[str] | None, gene: str | None = None
) -> str | None:
    """Shortest specific condition, else None (caller falls back to the gene)."""
    if not conditions:
        return None
    cleaned_list: list[str] = []
    for c in conditions:
        if not c:
            continue
        cleaned = " ".join(str(c).replace("_", " ").replace("|", " ").split()).strip()
        if cleaned:
            cleaned_list.append(cleaned)
    if not cleaned_list:
        return None

    gene_str = str(gene).strip() if gene else None
    gene_lower = gene_str.lower() if gene_str else None
    gene_disorder = f"{gene_lower}-related disorder" if gene_lower else None

    specifics: list[str] = []
    for c in cleaned_list:
        c_lower = c.lower()
        if c_lower in _GENERIC_CONDITIONS:
            continue
        if gene_disorder and c_lower == gene_disorder:
            continue
        specifics.append(c)

    if specifics:
        return min(specifics, key=len)
    return None


@functools.lru_cache(maxsize=1)
def _cached_catalogue_map() -> dict[str, tuple[str, str | None]]:
    """Map catalogue entry ID -> (entry name, gene symbol)."""
    from . import catalogue

    try:
        entries = catalogue.load()
        return {e.id: (e.name, e.gene) for e in entries}
    except Exception:
        return {}


def _plain_clinical_name(finding: ClinicalFinding | None, gene: str | None = None) -> str:
    """Catalogue name or condition first. Falls back to the gene, never an rsID."""
    symbol = ""
    if finding is not None:
        symbol = _gene_symbol(finding) or ""
        if symbol in _CARRIER_PLAIN:
            return _CARRIER_PLAIN[symbol]
        if finding.rsid:
            cat_map = _cached_catalogue_map()
            if finding.rsid in cat_map:
                cat_name, cat_gene = cat_map[finding.rsid]
                if not cat_gene or not symbol or cat_gene.upper() == symbol.upper():
                    return cat_name
        picked = pick_headline_condition(finding.conditions, symbol or gene)
        if picked:
            return picked
        if finding.gene:
            return finding.gene
    if gene and gene.upper() in _CARRIER_PLAIN:
        return _CARRIER_PLAIN[gene.upper()]
    return gene or "this variant"


def _surface_drugs(gene: PgxFinding) -> str:
    text = _named_drugs(gene.cpic_level_a_drugs, gene.drugs)
    return text[0].upper() + text[1:] if text else "Certain medicines"


def _pgx_headline(
    gene: PgxFinding,
    taken: Sequence[str] | None = None,
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> str:
    matched_names = (
        _matched_drug_names(medications.match(taken, gene.drugs))
        if taken
        else []
    )
    if matched_names:
        text = _named_drugs(matched_names)
        drugs = text[0].upper() + text[1:] if text else "Certain medicines"
    else:
        drugs = _surface_drugs(gene)
    words = source_words(source_kind)
    if gene.uncallable_reason:
        return f"{drugs} — {words.headline_not_tested}"
    if gene.tagged and gene.tag_negative:
        return f"{drugs} — {words.headline_not_proper}"
    from . import pgx

    phrase = pgx.genotype_keyed_phrase(gene)
    if phrase:
        return f"{drugs} — {phrase}"
    kind = _phenotype_kind(gene.phenotype or "")
    if kind == "slow":
        return f"{drugs} — processed more slowly than average"
    if kind == "somewhat-slow":
        return f"{drugs} — processed somewhat more slowly than average"
    if kind == "fast":
        return f"{drugs} — processed faster than average"
    if kind == "typical":
        return f"{drugs} — typical result"
    if kind == "risk":
        return f"{drugs} — a gene result a prescriber checks first"
    return f"{drugs} — {words.headline_no_call}"


def _clinical_headline(rec: Recommendation, finding: ClinicalFinding | None) -> str:
    name = _plain_clinical_name(finding, rec.gene)
    if rec.category is Category.FAMILY and rec.title.startswith("Carrier:"):
        return f"Carrier: {name}"
    if rec.category is Category.CONFIRMATORY:
        return f"{name} — confirm in a real lab first"
    if rec.category is Category.FAMILY:
        return f"If confirmed, relatives may carry this {name} finding"
    return rec.title


def _prs_headline(rec: Recommendation) -> str:
    trait = rec.title.split(":")[0].strip() if rec.title else "This score"
    return f"{trait} — a genetic rank, not a test"


def _fill_headlines(recommendations: list[Recommendation], result: AnalysisResult) -> None:
    """Drug or condition on the surface. Gene/rsID stay on title for lab detail."""
    pgx_by_gene = {g.gene: g for g in result.pgx}
    clin_by_ref: dict[str, ClinicalFinding] = {}
    for finding in result.clinical:
        variant = finding.rsid or (
            f"{finding.chrom}:{finding.pos}{finding.ref}>{finding.alt}"
        )
        clin_by_ref[variant] = finding

    taken = result.profile.medications if result.profile else None
    for rec in recommendations:
        if rec.provenance is RecommendationProvenance.DEMOGRAPHIC:
            rec.headline = rec.title
            continue
        if rec.category is Category.DATA_QUALITY:
            rec.headline = rec.title
            continue
        if rec.category is Category.POLYGENIC:
            rec.headline = _prs_headline(rec)
            continue
        if rec.category in (Category.PHARMACOGENOMIC, Category.CURRENT_MEDICATIONS):
            if rec.finding_ref == "profile":
                rec.headline = rec.title
                continue
            gene = pgx_by_gene.get(rec.gene or "") or pgx_by_gene.get(rec.finding_ref)
            rec.headline = (
                _pgx_headline(
                    gene, taken, source_kind=result.provenance.source_kind
                )
                if gene is not None
                else rec.title
            )
            continue
        if rec.category in (Category.FAMILY, Category.CONFIRMATORY):
            rec.headline = _clinical_headline(rec, clin_by_ref.get(rec.finding_ref))
            continue
        rec.headline = rec.title or rec.headline


@functools.lru_cache(maxsize=1)
def _catalogue_by_id():
    return {e.id: e for e in validate()}


def _genotype_key(genotype: str | None) -> str:
    key = (genotype or "").replace("|", "/").strip()
    return "0/1" if key == "1/0" else key


def _quiet_carrier_catalogue_sentence(finding: ClinicalFinding) -> str | None:
    rsid = (finding.rsid or "").strip()
    if not rsid:
        return None
    entry = _catalogue_by_id().get(rsid)
    if entry is None:
        return None
    symbol = _gene_symbol(finding)
    if symbol and entry.gene and entry.gene.strip().upper() != symbol:
        return None
    key = _genotype_key(finding.genotype)
    if not key:
        return None
    for_you = getattr(entry, "for_you", None) or {}
    if isinstance(for_you, dict):
        text = (for_you.get(key) or "").strip()
        if text:
            return text
    return (entry.genotypes.get(key) or "").strip() or None


def _carrier_meaning(finding: ClinicalFinding) -> str:
    catalogue = _quiet_carrier_catalogue_sentence(finding)
    if catalogue:
        return catalogue
    gene = _clinical_gene(finding)
    return (
        f"You carry one copy of a variant in {gene}. One copy almost never makes "
        f"you ill. This comes up if you and a partner are planning children — a "
        f"child could inherit two copies. It is not a reason to change what you "
        f"eat or book a test this week."
    )


def _confirm_meaning(finding: ClinicalFinding, words: SourceWords) -> str:
    gene = _clinical_gene(finding)
    return (
        f"{words.flagged_lead} a variant in {gene} that a clinician would follow up "
        f"if a real lab confirmed it. {words.not_a_lab}. Until it is "
        f"confirmed, this is a question to take to a GP or genetics service — "
        f"not a diagnosis. Do not book scans or change anything yourself."
    )


def _family_meaning(finding: ClinicalFinding, words: SourceWords) -> str:
    gene = _clinical_gene(finding)
    return (
        f"If a real lab confirms this variant in {gene}, blood relatives may "
        f"carry it too. That conversation waits on confirmation. Do not raise "
        f"an {words.unconfirmed_call} with relatives."
    )


def _plain_clnsig(value: str | None) -> str:
    """ClinVar CLNSIG in a sentence: drop secondary tags, humanise underscores.

    Same rule as `report.plain_significance`. Kept here so recommend does not
    import report (report already imports this module).
    """
    if not value or not str(value).strip():
        return "unclassified"
    primary = str(value).split("|", 1)[0].strip()
    text = " ".join(primary.replace("_", " ").split())
    return text or "unclassified"


def _carrier_denominator(af: float) -> str:
    """Approximate carrier prevalence as a whole-person denominator.

    A heterozygote carries one copy, so carrier prevalence is about 2*af, and
    '1 in N people' is its reciprocal. Rounded to a whole person with thousands
    separators, so 1e-5 reads as 50,000. Callers guard af == 0 — there is no
    finite denominator for an allele nobody was observed to carry.
    """
    return f"{round(1 / (2 * af)):,}"


def rare_het_caveat(
    finding: ClinicalFinding, rare_het_af: float = DEFAULT_RARE_HET_AF
) -> str | None:
    """One calibrated sentence for a rare measured heterozygous call, or None.

    The docstring of `from_clinical` has always made this argument: for a
    variant carried by 1 in 10,000, even a very accurate assay yields more
    false than true positives. Until now that arithmetic reached the reader
    only as the plausibility check on homozygotes. This surfaces it for the
    calls it also applies to: a directly measured, non-artifact heterozygote
    with a recorded population frequency below `rare_het_af` (strict). It
    never suppresses or re-grades the finding — it only tells the reader why
    a confirmatory test is the whole of the right response.

    None is returned for anything else: an absent frequency (which keeps its
    own `frequency_caveat` — silence is not rarity), a homozygous call (which
    the Hardy-Weinberg check already judges), an artifact, or an imputed one.
    """
    if finding.population_af is None:
        return None
    if finding.artifact_reason:
        return None
    if finding.origin is GenotypeOrigin.IMPUTED:
        return None
    if finding.zygosity != "heterozygous":
        return None
    if not finding.population_af < rare_het_af:
        return None
    if finding.population_af == 0:
        prevalence = "no carriers were observed in the surveys consulted"
    else:
        prevalence = f"about 1 in {_carrier_denominator(finding.population_af)} people carry it"
    return (
        f"At this frequency ({prevalence}) a misread is more likely than a "
        "real carrier call; a confirmatory test settles it either way."
    )


def _zygosity_phrase(zygosity: str | None) -> str:
    """Copy count in ordinary words. Pipeline zygosity stays on the record."""
    if zygosity == "heterozygous":
        return "one copy"
    if zygosity in {"homozygous_alt", "homozygous"}:
        return "two copies"
    if zygosity in {"hemizygous", "homoplasmic"}:
        return "the only copy"
    return zygosity or "an unspecified call"


def from_clinical(
    findings: list[ClinicalFinding],
    *,
    rare_het_af: float = DEFAULT_RARE_HET_AF,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[Recommendation]:
    """Recommend confirmation for carried pathogenic variants, never action.

    An input genotype is a screening signal. Confirmation in an accredited lab
    is the recommendation regardless of ClinVar's confidence, because these
    calls carry a false-positive rate that matters enormously at population-rare
    allele frequencies: for a variant carried by 1 in 10,000, even a very
    accurate assay yields more false than true positives.

    Autosomal recessive genes (#36, #243) are the exception: a single
    heterozygous call is "mention if planning a family", not a genetics
    appointment. Compound hets stay loud.
    """
    words = source_words(source_kind)
    not_diag = words.not_diagnostic
    out: list[Recommendation] = []
    het_counts = _measured_het_counts(findings)
    for finding in findings:
        if finding.evidence_tier == "limited":
            continue
        grade = _clinical_grade(finding)
        label = _describe(finding)
        variant = finding.rsid or f"{finding.chrom}:{finding.pos}{finding.ref}>{finding.alt}"

        if finding.artifact_reason:
            # Deliberately not a confirmatory-testing item. Telling someone to
            # take a probable artifact to a genetics service converts a
            # measurement error into a frightening appointment, and the
            # arithmetic behind the call says it is an error. It is reported
            # rather than dropped so the reader can see what the input produced
            # and why it was set aside.
            out.append(
                Recommendation(
                    title=f"{variant} in {finding.gene or 'an unnamed gene'}: probable genotyping artifact",
                    action=(
                        "No action. This is reported for transparency, not as a "
                        "finding. It does not warrant testing, and it is not a "
                        "reason for concern."
                    ),
                    rationale=(
                        f"{words.platform_noun_cap} called {variant} as "
                        f"{_zygosity_phrase(finding.zygosity)} and "
                        f"ClinVar classifies it as "
                        f"{_plain_clnsig(finding.clinical_significance)} "
                        f"({label}). "
                        f"{finding.artifact_reason}"
                    ),
                    meaning=(
                        f"{words.produced_a_call} that looks like a platform "
                        "error, not a real variant. Day to day: ignore it. It is "
                        "listed so a missing row is not read as a clean result."
                    ),
                    category=Category.DATA_QUALITY,
                    grade=EvidenceGrade.INSUFFICIENT,
                    source=(
                        f"ClinVar {finding.clinvar_variation_id}"
                        if finding.clinvar_variation_id
                        else f"ClinVar {variant}"
                    ),
                    citation=CLINVAR_CITATION,
                    finding_ref=variant,
                    gene=_gene_symbol(finding),
                    caveats=[
                        "Several such calls in one report "
                        f"{words.points_at_platform} "
                        "at the person. Rare pathogenic sites are exactly where a "
                        "genotyping platform's error rate becomes visible.",
                        "If a specific condition here is a genuine concern for "
                        "family-history reasons, that is a conversation worth "
                        "having on its own merits — not because of this call.",
                    ],
                )
            )
            continue

        if finding.origin is GenotypeOrigin.IMPUTED:
            # #30 C: imputed P/LP stay on the clinical list. They do not
            # generate confirmatory-testing or family recommendations.
            # Beagle DR2 on a public panel is not enough to send someone
            # for a genetics appointment. Measured P/LP still do.
            continue

        if _is_quiet_carrier(finding, het_counts):
            # #36, #243: a single het in a recessive gene is carrier
            # status. The loud confirmatory + family pair is for
            # everything else, including a compound het in the same gene.
            caveats = [
                not_diag,
                PENETRANCE_VARIES,
            ]
            if finding.frequency_caveat:
                caveats.append(finding.frequency_caveat)
            rare_caveat = rare_het_caveat(finding, rare_het_af)
            if rare_caveat:
                caveats.append(rare_caveat)

            symbol = _gene_symbol(finding)
            if symbol in QUIET_CARRIER_GENES:
                carrier_sentence = (
                    f"One copy in {finding.gene} is carrier status, not "
                    "the disease genotype."
                )
            else:
                source = finding.inheritance_source or "The consulted source"
                carrier_sentence = (
                    f"{source} records {finding.gene} as autosomal recessive, "
                    "so one copy is carrier status rather than the disease genotype."
                )

            out.append(
                Recommendation(
                    title=_clinical_title("carrier", finding, variant),
                    action=(
                        "This is carrier status. Mention it if you are planning "
                        "a family. It does not, on its own, need confirmatory "
                        "testing or a genetics appointment."
                    ),
                    meaning=_carrier_meaning(finding),
                    rationale=(
                        f"{words.called_lead} {variant} as "
                        f"{_zygosity_phrase(finding.zygosity)}. "
                        f"ClinVar classifies it as "
                        f"{_plain_clnsig(finding.clinical_significance)} "
                        f"({label}), with {finding.review_stars} review star"
                        f"{'s' if finding.review_stars != 1 else ''}. "
                        f"{carrier_sentence}"
                    ),
                    category=Category.FAMILY,
                    grade=grade,
                    source=(
                        f"ClinVar {finding.clinvar_variation_id}"
                        if finding.clinvar_variation_id
                        else f"ClinVar {variant}"
                    ),
                    citation=CLINVAR_CITATION,
                    finding_ref=variant,
                    gene=_gene_symbol(finding),
                    caveats=caveats,
                )
            )
            continue

        caveats = [
            not_diag,
            PENETRANCE_VARIES,
        ]
        if finding.zygosity == "heterozygous":
            mode = _inheritance_mode(finding)
            if mode == "AR":
                caveats.append(
                    "Two variants in the same recessive gene were called, which is "
                    "the disease genotype rather than carrier status if both are real "
                    "and on different copies — confirmation settles that too."
                )
            elif mode == "AD":
                source = finding.inheritance_source or "The consulted source"
                gene_name = finding.gene or "this gene"
                caveats.append(
                    f"{source} records {gene_name} as autosomal dominant, so one copy is "
                    "the disease genotype rather than carrier status. That makes "
                    "confirming the call in an accredited laboratory the whole of the "
                    "right next step."
                )
            elif mode == "XL":
                caveats.append(
                    "This gene is X-linked. In a person with two X chromosomes one copy is "
                    "usually carrier status, but some carriers do have symptoms, so this is "
                    "not treated as carrier status alone."
                )
            elif mode == "mixed":
                caveats.append(
                    "More than one inheritance mode is recorded for this gene, so one copy may "
                    "or may not be enough to cause the condition. A clinician can establish "
                    "which applies here."
                )
            else:
                caveats.append(
                    "This is a heterozygous call. For a recessive condition that "
                    "means carrier status, which is usually relevant to relatives "
                    "and reproductive planning rather than to personal health. "
                    "Inheritance mode is not recorded here — a clinician can "
                    "establish it for this specific condition."
                )
        if finding.frequency_caveat:
            caveats.append(finding.frequency_caveat)
        rare_caveat = rare_het_caveat(finding, rare_het_af)
        if rare_caveat:
            caveats.append(rare_caveat)

        out.append(
            Recommendation(
                title=_clinical_title("confirm", finding, variant),
                action=(
                    "Take this to your GP or a clinical genetics service and ask "
                    "for confirmatory testing in an accredited diagnostic "
                    "laboratory. Do not change anything on the basis of this "
                    "result alone."
                ),
                meaning=_confirm_meaning(finding, words),
                rationale=(
                    f"{words.called_lead} {variant} as "
                    f"{_zygosity_phrase(finding.zygosity)}. "
                    f"ClinVar classifies it as "
                    f"{_plain_clnsig(finding.clinical_significance)} "
                    f"({label}), with {finding.review_stars} review star"
                    f"{'s' if finding.review_stars != 1 else ''}."
                ),
                category=Category.CONFIRMATORY,
                grade=grade,
                source=(
                    f"ClinVar {finding.clinvar_variation_id}"
                    if finding.clinvar_variation_id
                    else f"ClinVar {variant}"
                ),
                citation=CLINVAR_CITATION,
                finding_ref=variant,
                gene=_gene_symbol(finding),
                caveats=caveats,
            )
        )

        if finding.zygosity == "heterozygous" and finding.conditions:
            family_caveats = [
                not_diag,
                "Confirm the variant before raising it with relatives. An "
                f"{words.unconfirmed_call} can cause real distress for no reason.",
            ]
            if rare_caveat:
                family_caveats.append(rare_caveat)
            out.append(
                Recommendation(
                    title=_clinical_title("family", finding, variant),
                    action=(
                        "If confirmed, ask about implications for blood relatives "
                        "and, if relevant, reproductive carrier screening for a "
                        "partner."
                    ),
                    meaning=_family_meaning(finding, words),
                    rationale=(
                        f"One copy of a "
                        f"{_plain_clnsig(finding.clinical_significance)} variant "
                        f"in {label} may be shared by first-degree relatives, who "
                        "each have roughly a 50% chance of carrying it."
                    ),
                    category=Category.FAMILY,
                    grade=grade,
                    source=(
                        f"ClinVar {finding.clinvar_variation_id}"
                        if finding.clinvar_variation_id
                        else f"ClinVar {variant}"
                    ),
                    citation=CLINVAR_CITATION,
                    finding_ref=variant,
                    gene=_gene_symbol(finding),
                    caveats=family_caveats,
                )
            )
    return out


def _is_normal_pgx(gene: PgxFinding) -> bool:
    """True for a measured-looking normal / *1/*1 call.

    `established` is only for a non-normal phenotype with a CPIC Level A pair
    for this call. A *1/*1 must not lead the page (#29).
    """
    diplotype = (gene.diplotype or "").replace(" ", "")
    if diplotype == "*1/*1":
        return True
    phenotype = (gene.phenotype or "").strip().lower()
    if not phenotype:
        return False
    if "normal metabolizer" in phenotype or "normal function" in phenotype:
        return True
    return phenotype in {"normal", "extensive metabolizer"}


def _pgx_grade(gene: PgxFinding) -> EvidenceGrade:
    if gene.origin is GenotypeOrigin.IMPUTED:
        return EvidenceGrade.PRELIMINARY
    if not _is_normal_pgx(gene) and gene.cpic_level_a_drugs:
        return EvidenceGrade.ESTABLISHED
    return EvidenceGrade.SUPPORTED


TAKEN_DRUG_CAVEAT = (
    "This is a drug you are currently taking. It is still not a reason to "
    "change or stop anything on your own — take it to your prescriber or "
    "pharmacist."
)


def _matched_drug_names(matches: list[medications.DrugMatch]) -> list[str]:
    """Unique PharmCAT drug names from a match list, in the order first seen."""
    out: list[str] = []
    seen: set[str] = set()
    for m in matches:
        if m.drug not in seen:
            seen.add(m.drug)
            out.append(m.drug)
    return out


def _drug_list_clause(drug_names: list[str]) -> str:
    """Matched drug names, title-cased at the start only, capped at four.

    'title-cased at the start only' means the first character of the whole
    clause, not each word -- a drug name is not a proper noun.
    """
    if not drug_names:
        return ""
    shown = drug_names[:4]
    text = ", ".join(shown)
    if len(drug_names) > 4:
        text += f" and {len(drug_names) - 4} more"
    return text[0].upper() + text[1:]


def _medication_match_sentence(matches: list[medications.DrugMatch]) -> str:
    """Name which medication entries matched which PharmCAT drug names.

    Uses the medication exactly as the person wrote it, and the drug name
    PharmCAT printed only when they differ, so a synonym match is visible
    rather than magic.
    """
    phrases = []
    for medication, drug in matches:
        if medication.strip().casefold() == drug.strip().casefold():
            phrases.append(medication)
        else:
            phrases.append(f"{medication} (matched to {drug})")
    if not phrases:
        return ""
    if len(phrases) == 1:
        joined = phrases[0]
    else:
        joined = ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return f"Your medication list includes {joined}, which PharmCAT reports for this gene."


def _named_drugs(
    primary: Sequence[str] | None,
    fallback: Sequence[str] | None = None,
    *,
    limit: int = 4,
) -> str:
    """A short, readable drug list for ordinary-life copy. Never empty."""
    names = [n for n in (primary or []) if n]
    if not names:
        names = [n for n in (fallback or []) if n]
    if not names:
        return "certain medicines"
    extra = len(names) > limit
    shown = list(names[:limit])
    if extra:
        shown = shown[: max(limit - 1, 1)]
        if len(shown) == 1:
            return f"{shown[0]} and others"
        return ", ".join(shown) + ", and others"
    if len(shown) == 1:
        return shown[0]
    if len(shown) == 2:
        return f"{shown[0]} and {shown[1]}"
    return ", ".join(shown[:-1]) + f", and {shown[-1]}"


def _phenotype_kind(phenotype: str) -> str:
    """Map a PharmCAT phenotype to a small set of ordinary-language kinds."""
    p = phenotype.lower()
    if any(
        x in p
        for x in (
            "poor metabolizer",
            "poor metaboliser",
            "no function",
            "null function",
            "poor function",
            "deficient",
        )
    ):
        return "slow"
    if any(
        x in p
        for x in (
            "intermediate",
            "decreased function",
            "decreased activity",
            "likely poor",
        )
    ):
        return "somewhat-slow"
    if any(
        x in p
        for x in (
            "ultrarapid",
            "rapid metabolizer",
            "rapid metaboliser",
            "increased function",
            "increased activity",
        )
    ):
        return "fast"
    if any(
        x in p
        for x in (
            "normal metabolizer",
            "normal metaboliser",
            "normal function",
            "extensive metabolizer",
        )
    ):
        return "typical"
    if "positive" in p or p.strip() in {"present", "carrier"}:
        return "risk"
    return "other"


def _pgx_meaning(
    gene: PgxFinding,
    matches: Sequence[medications.DrugMatch] | None = None,
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> str:
    """When this gene-drug result shows up in ordinary life, and when it does not.

    Restates the phenotype and the drug list already on the finding. Does not
    add a dose, an alternative drug, or a supplement.
    """
    matched_names = _matched_drug_names(list(matches or []))
    drugs = _named_drugs(
        matched_names or gene.cpic_level_a_drugs,
        gene.drugs,
    )
    taking = bool(matched_names)
    lead = drugs[:1].upper() + drugs[1:] if drugs else drugs
    are = (
        "are"
        if ("," in drugs or " and " in drugs or drugs == "certain medicines")
        else "is"
    )
    words = source_words(source_kind)
    if gene.uncallable_reason:
        if taking:
            gap = (
                f"{lead} depend{'s' if are == 'is' else ''} on "
                f"{words.gene_could_not_read}, so there is no personal result — treat it as "
                f"untested. That gap matters because you take {drugs}."
            )
        else:
            gap = (
                f"{lead} depend{'s' if are == 'is' else ''} on "
                f"{words.gene_could_not_read}, so there is no personal result — treat it as "
                f"untested. It only comes up if {drugs} {are} being prescribed."
            )
        return f"{gap} {NOT_DAILY_LIFE}"
    if gene.tagged and gene.tag_negative:
        return (
            f"{words.tag_uses} for {drugs} was not seen. Other variants "
            f"in that gene were not tested, so this is not a clearance. "
            f"{NOT_DAILY_LIFE}"
        )
    from . import pgx

    phrase = pgx.genotype_keyed_phrase(gene)
    if phrase:
        when = (
            f"The {gene.gene} result is a genotype call ({phrase}) — "
            f"a prescriber uses it when {drugs} come up."
        )
        if taking:
            when += f" You take {drugs}, so show this to the prescriber who wrote it."
        else:
            when += (
                " That only comes up when a doctor is choosing one of those medicines."
            )
        return f"{when} {NOT_DAILY_LIFE}"

    phenotype = gene.phenotype or "an unreported result"
    kind = _phenotype_kind(phenotype)
    if kind == "slow":
        when = (
            f"{lead} {are} processed more slowly than average "
            f"({phenotype.lower()})."
        )
    elif kind == "somewhat-slow":
        when = (
            f"{lead} {are} processed somewhat more slowly than average "
            f"({phenotype.lower()})."
        )
    elif kind == "fast":
        when = (
            f"{lead} {are} processed faster than average "
            f"({phenotype.lower()})."
        )
    elif kind == "typical":
        when = (
            f"{lead} {are} handled in the typical way "
            f"({phenotype.lower()})."
        )
    elif kind == "risk":
        when = (
            f"A gene result is checked before {drugs} are prescribed "
            f"({phenotype}). A prescriber uses that when choosing those medicines."
        )
    else:
        when = (
            f"{words.input_noun_cap} did not produce a usable result for {drugs} "
            f"(the call is {phenotype})."
        )
    if taking:
        when += f" You take {drugs}, so show this to the prescriber who wrote it."
    else:
        when += (
            " That only comes up when a doctor is choosing one of those medicines."
        )
    return f"{when} {NOT_DAILY_LIFE}"


def from_pgx(
    findings: list[PgxFinding],
    taken: Sequence[str] | None = None,
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[Recommendation]:
    """Surface CPIC drug-gene guidance, and the genes that could not be called.

    Pharmacogenomics is the only genomic category that reaches ESTABLISHED, and
    only for a non-normal phenotype with a CPIC Level A pair that applies to
    this call. Guideline-sourced screening items (issue #47) also reach
    ESTABLISHED, for national screening programs keyed to age and sex, but
    describe population guidelines rather than genomic findings. A normal /
    *1/*1 metabolizer is still reported, at a lower grade, so it cannot lead
    the list. The recommendation is still to inform a prescriber rather than
    to change a drug.

    `taken` is the person's medication list, matched by name against each
    gene's drug list (`medications.match`). A match re-categorises the
    recommendation into `CURRENT_MEDICATIONS`, ranked directly below data
    quality, and names the drug in the title. It never changes `grade` --
    a medication match is not evidence about the genotype -- and it never
    duplicates the recommendation: one gene still produces exactly one item.
    """
    out: list[Recommendation] = []
    for gene in findings:
        matches = medications.match(taken or [], gene.drugs)
        drug_names = _matched_drug_names(matches)
        drug_list = _drug_list_clause(drug_names)
        category = Category.CURRENT_MEDICATIONS if matches else Category.PHARMACOGENOMIC

        if gene.uncallable_reason:
            drugs = ", ".join(gene.drugs[:6])
            title = (
                f"{drug_list}: {gene.gene} could not be genotyped from this data"
                if matches
                else f"{gene.gene} could not be genotyped from this data"
            )
            rationale = gene.uncallable_reason
            caveats = [
                f"Drugs affected by {gene.gene}: {drugs}." if drugs else
                "The affected drug list was not available.",
                "An absent result is not a normal result. Reading it as "
                "one is the specific error this entry exists to prevent.",
            ]
            if matches:
                sentence = _medication_match_sentence(matches)
                if sentence:
                    rationale = f"{rationale} {sentence}"
                caveats.append(TAKEN_DRUG_CAVEAT)
            out.append(
                Recommendation(
                    title=title,
                    action=(
                        "If any of the affected drugs are being considered, ask "
                        "about dedicated pharmacogenomic testing. Treat this as "
                        "no result, not as a normal result."
                    ),
                    meaning=_pgx_meaning(gene, matches, source_kind=source_kind),
                    rationale=rationale,
                    category=category,
                    grade=EvidenceGrade.INSUFFICIENT,
                    source=f"{gene.gene} (no call)",
                    citation=CPIC_CITATION,
                    finding_ref=gene.gene,
                    gene=gene.gene,
                    caveats=caveats,
                )
            )
            continue

        if gene.tagged and gene.tag_negative:
            continue

        if not gene.diplotype and not gene.phenotype:
            continue

        from . import pgx

        phrase = pgx.genotype_keyed_phrase(gene)
        phenotype = phrase or gene.phenotype or "an unreported phenotype"
        grade = _pgx_grade(gene)
        pairs = gene.cpic_level_a_drugs
        if pairs:
            drug_clause = (
                f" CPIC Level A pair(s) for this call: {', '.join(pairs)}."
            )
            citation = CPIC_CITATION
        elif gene.drugs:
            drug_clause = (
                f" Drugs reported for this gene: {', '.join(gene.drugs[:6])}."
            )
            citation = PHARMCAT_CITATION
        else:
            drug_clause = ""
            citation = PHARMCAT_CITATION

        caveats = [
            not_diagnostic(source_kind),
            "CPIC guidance is written for a prescriber choosing a specific drug "
            "for a specific person. It is not a reason to change an existing "
            "medication on your own.",
        ]
        if phrase:
            caveats.append(pgx.GENOTYPE_KEYED_NOTE)
        if gene.tagged:
            caveats.append("This is a tagged proxy SNP, not a sequenced gene type.")
        if gene.origin is GenotypeOrigin.IMPUTED:
            caveats.append(
                "This diplotype came from imputed genotypes. Star alleles are "
                "defined by specific observed positions, so an imputed call is "
                "weaker than a measured one."
            )

        rationale = (
            f"{gene.gene} was called as {gene.diplotype or 'an unreported diplotype'}"
            f", corresponding to {phenotype}."
            + drug_clause
        )
        title = (
            f"{drug_list}: you take this — {gene.gene} is {phenotype}"
            if matches
            else f"{gene.gene}: {phenotype}"
        )
        if matches:
            sentence = _medication_match_sentence(matches)
            if sentence:
                rationale = f"{rationale} {sentence}"
            caveats.append(TAKEN_DRUG_CAVEAT)

        out.append(
            Recommendation(
                title=title,
                action=(
                    "Mention this to your prescriber or pharmacist if any of the "
                    "affected drugs come up, and ask whether confirmatory "
                    "pharmacogenomic testing is warranted first."
                ),
                meaning=_pgx_meaning(gene, matches, source_kind=source_kind),
                rationale=rationale,
                category=category,
                grade=grade,
                source=f"{gene.gene} {gene.diplotype or ''}".strip(),
                citation=citation,
                finding_ref=gene.gene,
                gene=gene.gene,
                caveats=caveats,
            )
        )
    return out


def from_profile(
    profile: Profile | None, pgx: list[PgxFinding]
) -> list[Recommendation]:
    """Items that exist so silence about a medication is never mistaken for
    "no pharmacogenomic issue".

    Returns `[]` when there is no profile or it lists no medications. At most
    two items otherwise, both `CURRENT_MEDICATIONS` and `INSUFFICIENT` so they
    sort below the real matched findings within the category, and neither ever
    recommends an action beyond "no action".
    """
    if profile is None or not profile.has_medications:
        return []

    source = "profile.json"
    citation = (
        "Medication list supplied in profile.json. Matched by name against "
        "the drug lists PharmCAT reports; not a drug interaction check."
    )

    if not pgx:
        return [
            Recommendation(
                title="Your medication list was not checked against any genotype",
                action=(
                    "No action. The pharmacogenomic stage did not run or "
                    "produced no results, so nothing here has been compared "
                    "against your medications. Treat this as no result, not "
                    "as a clear one."
                ),
                meaning=(
                    "A medication list was supplied, but this run produced no "
                    "drug-gene results to compare it with. Day to day: nothing "
                    "here about those medicines — that is a gap, not a clearance."
                ),
                rationale=(
                    "A profile listing "
                    f"{len(profile.medications)} medication"
                    f"{'s' if len(profile.medications) != 1 else ''} was "
                    "supplied, but no pharmacogenomic findings exist to match "
                    "it against."
                ),
                category=Category.CURRENT_MEDICATIONS,
                grade=EvidenceGrade.INSUFFICIENT,
                source=source,
                citation=citation,
                finding_ref="profile",
            )
        ]

    all_drugs: list[str] = []
    for gene in pgx:
        all_drugs.extend(gene.drugs)
    not_matched = medications.unmatched(profile.medications, all_drugs)
    if not not_matched:
        return []

    return [
        Recommendation(
            title="Some medications did not match a pharmacogenomic result",
            action=(
                "No action from this report. These names were not recognised "
                "against any drug the pharmacogenomic results cover, so this "
                "report says nothing about them — that is not a clearance. "
                "Brand names are not matched; list the generic name and "
                "re-run to have it checked."
            ),
            meaning=(
                "Some names on your medication list were not recognised against "
                "the drug-gene table. That is a naming gap, not a clearance. "
                "Day to day: nothing from this report about those medicines."
            ),
            rationale=(
                "Not matched to any drug PharmCAT reported: "
                + ", ".join(not_matched)
                + "."
            ),
            category=Category.CURRENT_MEDICATIONS,
            grade=EvidenceGrade.INSUFFICIENT,
            source=source,
            citation=citation,
            finding_ref="profile",
            caveats=[
                "Matching is by name only. It is not a check for interactions "
                "between your medicines."
            ],
        )
    ]


def from_guidelines(profile: Profile | None) -> list[Recommendation]:
    """Items derived from curated Australian preventive-health screening guidelines.

    Returns `[]` when `profile` is None. When a profile is present, matches
    curated national screening programs against `profile.age` and
    `profile.sex_at_birth`.

    Every recommendation built here has `provenance=DEMOGRAPHIC`, `gene=None`,
    and `category=Category.SCREENING`. Category.SCREENING is exclusively
    demographic (nothing else files under it). Program actions carry the uniform
    "Ask your GP whether this program applies to you." wording from the YAML.
    At most one `INSUFFICIENT` note item is appended when demographic data is missing,
    sex-specific programs could not be checked, or no guidelines cover the given age.
    """
    if profile is None:
        return []

    age = profile.age
    sex = profile.sex_at_birth.value if profile.sex_at_birth else None
    gl = guidelines._au_screening_cached()
    list_citation = f"{gl.name} ({gl.version})"

    if age is None:
        return [
            Recommendation(
                title="Age-based screening was not checked",
                action=(
                    "No action; add an age to profile.json if you want this checked."
                ),
                meaning=(
                    "National screening programs are keyed to age. Without an age "
                    "in the profile, this report cannot say which ones apply. "
                    "Day to day: nothing from this section until an age is added."
                ),
                rationale=(
                    "profile.json records no age, and every guideline in the "
                    "Australian preventive screening list is keyed to an age band."
                ),
                category=Category.SCREENING,
                grade=EvidenceGrade.INSUFFICIENT,
                source="profile.json",
                citation=list_citation,
                finding_ref="profile",
                gene=None,
                provenance=RecommendationProvenance.DEMOGRAPHIC,
                caveats=[
                    "This is a gap in the profile, not a statement that nothing applies."
                ],
            )
        ]

    out: list[Recommendation] = []
    entries = guidelines.matching(age, sex)
    for entry in entries:
        out.append(
            Recommendation(
                title=entry.title,
                action=entry.action,
                meaning=(
                    f"{entry.rationale} Day to day: this is a screening "
                    "appointment to discuss with your GP. It is not a result "
                    "about your genome."
                ),
                rationale=entry.rationale,
                category=Category.SCREENING,
                grade=EvidenceGrade(entry.grade),
                source=entry.program,
                citation=entry.citation,
                finding_ref="profile",
                gene=None,
                provenance=RecommendationProvenance.DEMOGRAPHIC,
                caveats=list(entry.caveats),
            )
        )

    if sex not in ("female", "male") and guidelines.sex_specific_programs():
        programs = ", ".join(guidelines.sex_specific_programs())
        out.append(
            Recommendation(
                title="Sex-specific screening was not checked",
                action="No action; discuss relevant screening with your GP.",
                meaning=(
                    "Some screening programs are keyed to sex recorded at birth. "
                    "That field is missing, so those programs were not checked. "
                    "Day to day: ask a GP which sex-specific screening applies; "
                    "this is not a genetic finding."
                ),
                rationale=(
                    f"Sex-specific screening programs ({programs}) were not "
                    "checked because profile.json records no sex at birth of "
                    "female or male."
                ),
                category=Category.SCREENING,
                grade=EvidenceGrade.INSUFFICIENT,
                source="profile.json",
                citation=list_citation,
                finding_ref="profile",
                gene=None,
                provenance=RecommendationProvenance.DEMOGRAPHIC,
                caveats=[
                    "The curated guideline list keys on sex recorded at birth, "
                    "which is a crude proxy for who a program is for."
                ],
            )
        )
    elif not entries:
        out.append(
            Recommendation(
                title="No guideline-based screening applies at your age",
                action=(
                    "No action; routine preventive health checks with your GP "
                    "are still recommended."
                ),
                meaning=(
                    "None of the national screening programs in this list cover "
                    "your age band. That is a statement about the list, not a "
                    "genetic all-clear. Day to day: ordinary GP checks still apply."
                ),
                rationale=(
                    f"The curated screening list holds {gl.entry_count} programs "
                    f"and none has an age band covering age {age}."
                ),
                category=Category.SCREENING,
                grade=EvidenceGrade.INSUFFICIENT,
                source="profile.json",
                citation=list_citation,
                finding_ref="profile",
                gene=None,
                provenance=RecommendationProvenance.DEMOGRAPHIC,
                caveats=[
                    "This is a statement about which guidelines are in this list, "
                    "not a statement that nothing is worth discussing."
                ],
            )
        )

    return out


# Only scores this far into a tail are worth raising at all. A 60th-percentile
# polygenic score is not a finding, and listing it as one manufactures concern
# from noise.
TAIL_PERCENTILE = 10.0


def _ordinal(value: float) -> str:
    """Format a percentile as 1st/2nd/3rd/4th, including the 11-13 exceptions."""
    n = int(round(value))
    suffix = "th" if 11 <= (n % 100) <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _prs_life(finding: PRSFinding) -> str:
    """Ordinary-life translation of a tail percentile. Rank, not a disease."""
    trait = finding.trait or finding.pgs_id
    n = int(round(finding.percentile or 0))
    if not finding.ancestry_used:
        return (
            f"This is a genetic rank for {trait}, not a test for the disease. "
            f"It was computed without a matched ancestry, so it does not say "
            f"where you sit in any real group. Day to day: ignore this number."
        )
    direction = "higher" if (finding.percentile or 0) >= 50 else "lower"
    return (
        f"This is a genetic rank for {trait}, not a test for the disease. "
        f"It sits {direction} than most people of similar ancestry "
        f"(about {n} in 100 scored lower). Day to day: nothing changes. "
        f"Australian screening still uses age, symptoms, and family history. "
        f"Mention it only if you already talk to a GP about {trait}."
    )


def from_prs(
    findings: list[PRSFinding],
    settings: Settings,
    *,
    source_kind: SourceKind = SourceKind.ARRAY,
) -> list[Recommendation]:
    """Raise only tail polygenic scores, and only under Category.POLYGENIC.

    Category.SCREENING is reserved exclusively for demographic guideline items;
    polygenic tail recommendations file under Category.POLYGENIC ("polygenic risk").
    Capped at PRELIMINARY by construction. Polygenic scores describe population
    tendencies and typically explain a modest share of who develops a trait;
    for most conditions no guideline yet uses them to set individual management.
    An unmatched percentile drops to INSUFFICIENT, because a percentile with no
    reference population behind it does not support even a conversation.
    """
    from .prs import group_prs_by_trait

    out: list[Recommendation] = []
    for group in group_prs_by_trait(findings):
        finding = group.primary
        if category_for_prs(finding) is ReportCategory.RESEARCH_ONLY:
            continue
        if finding.percentile is None:
            continue
        if TAIL_PERCENTILE < finding.percentile < (100 - TAIL_PERCENTILE):
            continue

        trait = group.trait or finding.trait or finding.pgs_id
        high = finding.percentile >= 50
        direction = "higher" if high else "lower"

        caveats = [
            not_diagnostic(source_kind),
            "A polygenic score describes a tendency across a population. It is "
            "not a diagnosis, and a percentile in a tail often corresponds to a "
            "small absolute difference in risk.",
            "Family history remains the stronger and better-validated signal for "
            "most of these traits.",
        ]
        grade = EvidenceGrade.PRELIMINARY

        if not finding.ancestry_used:
            grade = EvidenceGrade.INSUFFICIENT
            caveats.append(
                "This percentile was computed without an inferred ancestry, "
                "against a theoretical distribution rather than a matched "
                "reference population. The same score sits at a very different "
                "percentile in different populations, so the number above should "
                "not be read as this person's position in any real group."
            )
        if finding.variants_maf_filled:
            caveats.append(
                f"{finding.variants_maf_filled} of {finding.variants_total} "
                "variants were filled from population frequency rather than "
                "measured, so that share of the score carries no personal data."
            )

        pop = finding.ancestry_used or "an unmatched"
        if finding.ancestry_used:
            action = (
                f"Mention {trait} at a GP visit only if you already "
                "talk about this condition. Do not book extra tests, scans or "
                "specialist referrals from this number. No Australian screening "
                "program currently uses a polygenic score to decide who is tested."
            )
        else:
            action = (
                "Do not act on this rank. It was computed without a matched "
                "ancestry, so it does not say where you sit in any real "
                "population."
            )
        out.append(
            Recommendation(
                title=f"{trait}: {_ordinal(finding.percentile)} percentile",
                action=action,
                meaning=_prs_life(finding),
                rationale=(
                    f"A polygenic score is a rank, not a diagnosis. This one "
                    f"sits at the {_ordinal(finding.percentile)} percentile of "
                    f"the {pop} reference — {direction} than most people in "
                    f"that group. For most traits that still maps to a modest "
                    f"change in absolute chance. Computed from "
                    f"{finding.variants_matched} of {finding.variants_total} "
                    f"scoring variants."
                ),
                category=Category.POLYGENIC,
                grade=grade,
                source=finding.pgs_id,
                citation=PGS_CITATION,
                finding_ref=finding.pgs_id,
                caveats=caveats,
            )
        )
    return out


MIN_HET_MT_LEAD = 5


def from_provenance(provenance: Provenance) -> list[Recommendation]:
    """Flag input-quality problems that undermine everything else.

    Ranked above every genuine finding on purpose. Acting on results derived
    from a contaminated or mis-assembled sample is worse than acting on none,
    so the reader has to meet this before the findings.
    """
    words = source_words(provenance.source_kind)
    out: list[Recommendation] = []

    if provenance.heterozygous_mt_count > 0:
        if provenance.heterozygous_mt_count < MIN_HET_MT_LEAD:
            action = (
                "No action. A small number of heterozygous mitochondrial calls "
                f"can be {words.noise_phrase}. Treat findings as usable unless "
                "other quality indicators look off."
            )
        else:
            action = (
                "Treat every finding in this report as provisional. Consider "
                "re-running from a fresh export, or a fresh sample if the "
                "vendor offers one."
            )
        out.append(
            Recommendation(
                title="Sample quality: heterozygous mitochondrial calls",
                action=action,
                meaning=(
                    "The file looks messy at sites that should not vary. That "
                    "undermines every other result. Day to day: do not act on "
                    "this report until the file is checked."
                ),
                rationale=(
                    f"{provenance.heterozygous_mt_count} heterozygous calls were "
                    "made on the mitochondrial genome, which is haploid and "
                    "cannot be heterozygous. This indicates genotyping noise or "
                    "sample contamination."
                ),
                category=Category.DATA_QUALITY,
                grade=EvidenceGrade.INSUFFICIENT,
                source=f"{provenance.source} export QC",
                citation="snps library QC, computed at ingest.",
                finding_ref="provenance",
                caveats=[
                    f"A small count can be {words.noise_phrase}. A large one "
                    "suggests the sample itself is not clean."
                ],
            )
        )

    if provenance.build_detected:
        out.append(
            Recommendation(
                title="The file did not label its genome map",
                action=(
                    "No action needed unless results look implausible. If they "
                    "do, verify the assembly the vendor actually used."
                ),
                meaning=(
                    "The vendor did not label which genome map this file uses, "
                    "so the pipeline guessed. That is normal for mainstream "
                    "tests. Day to day: nothing, unless results look wildly off."
                ),
                rationale=(
                    f"The export did not say which genome map it used, so that "
                    f"was guessed from variant positions (build "
                    f"{provenance.build_original}). Everything after that "
                    "depends on the guess being right."
                ),
                category=Category.DATA_QUALITY,
                grade=EvidenceGrade.INSUFFICIENT,
                source=f"{provenance.source} export header",
                citation="snps assembly detection, computed at ingest.",
                finding_ref="provenance",
                caveats=[
                    "Detection is reliable for mainstream vendors. It is worth "
                    "checking for unusual or very old exports."
                ],
            )
        )

    return out


def _apply_actionability(
    recommendations: list[Recommendation],
    clinical: Sequence[ClinicalFinding] = (),
) -> None:
    """Label every recommendation with whether an action exists.

    One pass, in one place: a per-builder call would let one path forget and
    silently drop a row into the appendix. This never touches `action`,
    `rationale` or `grade` — it only sorts and labels (issue #46).

    Actionability is anchored to the three curated genetic lists (CPIC Level
    A, ACMG SF, the catalogue's carrier genes) plus two categorical rules that
    outrank them: data quality, and — since #228 — confirmatory-testing and
    family/reproductive recommendations from a measured, non-artefact P/LP
    call, which classify as actionable with source "measured pathogenic call"
    regardless of the gene. A demographic row is on none of the lists by
    construction. Classifying it would print `not_actionable` beside
    a bowel-screening reminder, which is false. Demographic rows keep the
    field's default, are never rendered against that axis, and are partitioned
    into their own section before `worth_acting_on` is computed. Negative tag
    findings pass `negative_tag=True` and are forced to NOT_ACTIONABLE.
    """
    clin_by_ref: dict[str, ClinicalFinding] = {}
    for finding in clinical:
        variant = finding.rsid or (
            f"{finding.chrom}:{finding.pos}{finding.ref}>{finding.alt}"
        )
        clin_by_ref[variant] = finding

    for rec in recommendations:
        if rec.provenance is RecommendationProvenance.DEMOGRAPHIC:
            continue
        that_finding = clin_by_ref.get(rec.finding_ref)
        zygosity = that_finding.zygosity if that_finding is not None else None
        rec.actionability, rec.actionability_source = classify(
            rec.category.value,
            rec.gene,
            negative_tag=rec.negative_tag,
            zygosity=zygosity,
        )


def _sex_mismatch_recommendation(
    profile: Profile | None, provenance: Provenance
) -> list[Recommendation]:
    """Flag recorded sex disagreeing with genotype-inferred sex.

    Fires only on an unambiguous disagreement between the two: the profile
    must say `female` or `male` (never `intersex` or `undisclosed`, and never
    absent), and `provenance.inferred_sex` must be set and unambiguously the
    other one. Sex inference from the input reads X/Y coverage and is
    not reliable for everyone -- differences of sex development and
    sex-chromosome variations both produce a legitimate mismatch, so this is
    reported as a data-quality check on the export, not an assertion of error.
    """
    if profile is None or profile.sex_at_birth not in (
        SexAtBirth.FEMALE,
        SexAtBirth.MALE,
    ):
        return []
    inferred = (provenance.inferred_sex or "").strip().casefold()
    if inferred not in ("female", "male"):
        return []
    recorded = profile.sex_at_birth.value
    if inferred == recorded:
        return []

    return [
        Recommendation(
            title="Recorded sex and genotype-inferred sex do not match",
            action=(
                "Check the export is the right person's file before relying "
                "on anything in this report."
            ),
            meaning=(
                "The sex recorded in the profile does not match what the file's "
                "X/Y probes look like. Most often this is the wrong person's "
                "export. Day to day: check the file before trusting anything else."
            ),
            rationale=(
                f"profile.json records sex at birth as {recorded}, but this "
                f"export's genotypes were inferred as {inferred} from X/Y "
                f"probe intensity. {source_words(provenance.source_kind).sex_inference} is not "
                "reliable for everyone -- differences of sex development and "
                "sex-chromosome variations can both produce a legitimate "
                "mismatch."
            ),
            category=Category.DATA_QUALITY,
            grade=EvidenceGrade.INSUFFICIENT,
            source="profile.json vs provenance.inferred_sex",
            citation="profile.json (user-supplied) and snps library sex inference at ingest.",
            finding_ref="profile",
            caveats=[
                "A mismatch is most often a mislabelled or swapped export. It "
                "is not, on its own, a finding about the person."
            ],
        )
    ]


_RELATIVE_EXPECTED_SEX = {"mother": "female", "father": "male"}


def _relative_sex_mismatch_recommendations(
    family: FamilyCrossChecks | None,
) -> list[Recommendation]:
    """Flag a claimed mother/father whose X/Y probes do not match the relation.

    Mirrors `_sex_mismatch_recommendation` so the item lands in
    `quality_actions` at the top of Look into this. Names the relation
    only — never the relative's sample id.
    """
    if family is None:
        return []
    out: list[Recommendation] = []
    for check in family.checks:
        if check.sex_status != "mismatch":
            continue
        expected = _RELATIVE_EXPECTED_SEX[check.relation]
        out.append(
            Recommendation(
                title=(
                    f"The sample given as the {check.relation} does not look "
                    f"{expected}"
                ),
                action=(
                    f"Check you supplied the right file for the {check.relation} "
                    "before reading the family cross-checks."
                ),
                meaning=check.sex_note,
                rationale=(
                    f"{check.sex_note} Sex inference from X/Y probes is not "
                    "reliable for everyone -- differences of sex development "
                    "and sex-chromosome variations can both produce a "
                    "legitimate mismatch."
                ),
                category=Category.DATA_QUALITY,
                grade=EvidenceGrade.INSUFFICIENT,
                source="relative provenance.inferred_sex",
                citation=(
                    "Relative sample's genotype-inferred sex at ingest, "
                    "compared with the stated relation."
                ),
                finding_ref="relative",
                caveats=[
                    "A mismatch is most often a mislabelled or swapped export. "
                    "It is not, on its own, a finding about either person."
                ],
            )
        )
    return out


def build(result: AnalysisResult, settings: Settings) -> list[Recommendation]:
    """Assemble every recommendation, most actionable first.

    Only reportable polygenic scores contribute: a score withheld from the
    report for low coverage must not reappear here as a recommendation, which
    would route around the gate that withheld it.
    """
    taken = result.profile.medications if result.profile else None
    kind = result.provenance.source_kind
    recommendations = (
        from_provenance(result.provenance)
        + _sex_mismatch_recommendation(result.profile, result.provenance)
        + _relative_sex_mismatch_recommendations(result.family)
        + from_profile(result.profile, result.pgx)
        + from_guidelines(result.profile)
        + from_pgx(result.pgx, taken, source_kind=kind)
        + from_clinical(
            result.clinical, rare_het_af=settings.rare_het_af, source_kind=kind
        )
        + from_prs(
            result.reportable_prs(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            ),
            settings,
            source_kind=kind,
        )
    )
    _apply_actionability(recommendations, result.clinical)
    _fill_headlines(recommendations, result)
    recommendations.sort(key=lambda r: r.sort_key)
    empty_meaning = [r.title for r in recommendations if not r.meaning.strip()]
    if empty_meaning:
        raise RuntimeError(
            "recommendation builder left meaning empty: " + ", ".join(empty_meaning)
        )

    actionable_count = sum(
        1 for r in recommendations if r.actionability is Actionability.ACTIONABLE
    )
    demographic_count = sum(
        1
        for r in recommendations
        if r.provenance is RecommendationProvenance.DEMOGRAPHIC
    )
    logger.info(
        "%d recommendations (%d actionable, %d demographic) (%s)",
        len(recommendations),
        actionable_count,
        demographic_count,
        ", ".join(
            f"{grade.value}: {sum(1 for r in recommendations if r.grade is grade)}"
            for grade in EvidenceGrade
        ),
    )
    return recommendations


def counts_by_grade(recommendations: list[Recommendation]) -> dict[str, int]:
    """Grade histogram for the report summary."""
    return {
        grade.value: sum(1 for r in recommendations if r.grade is grade)
        for grade in EvidenceGrade
        if any(r.grade is grade for r in recommendations)
    }


__all__ = [
    "Actionability",
    "Category",
    "EvidenceGrade",
    "MIN_HET_MT_LEAD",
    "NOT_DAILY_LIFE",
    "NOT_DIAGNOSTIC",
    "PENETRANCE_VARIES",
    "QUIET_CARRIER_GENES",
    "Recommendation",
    "RecommendationProvenance",
    "SHARED_CAVEATS",
    "ALL_NOT_DIAGNOSTIC",
    "build",
    "not_diagnostic",
    "shared_caveats",
    "counts_by_grade",
    "from_clinical",
    "from_guidelines",
    "from_pgx",
    "from_profile",
    "from_prs",
    "from_provenance",
    "Confidence",
    "rare_het_caveat",
]

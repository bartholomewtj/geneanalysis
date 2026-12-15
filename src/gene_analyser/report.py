"""Stage 6 — render the analysis as HTML and as Markdown.

Both formats come from one context, so they cannot drift into telling different
stories. HTML is a single self-contained file with inlined CSS and no external
requests, so it opens offline and can be archived; a report that phoned out to a
CDN would leak the fact and timing of the analysis. Markdown is for reading in a
terminal, diffing between runs, and pasting into anything else.

Presentation choices are substantive rather than cosmetic:

  - Findings are separated by evidence tier, never blended, so an imputed
    pathogenic call cannot be mistaken for a measured one.
  - Polygenic scores are ordered by distance from the median, so the few
    unusual results are not buried among hundreds of unremarkable ones.
  - Low-coverage scores are withheld and counted rather than shown, because a
    percentile computed from a fraction of a score's weight is not a percentile.
  - Recommendations lead, ordered by how much the reader should act on them,
    with data-quality problems above every genuine finding.
  - The pharmacogenomic card is a separate file because it is handed to someone
    else. A prescriber gets the drug-gene results and nothing else, on paper.
  - The GP card is a separate file handed to a GP for carrier and confirmatory
    findings, distinct from the pharmacogenomic card for medicines.
"""

from __future__ import annotations

import itertools
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from jinja2 import Environment, FileSystemLoader

from . import atomicio, carrier, medications, recommend
from .actionability import Actionability
from .categories import (
    category_for_clinical,
    category_for_panel,
    category_for_pgx,
    category_for_prs,
)
from .config import Settings
from .models import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    PGS_BROAD_ANCESTRY,
    TOPIC_LABELS,
    AnalysisResult,
    AncestryResult,
    Category,
    ClinicalFinding,
    GenotypeOrigin,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    PRSFinding,
    SourceKind,
)
from .recommend import RecommendationProvenance
from .results import MT_QC_UNAVAILABLE_TEXT, is_mt_chrom
from .source_words import SourceWords, source_words

if TYPE_CHECKING:
    from .prs import PrsTraitGroup
from .sex_applicability import applies_to_sample, sex_withhold_reason

logger = logging.getLogger(__name__)


class SectionItem(TypedDict):
    kind: str  # "card" | "clinical" | "artifact" | "prs" | "pgx" | ...
    ref: str | None  # rsID, PGS id, gene, chromosome, or None when the item
    # has no identifier (a sentence, a tile, a sub-block)
    label: str  # human-readable, for test failure messages only


class Section(TypedDict):
    key: str  # stable slug; also the HTML anchor
    label: str  # the H2 both formats print
    anchor: str  # == key today; keep the field, templates use it
    kind: str  # dispatch key for the templates (below)
    open_by_default: bool
    section: dict | None  # the underlying category dict for chapter kinds
    items: list[SectionItem]
    count: int  # == len(items)
    empty: bool  # count == 0
    always_show: bool  # rendered even when empty


def _chapter_items(section: dict) -> list[SectionItem]:
    items: list[SectionItem] = []
    for card in section.get("genotype_cards", []):
        f = card["finding"]
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(kind="card", ref=ref, label=getattr(f, "name", "") or str(ref))
        )
    for c in section.get("measured_clinical", []):
        ref = getattr(c, "rsid", None) or f"{c.chrom}:{c.pos}"
        items.append(
            SectionItem(
                kind="clinical", ref=ref, label=getattr(c, "gene", "") or str(ref)
            )
        )
    for c in section.get("artifact_clinical", []):
        ref = getattr(c, "rsid", None) or f"{c.chrom}:{c.pos}"
        items.append(
            SectionItem(
                kind="artifact", ref=ref, label=getattr(c, "gene", "") or str(ref)
            )
        )
    for c in section.get("imputed_clinical", []):
        ref = getattr(c, "rsid", None) or f"{c.chrom}:{c.pos}"
        items.append(
            SectionItem(
                kind="imputed_clinical",
                ref=ref,
                label=getattr(c, "gene", "") or str(ref),
            )
        )
    for row in section.get("prs_rows", []):
        primary = row["primary"]
        items.append(
            SectionItem(
                kind="prs", ref=primary.pgs_id, label=row.get("trait", primary.pgs_id)
            )
        )
    for g in section.get("callable_pgx", []):
        items.append(SectionItem(kind="pgx", ref=g.gene, label=g.gene))
    for g in section.get("tagged_pgx", []):
        items.append(SectionItem(kind="pgx", ref=g.gene, label=g.gene))
    for g in section.get("uncallable_pgx", []):
        items.append(SectionItem(kind="pgx", ref=g.gene, label=g.gene))
    for f in section.get("panel_exceptions", []):
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(
                kind="catalogue", ref=ref, label=getattr(f, "name", "") or str(ref)
            )
        )
    for f in section.get("panel_imputed", []):
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(
                kind="catalogue_imputed",
                ref=ref,
                label=getattr(f, "name", "") or str(ref),
            )
        )
    for f in section.get("also_checked", []):
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(
                kind="catalogue_also", ref=ref, label=getattr(f, "name", "") or str(ref)
            )
        )
    for f in section.get("could_not_check", []):
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(
                kind="catalogue_untested",
                ref=ref,
                label=getattr(f, "name", "") or str(ref),
            )
        )
    for f in section.get("curiosity", []):
        ref = getattr(f, "rsid", None) or getattr(f, "name", None)
        items.append(
            SectionItem(
                kind="curiosity", ref=ref, label=getattr(f, "name", "") or str(ref)
            )
        )
    return items


def _utc_now() -> datetime:
    """The render clock. A function so tests can monkeypatch a fixed time."""
    return datetime.now(UTC)


def _prs_notes(reportable, ancestry):
    from .prs import group_prs_by_trait

    notes = {p.pgs_id: {"tag": "", "caveat": "", "pair": ""} for p in reportable}
    labels = {
        "matched": "ancestry-matched model",
        "multi": "multi-ancestry model",
        "mismatched": "ancestry-mismatched model",
    }
    for p in reportable:
        notes[p.pgs_id]["tag"] = labels.get(p.ancestry_match, "")
        if (
            p.ancestry_match == "mismatched"
            and ancestry
            and ancestry.superpopulation in PGS_BROAD_ANCESTRY
        ):
            sample = PGS_BROAD_ANCESTRY[ancestry.superpopulation]
            notes[p.pgs_id]["caveat"] = (
                f"Trained in {p.dev_ancestry or 'other'} cohorts; your inferred ancestry is {sample} — the percentile may be miscalibrated."
            )
    for group in group_prs_by_trait(reportable):
        pcts = [f.percentile for f in group.findings if f.percentile is not None]
        if len(pcts) >= 2:
            spread = max(pcts) - min(pcts)
            notes[group.primary.pgs_id]["pair"] = (
                f"Models disagree by {spread:.0f} percentile points. "
                f"Model choice, not your DNA, accounts for the difference."
            )
    return notes


TEMPLATE_DIR = Path(__file__).parent / "templates"

_GP_HANDOFF_CATEGORIES = (
    recommend.Category.CONFIRMATORY,
    recommend.Category.FAMILY,
)
GP_HANDOFF_LIMIT = 3

# The sentence every template prints when `provenance.synthetic` is set. It is
# duplicated as a literal in each of the three templates rather than passed
# through the context, the same way the medical disclaimer is, and
# `tests/test_report_layout.py` asserts the copies agree.
#
# It is load-bearing beyond the page: `scripts/hooks/pre-commit` greps for this
# exact string when deciding whether an artifact staged under docs/demo/ may be
# committed. Reword it and the committed demo artifacts stop being
# committable -- which is the safe direction to fail, but change both.
SYNTHETIC_BANNER = "Synthetic demo data: not a real genome"

GP_TEST_NUCLEAR = (
    "Confirmatory test that settles this: targeted variant confirmation "
    "in an accredited laboratory"
)
GP_TEST_MT = "Confirmatory test that settles this: mitochondrial DNA sequencing"


def gp_confirmatory_test_line(finding) -> str:
    """Which test settles this finding: MT sequencing, else targeted confirmation.

    Without a finding there is no chromosome, so nuclear-vs-MT would be a guess.
    """
    from .results import is_mt_chrom

    return (
        GP_TEST_MT if is_mt_chrom(getattr(finding, "chrom", None)) else GP_TEST_NUCLEAR
    )


# Characters that let external text restructure a Markdown document, plus the
# angle brackets that would let it inject raw HTML into whatever renders the
# Markdown later. Trait names come from the PGS Catalog and condition names from
# ClinVar, so this is untrusted text either way; the HTML template gets Jinja
# autoescaping, and this is the Markdown equivalent.
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


def md_escape(value) -> str:
    """Neutralize Markdown and HTML metacharacters in externally-sourced text."""
    if value is None:
        return ""
    return _MD_SPECIAL.sub(r"\\\1", str(value)).replace("\n", " ")


def risk_text(pct) -> str:
    """Format an absolute-risk percentage without rounding a small one to zero.

    A rare-disease risk of 0.4% is the number that matters most and the one a
    whole-percent format destroys — the same failure #94 fixed on the way in.
    Below 10% keep a decimal; at or above it, whole percent is enough and
    reads better.

    None returns "" so a template can call this unconditionally, but no
    template should: the row prints nothing at all when there is no figure.
    """
    if pct is None:
        return ""
    return f"{pct:.1f}%" if pct < 10 else f"{pct:.0f}%"


# EUR -> nfe is an approximation: a Finnish or Ashkenazi person inferred as
# EUR gets the non-Finnish European figure. The wording names gnomAD's group
# out loud rather than calling it "your group", so a reader can see which
# population the number describes.
SUPERPOP_TO_GNOMAD_GROUP = {
    "AFR": "afr",
    "AMR": "amr",
    "EAS": "eas",
    "EUR": "nfe",
    "SAS": "sas",
}
GNOMAD_GROUP_LABEL = {
    "afr": "African/African American",
    "amr": "Admixed American",
    "eas": "East Asian",
    "nfe": "non-Finnish European",
    "sas": "South Asian",
}


def population_frequency_text(finding, group=None) -> str:
    """One line for a clinical row's population frequency, with provenance.

    Recorded: the compact value plus the survey that supplied it (or an
    explicit `source not recorded` when a legacy annotation carries a value
    but no named field). Absent: `not recorded`, followed by the surveys
    known to have been consulted. The consulted-survey wording follows the
    finding's own `frequency_caveat`, whose two texts (issue #4) are the only
    record of whether a gnomAD table was installed at annotate time; with no
    caveat — the normal case for a heterozygote, which is never caveated —
    only the always-consulted legacy fields are named, without claiming
    gnomAD was or was not among them. Silence is never read as rarity.

    `group` is optional. When it is given and the finding carries that
    continental frequency, the figure is appended inside the parentheses,
    naming gnomAD's group. It never replaces the global number, and a
    missing `population_af` never grows a group figure — those only exist
    on an exact gnomAD row, which always sets the global AF too. Existing
    single-argument callers (the GP card, `_evidence`, the existing tests)
    keep today's output byte for byte.
    """
    af = getattr(finding, "population_af", None)
    if af is not None:
        source = getattr(finding, "population_af_source", None) or "source not recorded"
        extra = ""
        if group:
            by_group = getattr(finding, "population_af_by_group", None) or {}
            group_af = by_group.get(group)
            if group_af is not None:
                label = GNOMAD_GROUP_LABEL.get(group, group)
                extra = f"; {group_af:.2g} in gnomAD's {label} group"
        return f"{af:.2g} ({source}{extra})"
    consulted = "ExAC, 1000 Genomes and ESP"
    caveat = getattr(finding, "frequency_caveat", None) or ""
    if "gnomAD" in caveat:
        consulted = "ExAC, 1000 Genomes, ESP and gnomAD"
    return f"not recorded ({consulted} consulted)"


def inheritance_text(finding: ClinicalFinding | None) -> str:
    """Plain-language mode of inheritance for a clinical finding."""
    if finding is None:
        return "not recorded"
    mode = getattr(finding, "inheritance", "unknown") or "unknown"
    from .inheritance import PLAIN

    return PLAIN.get(mode, "not recorded")


def plain_significance(clnsig: str | None) -> str:
    """Visible ClinVar significance: primary segment, underscores humanised."""
    if not clnsig:
        return "—"
    primary = clnsig.split("|", 1)[0].strip()
    text = primary.replace("_", " ")
    text = " ".join(text.split())
    return text or "—"


def short_gap_reason(rationale: str | None, words: SourceWords | None = None) -> str:
    """One-line why a gene could not be called. Full text stays on the record."""
    if words is None:
        words = source_words(SourceKind.ARRAY)
    text = (rationale or "").strip()
    if not text:
        return "—"
    lower = text.lower()
    if "copy number" in lower or "hybrid allele" in lower:
        return words.dedicated_test_reason
    if "hla typing" in lower:
        return "Needs specialised HLA typing"
    if (
        "pharmcat returned no call" in lower
        or "not all covered" in lower
        or "star alleles were not observed" in lower
        or "positions that define" in lower
        or "absence of evidence" in lower
        or "positions that define this gene are absent" in lower
        or "not all present" in lower
    ):
        return words.gene_gap_reason
    first = text.split(".", 1)[0].strip()
    return first or "—"


def positions_on_chip(gene: PgxFinding) -> str:
    total = gene.defining_positions_total
    if total is None:
        return "—"
    missing = gene.defining_positions_missing
    observed = total if missing is None else total - missing
    return f"{observed} of {total}"


def compact_drug_list(drugs: list[str], limit: int = 6) -> str:
    if not drugs:
        return "—"
    if len(drugs) <= limit:
        return ", ".join(drugs)
    extra = len(drugs) - limit
    return ", ".join(drugs[:limit]) + f" and {extra} more"


# The card's drug cells are truncated; the report's are not. The prescriber's
# question is "is this drug on the list", so the full list has to survive
# somewhere -- it survives in report.html, which the pointer names.
CARD_DRUG_LIMIT = 8


def card_drug_list(drugs, limit: int = CARD_DRUG_LIMIT) -> str:
    """Australian display names for a card cell, truncated with a pointer.

    Empty returns "" so the template keeps its own "None recorded" / "Not
    recorded" wording per table.
    """
    names = [medications.display_au(d) for d in (drugs or [])]
    if not names:
        return ""
    if len(names) <= limit:
        return "; ".join(names)
    extra = len(names) - limit
    return "; ".join(names[:limit]) + f" and {extra} more (full list in report.html)"


def strip_reference_allele_sentence(reason: str | None) -> str:
    """Strip REFERENCE_ALLELE_SENTENCE and surrounding whitespace for HTML details."""
    if not reason:
        return ""
    from .pgx import REFERENCE_ALLELE_SENTENCE

    cleaned = reason.replace(f"{REFERENCE_ALLELE_SENTENCE} ", "")
    cleaned = cleaned.replace(f" {REFERENCE_ALLELE_SENTENCE}", "")
    cleaned = cleaned.replace(REFERENCE_ALLELE_SENTENCE, "")
    return cleaned.strip()


def drug_index_summary_sentence(
    n_callable: int,
    n_tagged: int,
    n_uncallable: int,
    words: SourceWords | None = None,
) -> str:
    if words is None:
        words = source_words(SourceKind.ARRAY)
    gene_word = "gene" if n_callable == 1 else "genes"
    return (
        f"{words.input_noun_cap} called {n_callable} {gene_word}, "
        f"tagged {n_tagged}, and left {n_uncallable} untested."
    )


def pgx_card_summary_lines(callable_pgx, tagged_pgx, uncallable_pgx) -> list[str]:
    """The three lines a prescriber reads before the tables (issue #242).

    No dose text, no drug names, no advice: how many genes were read, which
    ones said anything, and how much of the panel this input cannot speak to.
    """
    lines: list[str] = []
    n = len(callable_pgx or [])
    if not callable_pgx:
        lines.append("No gene could be called from this data.")
    else:
        notable = [g for g in callable_pgx if _is_notable_pgx(g)]
        typical = n - len(notable)
        s = "" if n == 1 else "s"
        if not notable:
            lines.append(f"{n} gene{s} read: {typical} with the usual result.")
        else:
            named = [
                f"{g.gene} {pgx_phrase(g) or g.phenotype or 'no phenotype reported'}"
                for g in notable
            ]
            first_part = f"{n} gene{s} read: {'; '.join(named)}"
            if typical:
                lines.append(f"{first_part}, {typical} with the usual result.")
            else:
                lines.append(f"{first_part}.")

    k = sum(1 for g in (tagged_pgx or []) if getattr(g, "tag_negative", False))
    if k:
        lines.append(f"{k} tag SNP{'s' if k != 1 else ''} negative (not clearance).")

    u = len(uncallable_pgx or [])
    if u:
        lines.append(
            f"{u} gene{'s' if u != 1 else ''} untested; a dedicated pharmacogenomic panel is needed before any of their drugs."
        )

    return lines


def plain_condition(finding, names: dict | None = None) -> str:
    """Catalogue name for this rsID, else the shortest specific ClinVar condition."""
    names = names or {}
    key = getattr(finding, "rsid", None) or getattr(finding, "id", None)
    if key and names.get(key):
        return names[key]
    conditions = getattr(finding, "conditions", None) or []
    gene = getattr(finding, "gene", None)
    picked = recommend.pick_headline_condition(conditions, gene)
    return picked or "—"


def pgx_phrase(gene) -> str | None:
    """Plain phrase for genotype-keyed pharmacogenes, else None."""
    from . import pgx

    return pgx.genotype_keyed_phrase(gene)


def _catalogue_names(result: AnalysisResult) -> dict[str, str]:
    """Map variant identifier (rsID or ID) to catalogue name from result.panel."""
    names: dict[str, str] = {}
    for finding in result.panel:
        if not finding.name:
            continue
        for key in (finding.rsid, finding.id):
            if key and key not in names:
                names[key] = finding.name
    return names


def _environment(*, autoescape: bool) -> Environment:
    # For HTML, autoescaping is forced on rather than left to
    # `select_autoescape`, which decides by file extension and does not treat a
    # ".j2" suffix as HTML — so "report.html.j2" would render unescaped.
    #
    # For Markdown it must be off: HTML-escaping a Markdown document turns
    # apostrophes into &#39; throughout. The `md` filter does the equivalent job
    # for that format instead.
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=autoescape,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["md"] = md_escape
    env.filters["risk"] = risk_text
    env.filters["au_drug"] = medications.display_au
    env.filters["plain_significance"] = plain_significance
    env.filters["plain_condition"] = plain_condition
    env.filters["pgx_phrase"] = pgx_phrase
    env.filters["short_gap"] = short_gap_reason
    env.filters["positions_on_chip"] = positions_on_chip
    env.filters["compact_drug_list"] = compact_drug_list
    env.filters["card_drugs"] = card_drug_list
    env.filters["strip_ref_sentence"] = strip_reference_allele_sentence
    env.filters["population_frequency"] = population_frequency_text
    env.filters["inheritance"] = inheritance_text
    env.filters["catalogue_search"] = catalogue_search_text
    env.filters["no_shared"] = drop_shared_caveats
    return env


def template_environment() -> Environment:
    """The HTML environment (autoescape forced on, `risk` filter installed)."""
    return _environment(autoescape=True)


def _deduped_panel(result: AnalysisResult) -> tuple[list, dict[str, str]]:
    """Drop catalogue rows whose rsID already produced a ClinVar finding.

    ClinVar is the higher authority. The catalogue still supplies the
    genotype-specific sentence, attached by rsID for the template.
    """
    clinvar_rsids = {
        c.rsid for c in result.clinical if c.rsid and c.evidence_tier != "limited"
    }
    extra_text: dict[str, str] = {}
    kept = []
    for finding in result.panel:
        key = finding.rsid or finding.id
        if key in clinvar_rsids and finding.status is not PanelStatus.ARTIFACT:
            extra_text[key] = finding.interpretation
            continue
        kept.append(finding)
    return kept, extra_text


# Haplogroups are not a category finding: they are ancestry, and no category
# label fits them. They are attached to one section so the block renders once,
# beside the curiosity rows it belongs with.
HAPLOGROUP_SECTION = Category.FITNESS_TRAITS

# Kidney after Metabolism is deliberate (renal metabolic load follows general
# metabolic health); the Category enum order is not moved.
REPORT_BODY_ORDER: tuple[Category, ...] = (
    Category.CANCER,
    Category.HEART_BLOOD,
    Category.METABOLISM,
    Category.KIDNEY,
    Category.BRAIN_NERVOUS,
    Category.EYES_SENSES,
    Category.IMMUNITY_INFECTION,
    Category.NUTRITION,
    Category.FITNESS_TRAITS,
)

QUALITY_VERDICT_OK = "No sample-quality problems found"
CARRIER_REPORT_HEADING = "Carrier screening"
ANCESTRY_REPORT_HEADING = "Ancestry and haplogroups"

_CHAPTER_CONTENT_KEYS = (
    "measured_clinical",
    "imputed_clinical",
    "artifact_clinical",
    "prs",
    "callable_pgx",
    "uncallable_pgx",
    "tagged_pgx",
    "panel_typical",
    "panel_exceptions",
    "panel_imputed",
)


def _chapter_has_content(section: dict) -> bool:
    """True when the static report should open this body chapter.

    Ignores haplogroups (those render in Ancestry) and unmeasured
    curiosity / unnamed not-on-chip (same #207 rule as `empty`).
    Named `could_not_check` still counts — those one-liners need a home.
    """
    if any(section[k] for k in _CHAPTER_CONTENT_KEYS):
        return True
    if section["could_not_check"]:
        return True
    if section.get("genotype_cards"):
        return True
    measured_curiosity = [
        f for f in section["curiosity"] if f.status is not PanelStatus.NOT_ON_CHIP
    ]
    return bool(measured_curiosity)


def _prs_row(
    group: PrsTraitGroup,
    settings: Settings,
    ancestry: AncestryResult | None,
) -> dict:
    from .prs import _SUBSCORE_SUFFIX

    primary = group.primary
    pcts = [f.percentile for f in group.findings if f.percentile is not None]
    spread = (max(pcts) - min(pcts)) if len(pcts) >= 2 else 0.0

    if len(pcts) >= 2 and spread >= settings.prs_disagreement_percentiles:
        models_text = f"{len(group.findings)}, range {recommend._ordinal(min(pcts))} to {recommend._ordinal(max(pcts))}"
    else:
        models_text = str(len(group.findings))

    labels = {
        "matched": "ancestry-matched model",
        "multi": "multi-ancestry model",
        "mismatched": "ancestry-mismatched model",
    }
    tag = labels.get(primary.ancestry_match, "")

    caveat = ""
    if (
        primary.ancestry_match == "mismatched"
        and ancestry
        and ancestry.superpopulation in PGS_BROAD_ANCESTRY
    ):
        sample = PGS_BROAD_ANCESTRY[ancestry.superpopulation]
        caveat = f"Trained in {primary.dev_ancestry or 'other'} cohorts; your inferred ancestry is {sample} — the percentile may be miscalibrated."

    member_parts = []
    for m in group.members:
        sub_match = _SUBSCORE_SUFFIX.search(m.trait or "")
        if sub_match:
            sub_label = sub_match.group(0).strip(" ()")
            member_parts.append(f"{m.pgs_id} ({sub_label})")
        elif m.ancestry_match == "mismatched":
            if ancestry and ancestry.superpopulation in PGS_BROAD_ANCESTRY:
                sample = PGS_BROAD_ANCESTRY[ancestry.superpopulation]
                member_parts.append(
                    f"{m.pgs_id} (trained in {m.dev_ancestry or 'other'} cohorts; your inferred ancestry is {sample} — the percentile may be miscalibrated)"
                )
            else:
                member_parts.append(f"{m.pgs_id} (ancestry-mismatched)")
        elif m.ancestry_match == "multi":
            member_parts.append(f"{m.pgs_id} (multi-ancestry)")
        else:
            member_parts.append(f"{m.pgs_id}")

    note_bits = []
    if len(pcts) >= 2 and spread >= settings.prs_disagreement_percentiles:
        note_bits.append(
            f"Models disagree by {spread:.0f} percentile points. "
            f"Model choice, not your DNA, accounts for the difference."
        )
    if member_parts:
        note_bits.append(f"Other models evaluated: {', '.join(member_parts)}.")

    note = " ".join(note_bits)

    cat = category_for_prs(primary)
    return {
        "trait": group.trait,
        "primary": primary,
        "members": group.members,
        "findings": group.findings,
        "model_count": len(group.findings),
        "models_text": models_text,
        "note": note,
        "tag": tag,
        "caveat": caveat,
        "meaning": prs_row_meaning(primary),
        "chapter": CATEGORY_LABELS[cat],
        "chapter_key": cat.value,
    }


def _group_categories(
    result: AnalysisResult,
    reportable,
    measured_clinical,
    imputed_clinical,
    artifact_clinical,
    callable_pgx,
    uncallable_pgx,
    tagged_pgx,
    panel_findings,
    settings: Settings,
) -> list[dict]:
    """One bucket per Category. `empty` is True when there is nothing
    measured, imputed, callable, tagged, typical, exception, or
    imputed-catalogue (and no measured curiosity or haplogroups).
    `panel_not_on_chip` and unmeasured curiosity do not count toward
    keeping the section open. Data quality is never empty.
    """
    buckets: dict[Category, dict] = {
        cat: {
            "category": cat,
            "key": cat.value,
            "label": CATEGORY_LABELS[cat],
            "measured_clinical": [],
            "imputed_clinical": [],
            "artifact_clinical": [],
            "prs": [],
            "prs_rows": [],
            "callable_pgx": [],
            "uncallable_pgx": [],
            "tagged_pgx": [],
            "fda_label_flags": [],
            "panel": [],
            "panel_imputed": [],
            "panel_not_on_chip": [],
            "panel_exceptions": [],
            "panel_typical": [],
            "panel_unresolved": [],
            "also_checked": [],
            "panel_typical_rest": [],
            "could_not_check": [],
            "curiosity": [],
            "curiosity_exceptions": [],
            "curiosity_typical": [],
            "haplogroups": None,
        }
        for cat in CATEGORY_ORDER
    }

    from .prs import group_prs_by_trait

    for finding in measured_clinical:
        buckets[category_for_clinical(finding)]["measured_clinical"].append(finding)
    for finding in imputed_clinical:
        buckets[category_for_clinical(finding)]["imputed_clinical"].append(finding)
    for finding in artifact_clinical:
        buckets[Category.DATA_QUALITY]["artifact_clinical"].append(finding)
    prs_groups = group_prs_by_trait(reportable)
    for group in prs_groups:
        row_dict = _prs_row(group, settings, result.ancestry)
        cat = category_for_prs(group.primary)
        buckets[cat]["prs_rows"].append(row_dict)
        for finding in group.findings:
            buckets[cat]["prs"].append(finding)
    for finding in callable_pgx:
        buckets[category_for_pgx(finding)]["callable_pgx"].append(finding)
    for finding in uncallable_pgx:
        buckets[category_for_pgx(finding)]["uncallable_pgx"].append(finding)
    for finding in tagged_pgx:
        buckets[category_for_pgx(finding)]["tagged_pgx"].append(finding)
    from . import pgx as pgx_mod

    for bucket in buckets.values():
        bucket["fda_label_flags"] = pgx_mod.fda_label_flags(
            [*bucket["callable_pgx"], *bucket["tagged_pgx"]]
        )
    for finding in panel_findings:
        dest = category_for_panel(finding)
        if finding.status is PanelStatus.ARTIFACT:
            buckets[Category.DATA_QUALITY]["panel"].append(finding)
        elif finding.status is PanelStatus.IMPUTED:
            buckets[dest]["panel_imputed"].append(finding)
        elif finding.tier == "curiosity":
            buckets[dest]["curiosity"].append(finding)
        else:
            buckets[dest]["panel"].append(finding)

    sections = []
    for cat in CATEGORY_ORDER:
        bucket = buckets[cat]
        bucket["haplogroups"] = (
            result.haplogroups if cat is HAPLOGROUP_SECTION else None
        )
        scored_panel = [f for f in bucket["panel"] if f.status is PanelStatus.MEASURED]
        bucket["panel_typical"] = [f for f in scored_panel if _is_typical_catalogue(f)]
        bucket["panel_exceptions"] = [
            f for f in scored_panel if not _is_typical_catalogue(f)
        ]
        bucket["panel_not_on_chip"] = [
            f for f in bucket["panel"] if f.status is PanelStatus.NOT_ON_CHIP
        ]
        bucket["panel_unresolved"] = [
            f for f in bucket["panel"] if f.status is PanelStatus.UNRESOLVED
        ]
        bucket["also_checked"] = [
            f for f in bucket["panel_typical"] if f.named or has_snp_story(f)
        ]
        bucket["also_checked"].sort(key=lambda f: f.name)
        also_checked_ids = {id(f) for f in bucket["also_checked"]}
        bucket["panel_typical_rest"] = [
            f for f in bucket["panel_typical"] if id(f) not in also_checked_ids
        ]
        unresolved_cards = {
            id(f) for f in bucket["panel_unresolved"] if has_snp_story(f)
        }
        bucket["could_not_check"] = [
            f
            for f in bucket["panel_not_on_chip"] + bucket["panel_unresolved"]
            if f.named and id(f) not in unresolved_cards
        ]
        bucket["could_not_check"].sort(key=lambda f: f.name)
        bucket["curiosity_typical"] = [
            f for f in bucket["curiosity"] if _is_typical_catalogue(f)
        ]
        bucket["curiosity_exceptions"] = [
            f for f in bucket["curiosity"] if not _is_typical_catalogue(f)
        ]
        measured_curiosity = [
            f for f in bucket["curiosity"] if f.status is not PanelStatus.NOT_ON_CHIP
        ]
        has_rows = (
            any(
                bucket[key]
                for key in (
                    "measured_clinical",
                    "imputed_clinical",
                    "artifact_clinical",
                    "prs",
                    "callable_pgx",
                    "uncallable_pgx",
                    "tagged_pgx",
                    "panel_typical",
                    "panel_exceptions",
                    "panel_imputed",
                )
            )
            or bool(measured_curiosity)
            or bool(bucket["haplogroups"])
            or bool(bucket["could_not_check"])
        )
        # Data quality always has the input-stats block, so it is never
        # the empty-category sentence — an empty QC section would hide
        # the assembly and contamination lines.
        bucket["empty"] = cat is not Category.DATA_QUALITY and not has_rows
        sections.append(bucket)
    return sections


def withheld_reason(
    finding: PRSFinding, settings: Settings, sample_sex: str | None = None
) -> str:
    """Why `AnalysisResult.reportable_prs` kept this score out of the report.

    Issue #70 item 4: a withheld score is a refusal, and refusals are shown
    like findings -- name and reason, not a count in a footnote. This mirrors
    the tests in `reportable_prs` in the same order, so the reason given is
    the first gate the score failed. It reports; it never re-decides --
    callers pass only scores `reportable_prs` already excluded.

    `sample_sex` is the resolved effective sex (`AnalysisResult.effective_prs_sex`);
    a known mismatch against an explicitly sex-restricted trait is checked
    first so every wrong-sex trait gets the applicability explanation, not a
    coverage one. When the sex is unknown (or the caller omits it) no sex
    reason can fire, which matches the gate: unknown sex withholds nothing.
    """
    if sample_sex is not None and not applies_to_sample(finding.trait, sample_sex):
        return sex_withhold_reason(finding.trait)
    if not finding.has_coverage_diagnostics or finding.weight_mass_coverage is None:
        return (
            "arrived without coverage figures, so it cannot be graded at all "
            "(no weight-mass coverage or fill counts)"
        )
    floor = settings.min_weight_mass_coverage
    if finding.weight_mass_coverage < floor:
        return (
            f"only {finding.weight_mass_coverage:.0%} of the score's effect-weight "
            f"was observed (floor {floor:.0%})"
        )
    floor = settings.min_measured_fraction
    if finding.measured_fraction < floor:
        if finding.variants_assumed_hom_ref > finding.variants_maf_filled:
            return (
                f"only {finding.measured_fraction:.0%} of its variants were read from "
                f"this sample; the rest were absent from the file and counted as "
                f"two reference copies, which this input cannot confirm "
                f"(floor {floor:.0%})"
            )
        return (
            f"only {finding.measured_fraction:.0%} of its variants were read from "
            f"this sample rather than filled from population averages "
            f"(floor {floor:.0%})"
        )
    if finding.percentile is None:
        # Both coverage floors cleared, but no reference distribution matched
        # the inferred ancestry, so `apply_ancestry_percentiles` left the
        # percentile unset (issue #231): the withheld table must say so rather
        # than the score vanishing between shown and withheld.
        return "no reference distribution for the inferred ancestry, so no percentile can be given"
    # Unreachable while `reportable_prs` and this function test the same
    # things; kept so a future fourth gate cannot render as blank.
    return "below a reporting floor"


# Phenotype strings that mean a called, non-typical metaboliser or function
# class. Tagged reference-SNP spellings and PharmCAT's "unreported phenotype"
# are not these — treating them as a finding manufactures concern from a
# chip reading the common allele.
_NOTABLE_PGX_MARKERS = (
    "poor metabolizer",
    "intermediate metabolizer",
    "rapid metabolizer",
    "ultrarapid",
    "ultra-rapid",
    "decreased function",
    "no function",
    "increased function",
    "poor function",
)


def _is_notable_pgx(gene: PgxFinding) -> bool:
    from . import pgx

    phrase = pgx.genotype_keyed_phrase(gene)
    if phrase is not None:
        return not pgx.is_genotype_keyed_typical(gene)
    if recommend._is_normal_pgx(gene):
        return False
    phenotype = (
        (gene.phenotype or "").strip().lower().replace("metaboliser", "metabolizer")
    )
    return any(marker in phenotype for marker in _NOTABLE_PGX_MARKERS)


def _action_says_none(rec) -> bool:
    """True when the recommendation's own action is 'no action'.

    Those rows are still worth showing — a QC note that is silent reads as
    all-clear — but they are not a next step, so they must not lead the page.
    """
    return rec.action.casefold().startswith("no action")


GRADE_LABELS = {
    "established": "guideline",
    "supported": "curated",
    "preliminary": "association",
    "curiosity": "interest only",
    "insufficient": "not a finding",
}

GRADE_MEANS = {
    "established": "A practice guideline covers this.",
    "supported": "Expert database consensus, not a practice guideline.",
    "preliminary": "A population association. Real, but weak for one person.",
    "curiosity": "For interest only — not health information.",
    "insufficient": "A gap or a QC note. Not a result to act on.",
}


# Printed above the measured-clinical table in both file-report formats.
# The table stays; this sentence is so it is not the only way to read the row.
MEASURED_TABLE_LEAD = (
    "This table is the lab detail for the same variants: which gene, how many "
    "copies, and the ClinVar classification. Anything to act on is summarised "
    "under Look into this."
)


def how_sure_line(rec, clinical_by_ref: dict, pgx_by_gene: dict) -> str:
    """Certainty in a sentence. The star count, CPIC level, and frequency stay."""
    parts: list[str] = []
    grade_val = rec.grade.value if hasattr(rec.grade, "value") else str(rec.grade)
    means = GRADE_MEANS.get(grade_val, "")
    if means:
        parts.append(means)

    finding = clinical_by_ref.get(rec.finding_ref)
    if finding is not None:
        stars = finding.review_stars
        word = "star" if stars == 1 else "stars"
        parts.append(f"ClinVar gives this {stars} {word}.")
        if finding.population_af is not None:
            parts.append(
                "The recorded population frequency is "
                f"{population_frequency_text(finding)}."
            )
    else:
        pgx = pgx_by_gene.get(rec.gene or rec.finding_ref)
        if pgx is not None and getattr(pgx, "cpic_level_a_drugs", None):
            parts.append("A CPIC Level A guideline covers drugs for this gene.")

    return " ".join(parts)


def found_line(rec, clinical_by_ref: dict, pgx_by_gene: dict) -> str:
    """What was found, without a new action. Empty when the card is not a call."""
    finding = clinical_by_ref.get(rec.finding_ref)
    if finding is not None:
        copies = recommend._zygosity_phrase(finding.zygosity)
        if copies:
            copies = copies[0].upper() + copies[1:]
        gene = finding.gene or "this gene"
        significance = plain_significance(finding.clinical_significance)
        return (
            f"{copies} of a variant in {gene}. ClinVar classifies it as {significance}."
        )
    pgx = pgx_by_gene.get(rec.gene or "") or pgx_by_gene.get(rec.finding_ref)
    if pgx is None or pgx.uncallable_reason or getattr(pgx, "tag_negative", None):
        return ""
    called = (pgx.phenotype or pgx.diplotype or "").strip()
    if not called:
        return ""
    return f"{pgx.gene} was read as {called}."


def drop_shared_caveats(text: str) -> str:
    """Remove any SHARED_CAVEATS sentence from a card's meaning line."""
    out = text or ""
    for shared in (
        *recommend.ALL_NOT_DIAGNOSTIC,
        recommend.PENETRANCE_VARIES,
        recommend.NOT_DAILY_LIFE,
    ):
        out = out.replace(shared, "")
    return " ".join(out.split())


def shared_caveat_note(recs, kind: SourceKind = SourceKind.ARRAY) -> list[str]:
    """The shared caveats at least one card in this lane carries, in
    SHARED_CAVEATS order. Rendered once at the top of the section."""
    return [
        text
        for text in recommend.shared_caveats(kind)
        if any(text in r.caveats or text in (r.meaning or "") for r in recs)
    ]


def _pgx_rec_is_typical(rec, by_gene: dict[str, PgxFinding]) -> bool:
    """True for a called-normal CPIC gene that should not lead the page (#147).

    Actionability is about whether a guideline list exists for the gene.
    Typical vs notable is about whether this call is anything other than
    the usual metaboliser / function class. A *1/*1 ABCG2 is ACTIONABLE
    and still not a next step.
    """
    if rec.category not in (
        recommend.Category.PHARMACOGENOMIC,
        recommend.Category.CURRENT_MEDICATIONS,
    ):
        return False
    if rec.finding_ref == "profile":
        return False
    gene = by_gene.get(rec.gene or "") or by_gene.get(rec.finding_ref)
    if gene is None:
        return False
    if gene.uncallable_reason or gene.tag_negative:
        return False
    from . import pgx

    phrase = pgx.genotype_keyed_phrase(gene)
    if phrase is not None and pgx.is_genotype_keyed_typical(gene):
        return True
    return recommend._is_normal_pgx(gene)


def _pgx_rec_is_unusable(rec, by_gene: dict[str, PgxFinding]) -> bool:
    """True when the gene was called but not as a real metaboliser/function class.

    PharmCAT's "unreported phenotype" is still ACTIONABLE because the gene is
    on a CPIC list. It is not a conversation this week — it is a missing class.
    """
    if rec.category not in (
        recommend.Category.PHARMACOGENOMIC,
        recommend.Category.CURRENT_MEDICATIONS,
    ):
        return False
    if rec.finding_ref == "profile":
        return False
    gene = by_gene.get(rec.gene or "") or by_gene.get(rec.finding_ref)
    if gene is None:
        return False
    if gene.uncallable_reason or gene.tag_negative:
        return False
    if recommend._is_normal_pgx(gene):
        return False
    from . import pgx

    if pgx.genotype_keyed_phrase(gene) is not None:
        return False
    return not _is_notable_pgx(gene)


# Exception reporting is "this genotype is uncommon", not "carries a
# risk allele" and not "anything other than 0/0". A GWAS tag at 30%
# frequency has 0/1 as its most common call; listing those as exceptions
# is what produced ~79 rows on a real GSA (#147).
#
# The catalogue already writes the distinction into the interpretation
# during curation ("usual genotype", "small effect", "uncommon genotype").
# A short gene list covers the hets that are notable even when the text
# does not use those phrases (HFE, F5, F2, ALDH2). Carrier-status
# category does the rest.
_TYPICAL_CATALOGUE_GENOTYPES = frozenset({"0/0", "0"})
_COMMON_CALLED_GENOTYPES = frozenset({"0/1", "1/1", "1"})
_TYPICAL_CATALOGUE_MARKERS = (
    "usual genotype",
    "not an unusual genotype",
    "small effect",
    "most common form",
)
_UNUSUAL_CATALOGUE_MARKERS = (
    "uncommon genotype",
    "two copies is unusual",
    "rare genotype",
    "this is the uncommon genotype",
)
_NOTABLE_HET_GENES = frozenset(
    {"HFE", "F5", "F2", "CFTR", "HBB", "SERPINA1", "GJB2", "ALDH2"}
)


def _is_typical_catalogue(finding: PanelFinding) -> bool:
    if finding.status is not PanelStatus.MEASURED:
        return False
    genotype = (finding.genotype or "").replace("|", "/").strip()
    text = (finding.interpretation or "").lower()
    if finding.noteworthy_genotypes:
        marked = {g.replace("|", "/").strip() for g in finding.noteworthy_genotypes}
        return genotype not in marked
    if any(marker in text for marker in _UNUSUAL_CATALOGUE_MARKERS):
        return False
    if any(marker in text for marker in _TYPICAL_CATALOGUE_MARKERS):
        return True
    if genotype in _TYPICAL_CATALOGUE_GENOTYPES:
        return True
    gene = (finding.gene or "").upper()
    if finding.category is Category.CARRIER_FAMILY or gene in _NOTABLE_HET_GENES:
        return False
    if "+" in genotype:
        return False
    return genotype in _COMMON_CALLED_GENOTYPES


def is_noteworthy_catalogue(finding: PanelFinding) -> bool:
    return finding.status is PanelStatus.MEASURED and not _is_typical_catalogue(finding)


def has_snp_story(finding: PanelFinding) -> bool:
    return bool(finding.story or finding.function or finding.headline)


def _is_genotype_card(finding: PanelFinding) -> bool:
    if not has_snp_story(finding):
        return False
    if finding.status is PanelStatus.UNRESOLVED:
        return True
    return is_noteworthy_catalogue(finding)


def catalogue_search_text(finding: PanelFinding) -> str:
    parts = [
        finding.gene,
        finding.rsid,
        finding.id,
        finding.name,
        finding.headline,
        finding.story,
    ]
    return " ".join(dict.fromkeys(p for p in parts if p)).lower()


def _card_sort_key(card: dict) -> tuple[int, int, str]:
    f = card["finding"]
    return (0 if card["noteworthy"] else 1, CATEGORY_ORDER.index(f.category), f.name)


def _evidence_sort_key(rec, clinical_by_ref=None, rare_het_af=None) -> tuple[int, ...]:
    """Strongest evidence first, then plausibility, then category rank.

    Grade is the whole story only when two findings carry the same stars —
    but among equal grades, a call at a common allele frequency is far more
    likely to survive confirmation than one the array may have misread, and
    the reader should meet the likelier one first. Plausibility ranks
    recorded-common (af at or above the rare-het threshold), then
    recorded-rare, then unrecorded (a gap, not rarity). A recommendation
    with no linked clinical finding — PGx, profile, QC — takes the neutral
    common bucket so it is never treated as having a missing frequency.
    """
    finding = clinical_by_ref.get(rec.finding_ref) if clinical_by_ref else None
    if finding is None:
        plausibility = 0
    elif finding.population_af is None:
        plausibility = 2
    elif rare_het_af is not None and finding.population_af < rare_het_af:
        plausibility = 1
    else:
        plausibility = 0
    return (
        recommend.GRADE_RANK[rec.grade],
        plausibility,
        recommend.CATEGORY_RANK[rec.category],
        rec.title,
    )


# Display-only. Drugs a reader is likely to look up; not a formulary and not
# an actionability list. Used to keep the default drug index short (#147).
def drug_index_priority_rows(
    rows: list[dict], notable_genes: set[str] | None = None
) -> list[dict]:
    """Lead drug-index subset: called and tagged rows only."""
    return [row for row in rows if row["status"] in ("called", "tagged")]


def _list_phrase(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def briefing_sentences(
    *,
    callable_pgx: list[PgxFinding],
    uncallable_pgx: list[PgxFinding],
    worth_acting_on: list,
    reportable_prs: list[PRSFinding],
    pgx_stage_ran: bool,
    tagged_pgx: list[PgxFinding] | None = None,
    words: SourceWords | None = None,
) -> list[str]:
    """Cover briefing for the report.

    The pharmacogenomic line carries the read denominator and the untested count.
    Counts and names only; no new advice.
    """
    if words is None:
        words = source_words(SourceKind.ARRAY)
    sentences: list[str] = []

    if not pgx_stage_ran:
        sentences.append(
            "The pharmacogenomic stage did not run, so there is no drug-gene "
            "result in this report."
        )
    else:
        read_genes = {g.gene for g in callable_pgx}
        tag_genes = {g.gene for g in (tagged_pgx or [])} - read_genes
        untested_genes = {g.gene for g in uncallable_pgx} - read_genes - tag_genes
        n_read = len(read_genes)
        n_total = n_read + len(tag_genes) + len(untested_genes)
        n_untested = len(untested_genes)
        show_total = n_total > n_read
        gene_word = "gene" if n_total == 1 else "genes"
        read_clause = f"{n_read} of {n_total} medicine {gene_word} could be read"
        untested_clause = (
            f"The other {n_untested} could not be read from this input and "
            f"{'counts' if n_untested == 1 else 'count'} as untested."
        )

        notable = [g for g in callable_pgx if _is_notable_pgx(g)]
        if notable:
            from . import pgx

            bits = [
                f"{g.gene} ({pgx.genotype_keyed_phrase(g) or g.phenotype})"
                if (pgx.genotype_keyed_phrase(g) or g.phenotype)
                else g.gene
                for g in notable[:4]
            ]
            extra = ""
            if len(notable) > 4:
                extra = f", and {len(notable) - 4} more"
            lead = (
                f"{read_clause}. Of those, "
                if show_total
                else f"Of the genes {words.caller_noun} could read, "
            )
            tail = (
                " is not the typical metaboliser result."
                if len(notable) == 1
                else " are not typical metaboliser results."
            )
            sentence = (
                lead
                + _list_phrase(bits)
                + extra
                + tail
                + " Show a prescriber before any of the affected drugs come up."
            )
            if show_total and n_untested:
                sentence += " " + untested_clause
            sentences.append(sentence)
        elif callable_pgx:
            if show_total:
                sentence = f"{read_clause}; none of those had a non-typical result."
                if n_untested:
                    sentence += " " + untested_clause
                sentences.append(sentence)
            else:
                sentences.append(
                    f"Of the pharmacogenomic genes {words.caller_noun} could read, none had a "
                    "non-typical metaboliser result."
                )

    family = [r for r in worth_acting_on if r.category is recommend.Category.FAMILY]
    confirm = [
        r for r in worth_acting_on if r.category is recommend.Category.CONFIRMATORY
    ]
    if confirm:
        sentences.append(
            f"{len(confirm)} finding"
            f"{'s' if len(confirm) != 1 else ''} would need a real laboratory "
            "test before anyone should act on them."
        )
    if family:
        sentences.append(
            f"{len(family)} carrier finding"
            f"{'s' if len(family) != 1 else ''} "
            "worth mentioning if you plan a family."
        )

    return sentences


def prs_row_meaning(finding: PRSFinding) -> str:
    """One plain sentence for a score row: what the percentile means, and whether to act."""
    if finding.percentile is None:
        return "No percentile, so there is no rank to act on."
    n = int(round(finding.percentile))
    if finding.ancestry_used:
        ref = f"people in the {finding.ancestry_used} reference"
    else:
        ref = "an unmatched distribution (not ancestry-adjusted)"
    if not finding.ancestry_used:
        return (
            f"This sits at the {recommend._ordinal(finding.percentile)} percentile "
            f"of {ref}. Do not treat it as your position in any real group, and "
            "do not act on it."
        )
    if finding.percentile >= 100 - recommend.TAIL_PERCENTILE:
        return (
            f"Higher than about {n} in 100 {ref}. A rank, not a diagnosis. "
            "Mention at a GP visit if you already talk about this condition. "
            "Not a reason to book extra tests."
        )
    if finding.percentile <= recommend.TAIL_PERCENTILE:
        return (
            f"Lower than most {ref} (about {n} in 100 scored lower than this). "
            "A rank, not a diagnosis. Mention at a GP visit if you already "
            "talk about this condition. Not a reason to skip recommended screening."
        )
    return (
        f"Near the middle of {ref} (about {n} in 100 scored lower than this). "
        "Typical. No action."
    )


def prs_explainer_lines(
    words: SourceWords | None = None, kind: SourceKind = SourceKind.ARRAY
) -> list[str]:
    if words is None:
        words = source_words(SourceKind.ARRAY)
    lines = [
        "A polygenic score adds up many small genetic effects and ranks you among people with similar ancestry. It is not a test for a disease. A high rank often means only a small extra chance of the condition.",
        f"Only scores where enough of the model's weight was actually read from {words.the_input} (default 80%) are shown. The rest are named under withheld, without a percentile — a number from half a model is not a rank.",
        "About the 10th to 90th percentile is typical. Only the outer tenths become recommendations, and even those do not change screening or treatment. In Australia, screening is decided by age, sex, symptoms and family history — the programs listed separately in this report.",
        "What to do: if a score is in the outer tenths and you already see a GP about that condition, mention it. Otherwise, nothing. Do not start supplements, extra scans, or medication changes from a percentile.",
    ]
    if kind is SourceKind.WGS:
        lines.append(
            "Scoring positions not listed in the file were counted as matching "
            "the reference, which is how a whole-genome file records them, and "
            "not something an exome or a genotyping export can say."
        )
    return lines


PRS_EXPLAINER = prs_explainer_lines()


POLYGENIC_GROUP_EXPLAINER = "This is a genetic rank, not a test for a disease."
POLYGENIC_GROUP_ACTION = (
    "Mention it at a GP visit only if you already talk about this condition. "
    "Do not book extra tests, scans or specialist referrals from this number. "
    "No Australian screening program currently uses a polygenic score to decide who is tested."
)


def drug_index_rows(
    findings: list[PgxFinding],
    taken: list[str],
    words: SourceWords | None = None,
) -> list[dict]:
    """One row per (drug, gene). Lookup table, not new evidence."""
    if words is None:
        words = source_words(SourceKind.ARRAY)
    rows: list[dict] = []
    for gene in findings:
        if gene.uncallable_reason:
            status = "untested"
            detail = words.not_measured
        elif gene.tagged:
            status = "tagged"
            detail = (
                "tag SNP not detected; other variants not tested"
                if gene.tag_negative
                else (gene.phenotype or "tagged proxy, not a sequenced type")
            )
        else:
            status = "called"
            detail = gene.phenotype or gene.diplotype or "called"
        matched = {m.drug for m in medications.match(taken, gene.drugs)}
        for drug in gene.drugs:
            rows.append(
                {
                    "drug": drug,
                    "gene": gene.gene,
                    "status": status,
                    "detail": detail,
                    "current": drug in matched,
                }
            )
    rows.sort(
        key=lambda r: (
            not r["current"],
            0 if r["status"] == "called" else 1 if r["status"] == "tagged" else 2,
            r["drug"].casefold(),
            r["gene"].casefold(),
        )
    )
    return rows


_NO_COMPOSITION_REASON = (
    "The ancestry model returned no composition estimate for this sample, so none "
    "is shown. The population above is the closest single reference group, not a "
    "breakdown."
)


def _no_composition_estimate() -> dict:
    return {
        "rows": [],
        "method_text": "",
        "reason": _NO_COMPOSITION_REASON,
    }


def ancestry_composition(ancestry: AncestryResult | None) -> dict | None:
    """Estimated ancestry composition for the viewer, or None when refused.

    None means the coverage gate refused the call (`result.ancestry is None`)
    or accepted it only below the trusted floor. A refused inference gets no
    composition block at all: a chart of a call we would not stand behind is
    worse than no chart.

    `probabilities` is never used here. It is the posterior over one label —
    the model's confidence, not a mixture — and drawing it as composition is
    the specific misreading this view has to avoid.
    """
    if ancestry is None:
        return None
    if not ancestry.is_reliable:
        return None
    if not ancestry.mixture:
        return _no_composition_estimate()

    raw: dict[str, float] = {}
    for code, value in ancestry.mixture.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number < 0:
            continue
        raw[code] = number

    total = sum(raw.values())
    if 0.9 <= total <= 1.1:
        fractions = raw
    elif 90.0 <= total <= 110.0:
        fractions = {code: value / 100.0 for code, value in raw.items()}
    else:
        return _no_composition_estimate()

    rows: list[dict] = []
    for code, fraction in sorted(fractions.items(), key=lambda kv: (-kv[1], kv[0])):
        percent_text = f"{fraction * 100:.0f}%"
        if percent_text == "0%":
            continue
        rows.append(
            {
                "code": code,
                "label": PGS_BROAD_ANCESTRY.get(code.upper(), code),
                "fraction": fraction,
                "percent_text": percent_text,
                "bar_width": round(fraction * 100, 1),
            }
        )
    if not rows:
        return _no_composition_estimate()

    method_text = f"Estimated by the {ancestry.panel} reference panel"
    if ancestry.mixture_method:
        method_text += f" ({ancestry.mixture_method})"
    dropped_small = len(rows) < len(fractions)
    return {
        "rows": rows,
        "method_text": method_text,
        "small_note": "Components under 0.5% are not shown." if dropped_small else "",
    }


def build_context(
    result: AnalysisResult, settings: Settings, *, limited: bool = False
) -> dict:
    """Assemble the render context shared by both output formats."""
    from . import pgx
    from .pgx import REFERENCE_ALLELE_SENTENCE

    words = source_words(result.provenance.source_kind, imputed=bool(result.imputation))
    imputation_ran = bool(result.imputation)
    rendered_at = _utc_now()
    # `analysed_at` records when the data was analysed; `rendered_at` is now.
    # A report rendered weeks later by newer code shows both, so a reader can
    # tell which code produced the page they are reading.
    analysed_at = result.provenance.analysed_at
    if analysed_at.tzinfo is None:
        # Legacy naive timestamps are UTC; compare, do not rewrite.
        analysed_aware = analysed_at.replace(tzinfo=UTC)
    else:
        analysed_aware = analysed_at
    # Absolute difference, so a future timestamp cannot silently collapse the
    # two labels either. One shared boolean keeps the PGx and GP cards from
    # implementing different date rules.
    analysed_long_ago = abs(rendered_at - analysed_aware) > timedelta(hours=24)
    reportable = result.reportable_prs(
        settings.min_weight_mass_coverage, settings.min_measured_fraction
    )
    prs_sex = result.effective_prs_sex
    reportable_ids = {id(p) for p in reportable}
    # Withheld scores, each with the reason it was held back. Same set
    # `suppressed_prs` counts; listing them by name is what makes the gate
    # visible as a gate rather than as an absence of findings (issue #70
    # item 4). Every entry in `result.prs` lands either in `reportable` or
    # here, so shown + withheld always accounts for every computed score
    # (issue #231) -- including scores whose percentile is None because no
    # reference distribution matched the inferred ancestry. Ordered as
    # `result.prs` is, so the list is stable between the two formats.
    withheld_prs = [
        (p, withheld_reason(p, settings, sample_sex=prs_sex))
        for p in result.prs
        if id(p) not in reportable_ids
    ]
    recommendations = recommend.build(result, settings)

    # Every clinical finding by the reference `from_clinical` keys its cards
    # with (rsID, else chrom:posREF>ALT), so recommendations and rows can be
    # joined without a second mapping convention. Drives plausibility-aware
    # ordering, the rare-het row caveats, and the GP card's frequency line.
    clinical_by_ref = {
        c.rsid or f"{c.chrom}:{c.pos}{c.ref}>{c.alt}": c for c in result.clinical
    }
    rare_het_caveats = {
        ref: caveat
        for ref, finding in clinical_by_ref.items()
        if (caveat := recommend.rare_het_caveat(finding, settings.rare_het_af))
        is not None
    }

    def _evidence_key(rec):
        return _evidence_sort_key(rec, clinical_by_ref, settings.rare_het_af)

    # Mitochondrial sample QC (issue #229). When the haplogroups stage did not
    # run (or predates the QC field), a measured MT finding's card carries the
    # same caveat in memory so both formats say the call was never checked;
    # `ok` and `noisy` results must not get it. `noisy` routing happens in
    # `results.load_result`, which sets artifact_reason instead.
    mt_qc_status = result.haplogroups.mt_qc_status if result.haplogroups else "not_run"
    mt_qc_unavailable = mt_qc_status == "not_run"
    if mt_qc_unavailable:
        mt_variant_refs = {
            f.rsid or f"{f.chrom}:{f.pos}{f.ref}>{f.alt}"
            for f in result.clinical
            if (
                is_mt_chrom(f.chrom)
                and f.origin is not GenotypeOrigin.IMPUTED
                and not f.artifact_reason
                and f.evidence_tier != "limited"
            )
        }
        if mt_variant_refs:
            recommendations = [
                r.model_copy(update={"caveats": [*r.caveats, MT_QC_UNAVAILABLE_TEXT]})
                if r.finding_ref in mt_variant_refs
                else r
                for r in recommendations
            ]

    pgx_by_gene = {g.gene: g for g in result.pgx}
    recommendations = [
        r.model_copy(
            update={
                "how_sure": how_sure_line(r, clinical_by_ref, pgx_by_gene),
                "found_line": found_line(r, clinical_by_ref, pgx_by_gene),
            }
        )
        for r in recommendations
    ]

    measured_clinical = [
        c
        for c in result.clinical
        if c.origin is not GenotypeOrigin.IMPUTED
        and not c.is_suspected_artifact
        and c.evidence_tier != "limited"
    ]
    imputed_clinical = [
        c
        for c in result.clinical
        if c.origin is GenotypeOrigin.IMPUTED
        and not c.is_suspected_artifact
        and c.evidence_tier != "limited"
    ]
    limited_clinical = [
        c
        for c in result.clinical
        if c.evidence_tier == "limited" and not c.is_suspected_artifact
    ]
    limited_artifact_clinical = [
        c
        for c in result.clinical
        if c.evidence_tier == "limited" and c.is_suspected_artifact
    ]
    artifact_clinical = [
        c
        for c in result.clinical
        if c.is_suspected_artifact and c.evidence_tier != "limited"
    ]
    # The artefact-rate sentence describes homozygous pathogenic calls
    # specifically (issue #230): single-copy (hemizygous, homoplasmic — and
    # with it, noisy-MT) artifacts do not inflate a count that exists to
    # show the platform's two-copy error rate.
    homozygous_artifact_count = sum(
        1 for c in artifact_clinical if c.zygosity == "homozygous_alt"
    )
    carrier_coverage = carrier.with_finding_counts(
        result.carrier_coverage,
        [c for c in result.clinical if c.evidence_tier != "limited"],
    )
    tagged_pgx = [g for g in result.pgx if g.tagged]
    callable_pgx = [g for g in result.pgx if not g.uncallable_reason and not g.tagged]
    uncallable_pgx = [g for g in result.pgx if g.uncallable_reason]

    def _pgx_lead_sort_key(gene: PgxFinding) -> tuple:
        lead = _is_notable_pgx(gene) or (gene.tagged and not gene.tag_negative)
        return (0 if lead else 1, gene.gene)

    callable_pgx.sort(key=_pgx_lead_sort_key)
    tagged_pgx.sort(key=_pgx_lead_sort_key)
    fda_label_flags = pgx.fda_label_flags([*callable_pgx, *tagged_pgx])
    fda_label_caveat = pgx.FDA_LABEL_CAVEAT
    catalogue_names = _catalogue_names(result)
    panel_findings, catalogue_text = _deduped_panel(result)
    taken = result.profile.medications if result.profile else []
    all_pgx_drugs: list[str] = []
    for g in result.pgx:
        all_pgx_drugs.extend(g.drugs)
    unmatched_medications = medications.unmatched(taken, all_pgx_drugs) if taken else []
    # Empty when there is no profile, so every `{% if taken_drugs... %}` guard
    # in the templates is false and both formats render exactly as they did
    # before this field existed.
    taken_drugs = (
        {
            g.gene: [m.drug for m in medications.match(taken, g.drugs)]
            for g in result.pgx
        }
        if taken
        else {}
    )
    categories = _group_categories(
        result,
        reportable,
        measured_clinical,
        imputed_clinical,
        artifact_clinical,
        callable_pgx,
        uncallable_pgx,
        tagged_pgx,
        panel_findings,
        settings,
    )

    # Three axes now, and they are read in this order. Provenance (issue #47)
    # is first because a guideline item is not a finding about this person's
    # genome and must never appear in a list a reader will read as one.
    guideline_recommendations = [
        r
        for r in recommendations
        if r.provenance is RecommendationProvenance.DEMOGRAPHIC
    ]
    genetic_recommendations = [
        r for r in recommendations if r.provenance is RecommendationProvenance.GENOMIC
    ]
    worth_acting_on = [
        r
        for r in genetic_recommendations
        if r.actionability is Actionability.ACTIONABLE
    ]
    # Issue #147: a called-normal gene is still ACTIONABLE because the gene
    # is on a CPIC list. It is not a next step. Demote those out of the
    # lead block into a one-line typical summary so Worth acting on stays
    # things that actually change a conversation this week.
    typical_pgx_recs = [
        r for r in worth_acting_on if _pgx_rec_is_typical(r, pgx_by_gene)
    ]
    typical_pgx_ids = {id(r) for r in typical_pgx_recs}
    unusable_pgx_recs = [
        r for r in worth_acting_on if _pgx_rec_is_unusable(r, pgx_by_gene)
    ]
    unusable_pgx_ids = {id(r) for r in unusable_pgx_recs}
    worth_acting_on = [
        r
        for r in worth_acting_on
        if id(r) not in typical_pgx_ids and id(r) not in unusable_pgx_ids
    ]
    typical_pgx_genes: list[str] = []
    seen_typical: set[str] = set()
    for rec in typical_pgx_recs:
        name = rec.gene or rec.finding_ref
        if name and name not in seen_typical:
            seen_typical.add(name)
            typical_pgx_genes.append(name)
    unusable_pgx_genes: list[str] = []
    seen_unusable: set[str] = set()
    for rec in unusable_pgx_recs:
        name = rec.gene or rec.finding_ref
        if name and name not in seen_unusable:
            seen_unusable.add(name)
            unusable_pgx_genes.append(name)
    # Cards whose action is "no action" (inferred assembly, probable
    # artifacts, unmatched medications) used to lead Worth acting on
    # because data-quality is ACTIONABLE. They are QC notes, not a next
    # step. Keep them visible; do not paint them as something to do.
    no_action_notes = [r for r in worth_acting_on if _action_says_none(r)]
    no_action_ids = {id(r) for r in no_action_notes}
    worth_acting_on = [r for r in worth_acting_on if id(r) not in no_action_ids]
    # Uncallable CPIC genes are ACTIONABLE because a guideline list exists,
    # the same trap as a *1/*1. They are a gap, not a conversation this week.
    # Keep the table; do not let 15-20 untested genes lead the page.
    # Collect from every genomic rec, not only ACTIONABLE ones: a gene off the
    # CPIC Level A list used to leak into Worth knowing as a full card while
    # the Level A uncallables sat in the compact table.
    # Current-medication uncallables stay out of the table — "you take this
    # and the chip could not read the gene" is a conversation this week.
    uncallable_genes = {g.gene for g in uncallable_pgx}
    pgx_gaps = [
        r
        for r in genetic_recommendations
        if r.gene is not None
        and r.gene in uncallable_genes
        and r.category is not recommend.Category.CURRENT_MEDICATIONS
    ]
    gap_ids = {id(r) for r in pgx_gaps}
    worth_acting_on = [r for r in worth_acting_on if id(r) not in gap_ids]
    # Issue #70 item 3: the report's spine is what acting on a finding means.
    # `worth_acting_on` is partitioned, in its existing order, into three
    # blocks: data-quality items stay first with no heading of their own (a
    # contamination signal invalidates everything below it -- see
    # `recommend.CATEGORY_RANK`); items about a drug the person is taking now
    # follow under their own heading; the remaining actionable items close.
    # `from_profile` unmatched items enter the current-medications lead block
    # directly (issue #123) rather than faking actionability.
    profile_med_items = [
        r
        for r in genetic_recommendations
        if r.category is recommend.Category.CURRENT_MEDICATIONS
        and r.finding_ref == "profile"
    ]
    profile_no_action = [r for r in profile_med_items if _action_says_none(r)]
    profile_med_items = [
        r for r in profile_med_items if id(r) not in {id(x) for x in profile_no_action}
    ]
    for rec in profile_no_action:
        if id(rec) not in no_action_ids:
            no_action_notes.append(rec)
            no_action_ids.add(id(rec))
    quality_actions = [
        r for r in worth_acting_on if r.category is recommend.Category.DATA_QUALITY
    ]
    medication_actions = [
        r
        for r in worth_acting_on
        if r.category is recommend.Category.CURRENT_MEDICATIONS
    ] + profile_med_items
    other_actions = [
        r
        for r in worth_acting_on
        if r.category
        not in (recommend.Category.DATA_QUALITY, recommend.Category.CURRENT_MEDICATIONS)
    ]
    # Scroll order on the page is strongest evidence first. Keep data-quality
    # and current-medication partitions where they are (a bad sample, and a
    # drug already being taken, outrank a grade). Everything else in the
    # action lane, and the meaning lane, sorts by grade then category.
    discuss_actions = sorted(other_actions, key=_evidence_key)
    gp_handoff_all = [
        r for r in discuss_actions if r.category in _GP_HANDOFF_CATEGORIES
    ]
    gp_handoff = gp_handoff_all[:GP_HANDOFF_LIMIT]
    gp_handoff_further = max(0, len(gp_handoff_all) - GP_HANDOFF_LIMIT)
    # A quiet carrier keeps its three lines exactly as they are (#242): a
    # confirmatory-test name under "mention it if you are planning a family"
    # reads as an instruction to book one.
    het_counts = recommend._measured_het_counts(result.clinical)
    gp_quiet_carrier_refs = {
        ref
        for ref, finding in clinical_by_ref.items()
        if recommend._is_quiet_carrier(finding, het_counts)
    }
    gp_confirmatory_tests = {
        r.finding_ref: gp_confirmatory_test_line(clinical_by_ref[r.finding_ref])
        for r in gp_handoff
        if r.finding_ref in clinical_by_ref
        and r.finding_ref not in gp_quiet_carrier_refs
    }
    rest = [
        r
        for r in genetic_recommendations
        if r not in medication_actions
        and r not in worth_acting_on
        and id(r) not in typical_pgx_ids
        and id(r) not in unusable_pgx_ids
        and id(r) not in no_action_ids
        and id(r) not in gap_ids
    ]
    rest = sorted(rest, key=_evidence_key)
    action_shared_caveats = shared_caveat_note(
        quality_actions + medication_actions + discuss_actions,
        result.provenance.source_kind,
    )
    worth_knowing_shared_caveats = shared_caveat_note(
        rest, result.provenance.source_kind
    )
    guideline_shared_caveats = shared_caveat_note(
        guideline_recommendations, result.provenance.source_kind
    )
    drug_index = drug_index_rows(result.pgx, taken, words)
    drug_index_lead = drug_index_priority_rows(drug_index)
    drug_index_summary = drug_index_summary_sentence(
        len(callable_pgx), len(tagged_pgx), len(uncallable_pgx), words
    )
    pgx_card_summary = pgx_card_summary_lines(callable_pgx, tagged_pgx, uncallable_pgx)
    catalogue_checked = sum(
        len(section["panel_typical"]) + len(section["panel_exceptions"])
        for section in categories
    )
    catalogue_exceptions = sum(
        len(section["panel_exceptions"]) for section in categories
    )
    catalogue_imputed = sum(len(s["panel_imputed"]) for s in categories)
    catalogue_not_on_chip = sum(len(s["panel_not_on_chip"]) for s in categories)
    panel_imputed = [f for f in panel_findings if f.status is PanelStatus.IMPUTED]
    measured_panel = [f for f in panel_findings if f.status is PanelStatus.MEASURED]
    card_findings = [f for f in panel_findings if _is_genotype_card(f)]
    genotype_cards = [
        {"finding": f, "noteworthy": is_noteworthy_catalogue(f)} for f in card_findings
    ]
    genotype_cards.sort(key=_card_sort_key)
    for section in categories:
        section["genotype_cards"] = [
            c for c in genotype_cards if c["finding"].category is section["category"]
        ]
    genotype_rows = [f for f in measured_panel if not has_snp_story(f)]
    genotype_unmeasured = [
        f
        for f in panel_findings
        if f.status not in (PanelStatus.MEASURED, PanelStatus.IMPUTED)
    ]
    topic_packs = [
        {
            "key": key,
            "label": label,
            "cards": [c for c in genotype_cards if key in c["finding"].topics],
        }
        for key, label in TOPIC_LABELS.items()
    ]
    tail_prs = [
        p
        for p in reportable
        if (category_for_prs(p) is not Category.RESEARCH_ONLY)
        and p.percentile is not None
        and (
            p.percentile <= recommend.TAIL_PERCENTILE
            or p.percentile >= 100 - recommend.TAIL_PERCENTILE
        )
    ]
    tail_prs_ids = {id(p) for p in tail_prs}
    polygenic_table = [
        row
        for section in categories
        for row in section["prs_rows"]
        if id(row["primary"]) in tail_prs_ids
    ]
    polygenic_table.sort(
        key=lambda row: abs((row["primary"].percentile or 50.0) - 50.0),
        reverse=True,
    )

    body_chapters = [
        s
        for cat in REPORT_BODY_ORDER
        for s in categories
        if s["category"] is cat and _chapter_has_content(s)
    ]

    category_map = {s["category"]: s for s in categories}
    medicines_section = category_map[Category.MEDICATIONS]
    carrier_section = category_map[Category.CARRIER_FAMILY]
    data_quality_section = category_map[Category.DATA_QUALITY]
    other_unsorted_section = category_map[Category.OTHER_UNSORTED]
    research_only_section = category_map[Category.RESEARCH_ONLY]

    quality_verdict = (
        (quality_actions[0].headline or quality_actions[0].title)
        if quality_actions
        else QUALITY_VERDICT_OK
    )

    grouped_recommendations = [
        (category.value, list(items))
        for category, items in itertools.groupby(rest, key=lambda r: r.category)
    ]

    has_medicines = (
        (not result.pgx)
        or _chapter_has_content(medicines_section)
        or bool(
            callable_pgx
            or tagged_pgx
            or uncallable_pgx
            or typical_pgx_genes
            or unusable_pgx_genes
        )
    )
    has_carrier = bool(carrier_coverage) or _chapter_has_content(carrier_section)
    has_ancestry = bool(result.haplogroups or result.ancestry)

    briefing = briefing_sentences(
        callable_pgx=callable_pgx,
        uncallable_pgx=uncallable_pgx,
        tagged_pgx=tagged_pgx,
        worth_acting_on=worth_acting_on,
        reportable_prs=reportable,
        pgx_stage_ran=bool(result.pgx),
        words=words,
    )

    quality_tiles: list[dict[str, str]] = [
        {
            "label": "Variants in the export",
            "value": f"{result.provenance.snp_count:,}",
        },
    ]
    if result.provenance.duplicate_positions_removed:
        quality_tiles.append(
            {
                "label": "Variants analysed",
                "value": f"{(result.provenance.snp_count - result.provenance.duplicate_positions_removed):,}",
            }
        )
    if result.imputation:
        quality_tiles.append(
            {
                "label": "After imputation",
                "value": f"{result.imputation.total_retained:,}",
            }
        )
        density_gain = result.imputation.density_gain or 0
        quality_tiles.append(
            {
                "label": "Density gain",
                "value": f"{density_gain:.0f}\u00d7",
            }
        )
        quality_tiles.append(
            {
                "label": "Filled-in DNA kept",
                "value": f"{result.imputation.total_retained:,} (DR2 \u2265 {result.imputation.min_dr2})",
            }
        )
    elif words.filled_in_not_run_tile:
        quality_tiles.append(
            {
                "label": "Filled-in DNA",
                "value": words.filled_in_not_run_tile,
            }
        )
    build_val = f"GRCh{result.provenance.build_final}"
    if result.provenance.build_detected:
        build_val += " (guessed from variant positions)"
    quality_tiles.append(
        {
            "label": "Genome build",
            "value": build_val,
        }
    )
    if result.provenance.chip:
        quality_tiles.append(
            {
                "label": "Chip",
                "value": str(result.provenance.chip),
            }
        )
    if result.provenance.inferred_sex:
        quality_tiles.append(
            {
                "label": "Inferred sex",
                "value": str(result.provenance.inferred_sex),
            }
        )

    build_line = f"Genome build: GRCh{result.provenance.build_final}"
    if result.provenance.build_detected:
        build_line += " (guessed from variant positions, not labelled in the file)"
    if result.provenance.duplicate_positions_removed:
        variant_line = (
            f"Variants in the export: {result.provenance.snp_count:,} "
            f"({result.provenance.duplicate_positions_removed:,} duplicate positions dropped)"
        )
    else:
        variant_line = f"Variants in the export: {result.provenance.snp_count:,}"
    if result.imputation:
        imputation_line = f"Filled-in DNA: {result.imputation.total_retained:,} kept (DR2 \u2265 {result.imputation.min_dr2})"
    else:
        imputation_line = words.filled_in_not_run_line
    if result.ancestry:
        cov_pct = f"{result.ancestry.coverage * 100:.0f}%"
        ancestry_line = f"Ancestry model coverage: {result.ancestry.n_variants_used:,} sites used ({cov_pct} coverage)"
    else:
        ancestry_line = "Ancestry could not be inferred."
    how_made_lines = [build_line, variant_line]
    if imputation_line:
        how_made_lines.append(imputation_line)
    how_made_lines.append(ancestry_line)

    imputation_rows: list[dict[str, str]] = []
    imputation_dr2_note = ""
    if result.imputation:
        for c in result.imputation.chromosomes:
            imputation_rows.append(
                {
                    "chrom": str(c.chrom),
                    "input": f"{c.sites_input:,}" if c.sites_input is not None else "—",
                    "conformed": f"{c.sites_conformed:,}"
                    if c.sites_conformed is not None
                    else "—",
                    "dropped": f"{c.sites_dropped_conform:,}"
                    if c.sites_dropped_conform is not None
                    else "—",
                    "retained": f"{c.sites_retained:,}"
                    if c.sites_retained is not None
                    else "—",
                    "dr2": f"{c.mean_dr2:.3f}" if c.mean_dr2 is not None else "—",
                }
            )
        imputation_dr2_note = (
            f"Only the more certain fill-ins were kept (DR2 \u2265 {result.imputation.min_dr2}). "
            "DR2 is how sure that guess is; weaker guesses are dropped so they do not pad the count. "
            "Sites used only for ancestry matching are kept regardless and are not used as clinical findings."
        )

    ancestry_lines: list[dict[str, str]] = []
    if result.ancestry:
        cov_pct = f"{result.ancestry.coverage * 100:.0f}%"
        ancestry_lines.append(
            {
                "key": "coverage",
                "text": f"{result.ancestry.n_variants_used:,} of the model's sites observed ({cov_pct} coverage).",
            }
        )
        voting_panels: dict[str, str] = {}
        dropped_panels: list[str] = []
        for p, v in result.ancestry.panel_superpopulations.items():
            if v == "dropped (coverage < floor)":
                dropped_panels.append(p)
            else:
                voting_panels[p] = v
        if len(voting_panels) > 1:
            agreed = len(set(voting_panels.values())) == 1
            status_str = "agreed" if agreed else "disagreed"
            pairs = ", ".join(
                f"{panel} \u2192 {pop}" for panel, pop in sorted(voting_panels.items())
            )
            fusion_text = f"Fused across {len(voting_panels)} reference panels, which {status_str}: {pairs}."
            if not agreed:
                fusion_text += (
                    " The label above is the fused posterior, not any one panel's call."
                )
            ancestry_lines.append(
                {
                    "key": "fusion",
                    "text": fusion_text,
                }
            )
        for p in sorted(dropped_panels):
            ancestry_lines.append(
                {
                    "key": "dropped",
                    "text": f"{p} was not fused (coverage below floor).",
                }
            )
        ancestry_lines.append(
            {
                "key": "why",
                "text": (
                    "Ancestry is reported because it determines which reference population the polygenic "
                    "score percentiles below are computed against \u2014 not as an ancestry product in itself."
                ),
            }
        )
        if not result.ancestry.is_reliable:
            ancestry_lines.append(
                {
                    "key": "low_coverage",
                    "text": (
                        "This call is based on low model coverage, so the percentiles that depend on it "
                        "should be read as approximate."
                    ),
                }
            )
    else:
        ancestry_lines.append(
            {
                "key": "not_inferred",
                "text": (
                    "Ancestry could not be inferred. Percentiles below fall back to each score's own "
                    "reference distribution and are not matched to this sample's ancestry."
                ),
            }
        )

    mt_qc_lines: list[str] = []
    if result.provenance.heterozygous_mt_count > 0:
        mt_qc_lines.append(
            f"{result.provenance.heterozygous_mt_count} heterozygous mitochondrial calls were found. "
            "The mitochondrial genome is haploid, so these indicate genotyping noise or sample contamination "
            "and are a reason to treat marginal findings cautiously."
        )
    if mt_qc_unavailable:
        mt_qc_lines.append(MT_QC_UNAVAILABLE_TEXT)

    sections: list[Section] = []

    if briefing:
        in_brief_items = [
            SectionItem(kind="briefing", ref=None, label=s) for s in briefing
        ]
        sections.append(
            Section(
                key="in-brief",
                label="In brief",
                anchor="in-brief",
                kind="briefing",
                open_by_default=False,
                section=None,
                items=in_brief_items,
                count=len(in_brief_items),
                empty=len(in_brief_items) == 0,
                always_show=False,
            )
        )

    actions_items = [
        SectionItem(
            kind="action",
            ref=r.gene or r.finding_ref,
            label=r.headline or r.title,
        )
        for r in (quality_actions + medication_actions + discuss_actions)
    ]
    sections.append(
        Section(
            key="look-into-this",
            label="Look into this",
            anchor="look-into-this",
            kind="actions",
            open_by_default=True,
            section=None,
            items=actions_items,
            count=len(actions_items),
            empty=len(actions_items) == 0,
            always_show=True,
        )
    )

    worth_knowing_items: list[SectionItem] = []
    for row in polygenic_table:
        worth_knowing_items.append(
            SectionItem(
                kind="prs",
                ref=row["primary"].pgs_id,
                label=row["trait"],
            )
        )
    for group, recs in grouped_recommendations:
        if group in ("confirmatory testing", "family and reproductive"):
            for r in recs:
                worth_knowing_items.append(
                    SectionItem(
                        kind="recommendation",
                        ref=r.gene or r.finding_ref,
                        label=r.headline or r.title,
                    )
                )
    sections.append(
        Section(
            key="worth-knowing",
            label="Worth knowing",
            anchor="worth-knowing",
            kind="worth_knowing",
            open_by_default=True,
            section=None,
            items=worth_knowing_items,
            count=len(worth_knowing_items),
            empty=len(worth_knowing_items) == 0,
            always_show=True,
        )
    )

    for s in body_chapters:
        ch_items = _chapter_items(s)
        sections.append(
            Section(
                key=f"chapter-{s['key']}",
                label=s["label"],
                anchor=f"chapter-{s['key']}",
                kind="chapter",
                open_by_default=False,
                section=s,
                items=ch_items,
                count=len(ch_items),
                empty=len(ch_items) == 0,
                always_show=False,
            )
        )

    if has_medicines:
        med_items = _chapter_items(medicines_section) if result.pgx else []
        if result.pgx:
            if typical_pgx_genes:
                med_items.append(
                    SectionItem(
                        kind="typical_pgx",
                        ref=None,
                        label=f"{len(typical_pgx_genes)} typical genes",
                    )
                )
            if unusable_pgx_genes:
                med_items.append(
                    SectionItem(
                        kind="unusable_pgx",
                        ref=None,
                        label=f"{len(unusable_pgx_genes)} unusable tests",
                    )
                )
        sections.append(
            Section(
                key="medicines",
                label="Medicines",
                anchor="medicines",
                kind="medicines",
                open_by_default=False,
                section=medicines_section,
                items=med_items,
                count=len(med_items),
                empty=len(med_items) == 0,
                always_show=not bool(result.pgx),
            )
        )

    if has_carrier:
        carrier_items: list[SectionItem] = []
        for cov in carrier_coverage:
            carrier_items.append(
                SectionItem(
                    kind="carrier_coverage",
                    ref=cov.gene,
                    label=cov.gene,
                )
            )
        carrier_items.extend(_chapter_items(carrier_section))
        sections.append(
            Section(
                key="carrier-screening",
                label=CARRIER_REPORT_HEADING,
                anchor="carrier-screening",
                kind="carrier",
                open_by_default=False,
                section=carrier_section,
                items=carrier_items,
                count=len(carrier_items),
                empty=len(carrier_items) == 0,
                always_show=False,
            )
        )

    if has_ancestry:
        ancestry_items: list[SectionItem] = []
        if result.ancestry:
            ancestry_items.append(
                SectionItem(
                    kind="ancestry",
                    ref=None,
                    label="Genetic ancestry",
                )
            )
        if result.haplogroups:
            ancestry_items.append(
                SectionItem(
                    kind="haplogroups",
                    ref=None,
                    label="Haplogroups",
                )
            )
        sections.append(
            Section(
                key="ancestry",
                label=ANCESTRY_REPORT_HEADING,
                anchor="ancestry",
                kind="ancestry",
                open_by_default=False,
                section=None,
                items=ancestry_items,
                count=len(ancestry_items),
                empty=len(ancestry_items) == 0,
                always_show=False,
            )
        )

    appendix_items: list[SectionItem] = [
        SectionItem(kind="subblock", ref=None, label="Data quality")
    ]
    if result.family and result.family.checks:
        appendix_items.append(
            SectionItem(kind="subblock", ref=None, label="Family cross-checks")
        )
    if not other_unsorted_section["empty"]:
        appendix_items.append(
            SectionItem(
                kind="subblock",
                ref=None,
                label=other_unsorted_section["label"],
            )
        )
    if not research_only_section["empty"]:
        appendix_items.append(
            SectionItem(
                kind="subblock",
                ref=None,
                label=research_only_section["label"],
            )
        )
    if drug_index:
        appendix_items.append(
            SectionItem(kind="subblock", ref=None, label="Look up a drug")
        )
    if guideline_recommendations:
        appendix_items.append(
            SectionItem(
                kind="subblock",
                ref=None,
                label="Screening that applies to your age and sex",
            )
        )
    if limited_clinical:
        appendix_items.append(
            SectionItem(kind="subblock", ref=None, label="Limited evidence")
        )
    appendix_items.append(
        SectionItem(kind="subblock", ref=None, label="How this report was made")
    )
    sections.append(
        Section(
            key="appendix",
            label="Appendix",
            anchor="appendix",
            kind="appendix",
            open_by_default=False,
            section=None,
            items=appendix_items,
            count=len(appendix_items),
            empty=len(appendix_items) == 0,
            always_show=True,
        )
    )

    report_nav = [
        {"id": s["key"], "label": s["label"], "count": s["count"]} for s in sections
    ]
    sections_by_key = {s["key"]: s for s in sections}

    return {
        "result": result,
        "profile": result.profile,
        # Issue #232: an absent profile silently loses medication matching,
        # the sex-mismatch check and age-and-sex screening. Both formats and
        # the PGx card tell the reader the feature exists instead.
        "profile_missing": result.profile is None,
        "rendered_at": rendered_at,
        "measured_table_lead": MEASURED_TABLE_LEAD,
        "analysed_long_ago": analysed_long_ago,
        "has_medication_list": bool(result.profile and result.profile.medications),
        "pgx_card_name": "pgx-card.html" if result.pgx else "",
        "gp_handoff": gp_handoff,
        "gp_handoff_further": gp_handoff_further,
        "gp_confirmatory_tests": gp_confirmatory_tests,
        "gp_quiet_carrier_refs": gp_quiet_carrier_refs,
        "gp_card_name": "gp-card.html" if gp_handoff_all else "",
        "taken_drugs": taken_drugs,
        "unmatched_medications": unmatched_medications,
        "genetic_recommendations": genetic_recommendations,
        "guideline_recommendations": guideline_recommendations,
        "prs": reportable,
        "polygenic_table": polygenic_table,
        "polygenic_group_explainer": POLYGENIC_GROUP_EXPLAINER,
        "polygenic_group_action": POLYGENIC_GROUP_ACTION,
        "tail_prs": tail_prs,
        "typical_prs": [
            p
            for p in reportable
            if (category_for_prs(p) is not Category.RESEARCH_ONLY)
            and (
                p.percentile is None
                or (
                    recommend.TAIL_PERCENTILE
                    < p.percentile
                    < 100 - recommend.TAIL_PERCENTILE
                )
            )
        ],
        "prs_meaning": {p.pgs_id: prs_row_meaning(p) for p in reportable},
        "prs_notes": _prs_notes(reportable, result.ancestry),
        "prs_explainer": prs_explainer_lines(words, result.provenance.source_kind),
        "words": words,
        "source_kind": result.provenance.source_kind,
        "imputation_ran": imputation_ran,
        "suppressed_prs": len(withheld_prs),
        "withheld_prs": withheld_prs,
        "unmatched_percentiles": [
            p for p in reportable if p.percentile is not None and not p.ancestry_used
        ],
        # Drives the explanatory note in both formats, the same way
        # `unmatched_percentiles` does. Computed here rather than in a template
        # so the two formats cannot disagree about whether to explain the
        # column. Empty for every score today -- see the note in README on why
        # the PGS Catalog supplies no absolute risk.
        "absolute_risk_prs": [p for p in reportable if p.absolute_risk_pct is not None],
        "min_weight_mass": settings.min_weight_mass_coverage,
        "min_measured_fraction": settings.min_measured_fraction,
        "min_stars": settings.clinvar_min_review_stars,
        "carrier_coverage": carrier_coverage,
        # Suspected artifacts are held out of both evidence tiers. Listing a
        # probable misread call beside real ones invites it to be read as a
        # finding, which is the harm the check exists to prevent.
        "measured_clinical": measured_clinical,
        "imputed_clinical": imputed_clinical,
        "artifact_clinical": artifact_clinical,
        "homozygous_artifact_count": homozygous_artifact_count,
        "limited_clinical": limited_clinical,
        "limited_artifact_clinical": limited_artifact_clinical,
        "clinical_by_ref": clinical_by_ref,
        "rare_het_caveats": rare_het_caveats,
        "ancestry_group": (
            SUPERPOP_TO_GNOMAD_GROUP.get(result.ancestry.superpopulation)
            if result.ancestry and result.ancestry.superpopulation != "UNKNOWN"
            else None
        ),
        "clinvar_limited": bool(getattr(result.provenance, "clinvar_limited", False)),
        "mt_qc_status": mt_qc_status,
        "mt_qc_unavailable": mt_qc_unavailable,
        "mt_qc_unavailable_text": MT_QC_UNAVAILABLE_TEXT,
        "callable_pgx": callable_pgx,
        "uncallable_pgx": uncallable_pgx,
        "tagged_pgx": tagged_pgx,
        "fda_label_flags": fda_label_flags,
        "fda_label_caveat": fda_label_caveat,
        "pgx_stage_ran": bool(result.pgx),
        "panel": panel_findings,
        "panel_imputed": panel_imputed,
        "catalogue_imputed": catalogue_imputed,
        "catalogue_names": catalogue_names,
        "catalogue_not_on_chip": catalogue_not_on_chip,
        "catalogue_text": catalogue_text,
        "categories": categories,
        "recommendations": recommendations,
        # Actionability (issue #46) is a second, independent axis: whether an
        # action exists at all, distinct from how strong the evidence is.
        # `worth_acting_on` and the grouped remainder below partition
        # `recommendations` exactly, so nothing can go missing between them.
        "worth_acting_on": worth_acting_on,
        "quality_actions": quality_actions,
        "medication_actions": medication_actions,
        "other_actions": other_actions,
        # Uncallable CPIC genes are demoted from worth_acting_on the same
        # way typical metaboliser calls are. They still render as one table,
        # in the data lane, not as cards.
        "pgx_gaps": pgx_gaps,
        "discuss_actions": discuss_actions,
        "typical_pgx_recs": typical_pgx_recs,
        "typical_pgx_genes": typical_pgx_genes,
        "unusable_pgx_genes": unusable_pgx_genes,
        "no_action_notes": no_action_notes,
        "grade_labels": GRADE_LABELS,
        "grade_means": GRADE_MEANS,
        "briefing": briefing,
        "drug_index": drug_index,
        "drug_index_lead": drug_index_lead,
        "drug_index_summary": drug_index_summary,
        "pgx_card_summary": pgx_card_summary,
        "pgx_reference_allele_note": REFERENCE_ALLELE_SENTENCE,
        "catalogue_checked": catalogue_checked,
        "catalogue_exceptions": catalogue_exceptions,
        "limited": bool(limited),
        "genotype_cards": genotype_cards,
        "genotype_rows": genotype_rows,
        "genotype_unmeasured": genotype_unmeasured,
        "topic_packs": topic_packs,
        "topic_labels": TOPIC_LABELS,
        "actionable_count": len(worth_acting_on),
        # Pre-grouped so HTML and Markdown cannot disagree. `rest` is already
        # sorted by evidence grade, then category, so groups appear strongest
        # first and the two formats stay in lockstep.
        "grouped_recommendations": grouped_recommendations,
        "grade_counts": recommend.counts_by_grade(recommendations),
        "body_chapters": body_chapters,
        "medicines_section": medicines_section,
        "carrier_section": carrier_section,
        "data_quality_section": data_quality_section,
        "other_unsorted_section": other_unsorted_section,
        "research_only_section": research_only_section,
        "quality_verdict": quality_verdict,
        "sections": sections,
        "sections_by_key": sections_by_key,
        "quality_tiles": quality_tiles,
        "imputation_rows": imputation_rows,
        "imputation_dr2_note": imputation_dr2_note,
        "ancestry_lines": ancestry_lines,
        "ancestry_composition": ancestry_composition(result.ancestry),
        "mt_qc_lines": mt_qc_lines,
        "report_nav": report_nav,
        "CARRIER_REPORT_HEADING": CARRIER_REPORT_HEADING,
        "ANCESTRY_REPORT_HEADING": ANCESTRY_REPORT_HEADING,
        "has_medicines": has_medicines,
        "has_carrier": has_carrier,
        "has_ancestry": has_ancestry,
        "action_shared_caveats": action_shared_caveats,
        "worth_knowing_shared_caveats": worth_knowing_shared_caveats,
        "guideline_shared_caveats": guideline_shared_caveats,
        "shared_caveats": list(recommend.shared_caveats(result.provenance.source_kind)),
        "how_made_lines": how_made_lines,
        "family": result.family,
        "family_checks": result.family.checks if result.family else [],
        "family_both_parents": bool(result.family and result.family.both_parents),
        "family_absent_in_both_parents": (
            result.family.absent_in_both_parents if result.family else []
        ),
    }


def render(result: AnalysisResult, settings: Settings) -> str:
    """Render the report to an HTML string."""
    context = build_context(result, settings)
    return (
        _environment(autoescape=True).get_template("report.html.j2").render(**context)
    )


def render_markdown(result: AnalysisResult, settings: Settings) -> str:
    """Render the report to a Markdown string."""
    context = build_context(result, settings)
    return _environment(autoescape=False).get_template("report.md.j2").render(**context)


def write(
    result: AnalysisResult, settings: Settings, *, out_path: Path | None = None
) -> Path:
    """Render and write the HTML report, returning its path."""
    destination = out_path or (
        settings.sample_dir(result.provenance.sample_id) / "report.html"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomicio.write_text(destination, render(result, settings))

    logger.info(
        "Report written to %s (%d PRS shown, %d clinical, %d pharmacogenomic)",
        destination,
        len(
            result.reportable_prs(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            )
        ),
        len(result.clinical),
        len(result.pgx),
    )
    return destination


def write_markdown(
    result: AnalysisResult, settings: Settings, *, out_path: Path | None = None
) -> Path:
    """Render and write the Markdown report, returning its path."""
    destination = out_path or (
        settings.sample_dir(result.provenance.sample_id) / "report.md"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomicio.write_text(destination, render_markdown(result, settings))
    logger.info("Markdown report written to %s", destination)
    return destination


def render_card(result: AnalysisResult, settings: Settings) -> str:
    """Render the printable pharmacogenomic card to an HTML string."""
    context = build_context(result, settings)
    return _environment(autoescape=True).get_template("card.html.j2").render(**context)


def write_card(
    result: AnalysisResult, settings: Settings, *, out_path: Path | None = None
) -> Path | None:
    """Write the printable pharmacogenomic card, or None when there is nothing to card.

    An empty card is worse than no card, and a stale card is worse still. Handed
    to a pharmacist, a page headed "Pharmacogenomic summary" with no rows under
    it reads as "no drug-gene issues found" — which is exactly the
    absent-result-read-as-a-normal-result error that the uncallable-gene handling
    exists to prevent. When the `pharmaco` stage did not run there is nothing to
    hand over, so nothing is written, and any leftover card from an earlier run
    is removed so it cannot be handed over next to a report whose stage did not
    run.
    """
    destination = out_path or (
        settings.sample_dir(result.provenance.sample_id) / "pgx-card.html"
    )
    if not result.pgx:
        logger.info("No pharmacogenomic findings; card not written.")
        if destination.exists():
            destination.unlink()
            logger.warning(
                "Removed leftover %s from an earlier run so it cannot be "
                "handed over next to a report whose pharmacogenomics stage "
                "did not run.",
                destination,
            )
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomicio.write_text(destination, render_card(result, settings))
    logger.info("Pharmacogenomic card written to %s", destination)
    return destination


def render_gp_card(result: AnalysisResult, settings: Settings) -> str:
    """Render the printable GP card to an HTML string."""
    context = build_context(result, settings)
    return (
        _environment(autoescape=True).get_template("gp-card.html.j2").render(**context)
    )


def write_gp_card(
    result: AnalysisResult, settings: Settings, *, out_path: Path | None = None
) -> Path | None:
    """Write the printable GP card, or None when there is nothing to hand over.

    An empty GP card is worse than no card, and a stale card is worse still. Handed
    to a GP, a page headed "Carrier and confirmatory findings" with no rows under
    it reads as "no carrier or confirmatory findings" — which is the same
    absent-result-read-as-a-normal-result error that the uncallable-gene handling
    already documents. When there are no confirmatory or carrier findings in
    `discuss_actions` there is nothing to hand over, so nothing is written, and any
    leftover card from an earlier run is removed so it cannot be handed over next
    to a report with no such findings.
    """
    destination = out_path or (
        settings.sample_dir(result.provenance.sample_id) / "gp-card.html"
    )
    context = build_context(result, settings)
    if not context["gp_handoff"]:
        logger.info(
            "No carrier or confirmatory findings to hand over; GP card not written."
        )
        if destination.exists():
            destination.unlink()
            logger.warning(
                "Removed leftover %s from an earlier run so it cannot be "
                "handed over next to a report with no carrier or confirmatory "
                "findings.",
                destination,
            )
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomicio.write_text(destination, render_gp_card(result, settings))
    logger.info("GP card written to %s", destination)
    return destination


def write_all(result: AnalysisResult, settings: Settings) -> list[Path]:
    """Write every output format, returning the paths actually written.

    The pharmacogenomic card is omitted (and a leftover card is removed) when
    there are no pharmacogenomic findings. The GP card is omitted (and a leftover
    card is removed) when there are no carrier or confirmatory findings to hand
    over. This can return two, three, or four paths.
    """
    paths = [write(result, settings), write_markdown(result, settings)]
    card = write_card(result, settings)
    if card is not None:
        paths.append(card)
    gp_card = write_gp_card(result, settings)
    if gp_card is not None:
        paths.append(gp_card)
    return paths

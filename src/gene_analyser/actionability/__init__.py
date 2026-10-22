"""Whether anything can be done about a finding — the axis beside EvidenceGrade.

`EvidenceGrade` (in `recommend.py`) says how strong the evidence is. This says
whether an action exists at all. The two are independent: a well-evidenced
polygenic score is `preliminary` and not actionable; an uncallable CYP2D6 is
`insufficient` and very much actionable, because "get this tested properly"
is a real action.

This module classifies. It never writes advice, and it never changes a grade.
A gene on none of the curated lists is NOT_ACTIONABLE — never guessed. The
one exception is categorical, not gene-based: a confirmatory-testing or
family/reproductive recommendation produced from a measured, non-artefact
P/LP call is actionable because the call itself is the action, whatever gene
it sits in (issue #228).

Three curated sources, only one of which lives outside this package:

  - CPIC Level A drug-gene pairs (`cpic_level_a.yaml`), hand-transcribed.
  - ACMG SF v3.2 secondary-findings genes (`acmg_sf.yaml`), hand-transcribed.
  - Carrier genes, derived at runtime from the panel catalogue's
    `carrier_family` category (`catalogue.validate()`), not a new file.

Both YAML files carry a required `citation` and `notes` field. They were
transcribed by hand without network access; `notes` says so, and a curator
should diff them against the cited sources before a release.

Nothing here fetches anything over the network. Nothing here reads `recommend`
— the dependency runs one way, `recommend` imports this module, not the
reverse.
"""

from __future__ import annotations

import functools
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from ..catalogue import validate as _validate_catalogue
from ..models import Category as CatalogueCategory

LISTS_DIR = Path(__file__).parent


class Actionability(StrEnum):
    ACTIONABLE = "actionable"
    NOT_ACTIONABLE = "not_actionable"


class ActionabilityListError(ValueError):
    """A curated actionability list failed schema validation."""


def normalise_gene(symbol: str | None) -> str | None:
    """Strip, uppercase, and cut at the first '*' or space.

    `pgx.tagged_hla_b_5701` emits a finding whose `gene` is the literal string
    "HLA-B*57:01" (`pgx.py:305-330`); the curated lists hold "HLA-B". Cutting
    at the first space too is defensive — nothing today emits a spaced gene
    symbol, but a lookup should not silently miss one if it ever does.
    """
    if symbol is None:
        return None
    cleaned = symbol.strip().upper()
    if not cleaned:
        return None
    cleaned = cleaned.split("*", 1)[0].split(" ", 1)[0].strip()
    return cleaned or None


class ListEntry(BaseModel):
    gene: str = Field(min_length=1)
    drugs: list[str] = Field(default_factory=list)  # CPIC file only
    condition: str | None = None  # ACMG file only
    when: str | None = None  # ACMG file only (e.g. "homozygous_alt")


class CuratedList(BaseModel):
    """One curated, versioned, cited list of genes."""

    name: str
    version: str
    citation: str
    url: str
    notes: str
    gene_count: int
    entries: list[ListEntry]

    @model_validator(mode="after")
    def _check(self) -> CuratedList:
        if not self.citation.strip():
            raise ValueError("citation is required")
        if not self.notes.strip():
            raise ValueError("notes is required")
        if self.gene_count != len(self.entries):
            raise ValueError(
                f"gene_count {self.gene_count} does not match "
                f"{len(self.entries)} entries"
            )
        genes = [entry.gene for entry in self.entries]
        for gene in genes:
            if normalise_gene(gene) != gene:
                raise ValueError(
                    f"{gene!r} is not stored normalised (expected "
                    f"{normalise_gene(gene)!r})"
                )
        if len(set(genes)) != len(genes):
            raise ValueError("duplicate gene in list")
        return self

    @property
    def gene_set(self) -> frozenset[str]:
        return frozenset(entry.gene for entry in self.entries)


def _load(path: Path) -> CuratedList:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return CuratedList.model_validate(raw)
    except Exception as exc:
        raise ActionabilityListError(f"{path.name}: {exc}") from exc


def load_cpic_level_a(directory: Path = LISTS_DIR) -> CuratedList:
    """CPIC Level A drug-gene pairs. Display and ranking only — see module docstring.

    Never feeds `PgxFinding.cpic_level_a_drugs` or `recommend._pgx_grade`.
    Issue #29 established that a Level A table must not be invented when
    PharmCAT's reporter JSON has no level field; this list only answers
    "does a Level A guideline exist for this gene at all", and only ever
    moves a row up the page.
    """
    return _load(directory / "cpic_level_a.yaml")


def load_acmg_sf(directory: Path = LISTS_DIR) -> CuratedList:
    """ACMG SF secondary-findings genes."""
    return _load(directory / "acmg_sf.yaml")


@functools.lru_cache(maxsize=1)
def _cpic_level_a_cached() -> CuratedList:
    return load_cpic_level_a()


@functools.lru_cache(maxsize=1)
def _acmg_sf_cached() -> CuratedList:
    return load_acmg_sf()


@functools.lru_cache(maxsize=1)
def carrier_genes() -> frozenset[str]:
    """Carrier genes, derived from the catalogue's `carrier_family` category.

    Deliberately not `categories.CLINICAL_GENE_CATEGORY`: that map's
    `category_for_clinical` *defaults* an unrecognised clinical gene to
    `CARRIER_FAMILY`, so anchoring here would make almost every clinical
    finding "actionable" — exactly the guessing this module forbids.
    """
    return frozenset(
        entry.gene.strip().upper()
        for entry in _validate_catalogue()
        if entry.category is CatalogueCategory.CARRIER_FAMILY and entry.gene
    )


def classify(
    category_value: str,
    gene: str | None,
    *,
    negative_tag: bool = False,
    zygosity: str | None = None,
) -> tuple[Actionability, str]:
    """(actionability, the list that matched). Empty source when nothing matched.

    `category_value` is the *string* value of `recommend.Category`, not the
    enum, so this module does not import `recommend` — `recommend` imports
    this module, and the dependency stays one-way.

    Rules, in order:

    0. A negative tag proxy (`negative_tag=True`) is an untested result, not a
       finding with an action attached — always NOT_ACTIONABLE.
    1. Data quality is always actionable ("re-test the sample" is a real
       action, and `recommend.CATEGORY_RANK` already puts data quality above
       every genuine finding for the same reason).
    2. Confirmatory testing and family/reproductive: always actionable, with
       source "measured pathogenic call". The category is decisive here, not
       the gene lists, because in production these two categories are emitted
       only by `recommend.from_clinical` for a *measured, non-artefact*
       pathogenic/likely-pathogenic call (imputed P/LP emits no confirmatory
       item, #30; artefacts emit the data-quality note instead), so the call
       itself — "get this confirmed in a real laboratory" — is the action.
       Withholding it because the gene is absent from every curated list hid
       the strongest evidence in the report behind items whose action is
       merely a conversation (issue #228). The category rule therefore runs
       before gene normalisation and every list lookup, and an on-list gene
       in these categories reports the measured-call source rather than an
       ACMG or carrier-list one — the lists never claim a card the finding
       earned on its own evidence.
    3. No gene, no action to look up — this is what keeps every polygenic
       recommendation (`from_prs` sets no gene) out of the top block.
    4. Pharmacogenomic -- including "current medications", which is a
       pharmacogenomic finding re-filed because a listed drug matched
       (`recommend.from_pgx`): actionable only if the gene is on the curated
       CPIC Level A list. Before issue #70 only the bare "pharmacogenomic"
       string was tested here, so matching a medication *demoted* a CPIC
       gene to not-actionable by dropping it through to the ACMG rules.
    5. Everything else: ACMG first, then the catalogue carrier list. ACMG
       wins when a gene is on both (e.g. BTD) because it is the stronger
       statement about what can be done. If an ACMG entry specifies `when`,
       zygosity must match it (HFE is the only entry using `when`, requiring
       homozygous_alt; missing or non-matching zygosity on a gated gene is
       not ACMG).
    """
    if negative_tag:
        return Actionability.NOT_ACTIONABLE, ""

    if category_value == "data quality":
        return Actionability.ACTIONABLE, "data quality"

    if category_value in ("confirmatory testing", "family and reproductive"):
        return Actionability.ACTIONABLE, "measured pathogenic call"

    normalised = normalise_gene(gene)
    if normalised is None:
        return Actionability.NOT_ACTIONABLE, ""

    if category_value in ("pharmacogenomic", "current medications"):
        cpic = _cpic_level_a_cached()
        if normalised in cpic.gene_set:
            return Actionability.ACTIONABLE, f"CPIC Level A ({cpic.version})"
        return Actionability.NOT_ACTIONABLE, ""

    acmg = _acmg_sf_cached()
    entry = next((e for e in acmg.entries if e.gene == normalised), None)
    if entry is not None and (not entry.when or zygosity == entry.when):
        return Actionability.ACTIONABLE, f"ACMG SF ({acmg.version})"
    if normalised in carrier_genes():
        return Actionability.ACTIONABLE, "catalogue carrier list"
    return Actionability.NOT_ACTIONABLE, ""


__all__ = [
    "LISTS_DIR",
    "Actionability",
    "ActionabilityListError",
    "CuratedList",
    "ListEntry",
    "carrier_genes",
    "classify",
    "load_acmg_sf",
    "load_cpic_level_a",
    "normalise_gene",
]

"""Load and validate the in-repo variant catalogue.

YAML lives beside this module so it ships with the package and is
diffable in PRs. `established` is unrepresentable here: that grade
means a practice guideline, and only CPIC-via-PharmCAT earns it.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..models import Category, LimitedEvidence, _screen_limited_text, validate_topics

CATALOGUE_DIR = Path(__file__).parent

ALLOWED_TIERS = frozenset({"supported", "preliminary", "curiosity"})
DIPLOID_KEYS = ("0/0", "0/1", "1/1")
HAPLOID_KEYS = ("0", "1")
HAPLOID_CHROMS = frozenset({"X", "Y", "MT", "M"})
PALINDROMIC_PAIRS = frozenset({("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")})


class Grch38(BaseModel):
    chrom: str
    pos: int = Field(gt=0)
    ref: str = Field(min_length=1)
    alt: str = Field(min_length=1)

    @field_validator("chrom", mode="before")
    @classmethod
    def _chrom_str(cls, value) -> str:
        return str(value)

    @property
    def is_palindromic(self) -> bool:
        return (
            len(self.ref) == 1
            and len(self.alt) == 1
            and (self.ref.upper(), self.alt.upper()) in PALINDROMIC_PAIRS
        )


class CatalogueEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    named: bool = False
    gene: str | None = None
    category: Category
    tier: str
    citation: str = Field(min_length=1)
    genotypes: dict[str, str]
    kind: str = "snp"
    grch38: Grch38 | None = None
    members: list[str] = Field(default_factory=list)
    notes: str | None = None
    function: str | None = None
    topics: list[str] = Field(default_factory=list)
    headline: str | None = None
    story: str | None = None
    noteworthy_genotypes: list[str] = Field(default_factory=list)
    for_you: dict[str, str] = Field(default_factory=dict)
    limited: LimitedEvidence | None = None

    @field_validator("topics")
    @classmethod
    def _topics(cls, value: list[str]) -> list[str]:
        return validate_topics(value)

    @field_validator("genotypes", "for_you", mode="before")
    @classmethod
    def _stringify_keys(cls, value):
        # YAML loads `0:` as int 0. Haploid maps must stay string-keyed.
        if isinstance(value, dict):
            return {str(k): v for k, v in value.items()}
        return value

    @model_validator(mode="after")
    def _check(self) -> CatalogueEntry:
        if self.tier not in ALLOWED_TIERS:
            raise ValueError(
                f"{self.id}: tier {self.tier!r} is not allowed. "
                "Catalogue ceiling is supported; established is CPIC-only."
            )
        if not self.citation.strip():
            raise ValueError(f"{self.id}: citation is required")
        if self.kind == "composite":
            if len(self.members) < 2:
                raise ValueError(f"{self.id}: composite needs at least two members")
            if "unresolved" not in self.genotypes:
                raise ValueError(f"{self.id}: composite needs an unresolved genotype")
            if not any(k != "unresolved" for k in self.genotypes):
                raise ValueError(
                    f"{self.id}: composite needs at least one resolved genotype"
                )
        else:
            if self.grch38 is None:
                raise ValueError(f"{self.id}: SNP entry needs grch38 coordinates")
            missing = [k for k in DIPLOID_KEYS if k not in self.genotypes]
            if missing:
                raise ValueError(f"{self.id}: missing genotype keys {missing}")
            chrom = self.grch38.chrom.removeprefix("chr").upper()
            if chrom in HAPLOID_CHROMS:
                missing_h = [k for k in HAPLOID_KEYS if k not in self.genotypes]
                if missing_h:
                    raise ValueError(
                        f"{self.id}: chr{chrom} entry needs haploid keys {missing_h}"
                    )
        unknown_nw = [k for k in self.noteworthy_genotypes if k not in self.genotypes]
        if unknown_nw:
            raise ValueError(
                f"{self.id}: noteworthy_genotypes {unknown_nw} are not genotype keys of this entry"
            )
        empty = [k for k, text in self.genotypes.items() if not str(text).strip()]
        if empty:
            raise ValueError(f"{self.id}: empty interpretation for {empty}")
        unknown_fy = [k for k in self.for_you if k not in self.genotypes]
        if unknown_fy:
            raise ValueError(
                f"{self.id}: for_you keys {unknown_fy} are not genotype keys of this entry"
            )
        empty_fy = [k for k, text in self.for_you.items() if not str(text).strip()]
        if empty_fy:
            raise ValueError(f"{self.id}: empty for_you for {empty_fy}")
        for key, text in self.for_you.items():
            _screen_limited_text(text, where=f"{self.id} for_you {key}")
        return self

    @property
    def is_composite(self) -> bool:
        return self.kind == "composite"

    @property
    def canonical_chrom(self) -> str:
        if self.grch38 is None:
            return ""
        bare = self.grch38.chrom.removeprefix("chr").upper()
        return "MT" if bare in {"M", "MT"} else bare


class CatalogueError(ValueError):
    """The on-disk catalogue failed schema validation."""


def _yaml_files(directory: Path = CATALOGUE_DIR) -> list[Path]:
    return sorted(p for p in directory.glob("*.yaml") if p.name != "__init__.py")


def load(directory: Path = CATALOGUE_DIR) -> list[CatalogueEntry]:
    """Load every YAML file. Raises CatalogueError on the first bad entry."""
    entries: list[CatalogueEntry] = []
    for path in _yaml_files(directory):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            continue
        if not isinstance(raw, list):
            raise CatalogueError(f"{path.name}: expected a list of entries")
        for i, item in enumerate(raw):
            try:
                entries.append(CatalogueEntry.model_validate(item))
            except Exception as exc:
                raise CatalogueError(f"{path.name}[{i}]: {exc}") from exc
    return entries


def palindromic_ids(entries: list[CatalogueEntry]) -> list[str]:
    """SNP entries whose REF/ALT is A/T or C/G — curator must check orientation."""
    return [e.id for e in entries if e.grch38 is not None and e.grch38.is_palindromic]


def validate(directory: Path = CATALOGUE_DIR) -> list[CatalogueEntry]:
    """Load and enforce catalogue-wide rules (unique ids, composite members exist)."""
    entries = load(directory)
    seen: dict[str, str] = {}
    for entry in entries:
        if entry.id in seen:
            raise CatalogueError(f"duplicate id {entry.id!r} in more than one file")
        seen[entry.id] = entry.id
    by_id = {e.id: e for e in entries}
    for entry in entries:
        if not entry.is_composite:
            continue
        missing = [m for m in entry.members if m not in by_id]
        if missing:
            raise CatalogueError(
                f"{entry.id}: composite members not in catalogue: {missing}"
            )
    return entries


__all__ = [
    "ALLOWED_TIERS",
    "CATALOGUE_DIR",
    "CatalogueEntry",
    "CatalogueError",
    "Grch38",
    "load",
    "palindromic_ids",
    "validate",
]

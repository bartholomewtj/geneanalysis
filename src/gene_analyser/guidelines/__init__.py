"""Curated Australian preventive screening guidelines keyed to age and sex at birth.

This module holds curated population-screening guidance keyed to age and sex,
transcribed by hand from Australian national screening programs, the 2023
Australian CVD risk guideline, and RACGP diabetes prevention guidance.

It writes no advice about the genome, fetches nothing over the network at
runtime, and changes no evidence grade.

The dependency runs one way: `recommend` imports this module, not the reverse.
That is why `grade` and `sex` are stored as validated plain strings here and
mapped to `EvidenceGrade` in `recommend`.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

LISTS_DIR = Path(__file__).parent

SEXES = frozenset({"any", "female", "male"})
GRADES = frozenset({"established", "supported"})
_DOSE = re.compile(r"\d+\s*(mg|mcg|g|ml|units?)\b", re.IGNORECASE)
_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class GuidelineListError(ValueError):
    """A curated guideline list failed schema validation."""


class GuidelineEntry(BaseModel):
    id: str = Field(min_length=1)
    program: str = Field(min_length=1)
    title: str = Field(min_length=1)
    interval: str = Field(min_length=1)
    age_min: int = Field(ge=0, le=120)
    age_max: int = Field(ge=0, le=120)
    sex: str
    grade: str
    action: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    citation: str = Field(min_length=1)
    caveats: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> GuidelineEntry:
        if not _ID_PATTERN.match(self.id):
            raise ValueError(f"{self.id}: invalid id format {self.id!r}")
        if self.age_min > self.age_max:
            raise ValueError(
                f"{self.id}: age_min {self.age_min} > age_max {self.age_max}"
            )
        if self.sex not in SEXES:
            raise ValueError(
                f"{self.id}: invalid sex {self.sex!r} (must be one of {sorted(SEXES)})"
            )
        if self.grade not in GRADES:
            raise ValueError(
                f"{self.id}: invalid grade {self.grade!r} (must be one of {sorted(GRADES)})"
            )
        if not self.caveats:
            raise ValueError(f"{self.id}: caveats cannot be empty")
        for i, c in enumerate(self.caveats):
            if not c.strip():
                raise ValueError(f"{self.id}: caveat {i} cannot be blank")
        # No scheme-prefixed URL anywhere in the prose
        for field_name, text in [
            ("action", self.action),
            ("rationale", self.rationale),
            ("citation", self.citation),
        ]:
            if "http://" in text or "https://" in text:
                raise ValueError(
                    f"{self.id}: {field_name} contains URL scheme (use bare host)"
                )
        for i, c in enumerate(self.caveats):
            if "http://" in c or "https://" in c:
                raise ValueError(
                    f"{self.id}: caveat {i} contains URL scheme (use bare host)"
                )
        # No dose in action or rationale
        for field_name, text in [
            ("action", self.action),
            ("rationale", self.rationale),
        ]:
            if _DOSE.search(text):
                raise ValueError(f"{self.id}: {field_name} contains dosage")
        return self


class GuidelineList(BaseModel):
    """One curated, versioned, cited list of guidelines."""

    name: str
    version: str
    citation: str
    url: str
    notes: str
    entry_count: int
    entries: list[GuidelineEntry]

    @model_validator(mode="after")
    def _check(self) -> GuidelineList:
        if not self.citation.strip():
            raise ValueError("citation is required")
        if not self.notes.strip():
            raise ValueError("notes is required")
        if self.entry_count != len(self.entries):
            raise ValueError(
                f"entry_count {self.entry_count} does not match "
                f"{len(self.entries)} entries"
            )
        ids = [entry.id for entry in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate id in list")
        return self


def _load(path: Path) -> GuidelineList:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return GuidelineList.model_validate(raw)
    except Exception as exc:
        raise GuidelineListError(f"{path.name}: {exc}") from exc


def load_au_screening(directory: Path = LISTS_DIR) -> GuidelineList:
    """Load and validate the Australian preventive screening guideline list."""
    return _load(directory / "au_screening.yaml")


@functools.lru_cache(maxsize=1)
def _au_screening_cached() -> GuidelineList:
    return load_au_screening()


def applies(entry: GuidelineEntry, age: int, sex: str | None) -> bool:
    """True when this entry's age band and sex key both match.

    `sex` is the raw string value of `Profile.sex_at_birth`, or None. An entry
    with `sex: any` matches regardless. A sex-specific entry matches only an
    exact "female"/"male" — never "intersex", "undisclosed" or None, which are
    handled as a not-assessed note by the caller rather than guessed at here.
    """
    if not (entry.age_min <= age <= entry.age_max):
        return False
    if entry.sex == "any":
        return True
    return sex in ("female", "male") and entry.sex == sex


def matching(age: int, sex: str | None) -> list[GuidelineEntry]:
    """Entries that apply, in file order."""
    gl = _au_screening_cached()
    return [entry for entry in gl.entries if applies(entry, age, sex)]


def sex_specific_programs() -> list[str]:
    """Program names of entries whose `sex` is not 'any'. Used by the caller to
    name what was skipped when the profile records no female/male sex."""
    gl = _au_screening_cached()
    seen: set[str] = set()
    out: list[str] = []
    for entry in gl.entries:
        if entry.sex != "any" and entry.program not in seen:
            seen.add(entry.program)
            out.append(entry.program)
    return out


__all__ = [
    "GRADES",
    "LISTS_DIR",
    "SEXES",
    "GuidelineEntry",
    "GuidelineList",
    "GuidelineListError",
    "applies",
    "load_au_screening",
    "matching",
    "sex_specific_programs",
]

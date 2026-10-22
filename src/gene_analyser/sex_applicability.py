"""Sex applicability for polygenic scores (issue #231).

A polygenic score for a sex-specific trait must not be ranked for the wrong
sex: a male sample would otherwise be shown "high confidence" percentiles for
ovarian cancer, and a female sample for prostate cancer. This module holds the
single, inspectable keyword table that decides which trait names are
sex-restricted, and resolves which sex applies to the sample.

The policy, in full:

- **The table below is the only source of truth.** A trait is classified
  solely by matching its own name against these keywords. Category mapping,
  PGS IDs, catalogue metadata and anything external are deliberately not
  consulted. A trait matching none of the keywords applies to everyone —
  including plain "Breast cancer", which is *not* sex-labelled and must stay
  shown for both sexes (breast cancer occurs in men too, and the PGS Catalog
  does not label unlabelled models).

- **Female-restricted keywords**: ovarian, endometrial, uterine, cervical,
  gestational, pregnancy, menopause, PCOS / polycystic ovary. Plus an
  explicit female breast rule: only a trait name that itself says the model
  is female (e.g. "Female breast cancer", "Breast cancer (female)") is
  restricted; unlabelled "Breast cancer" is not.

- **Male-restricted keywords**: prostate, testicular, male-pattern (also
  spelled "male pattern", as in male-pattern baldness).

- **Matching** is case-insensitive on whole words or phrases, so "Ovarian
  cancer" and "OVARIAN" match but "prostatectomy recovery time" would still
  match "prostate" (acceptable: the catalogue does not carry such traits, and
  a false *restriction* only ever withholds a score that is named, never
  silently).

- **Sample sex resolution order**:
  1. `profile.sex_at_birth`, when supplied. Only `female` and `male` are
     actionable; `intersex` and `undisclosed` resolve to unknown and
     deliberately do **not** fall through to genotype inference.
  2. Otherwise `provenance.inferred_sex` (a chip-based inference such as
     "Male"/"Female"), normalised case-insensitively.
  3. Anything absent or unrecognised is unknown.

- **Unknown sex withholds nothing.** A sex-restricted trait is shown when the
  sample's sex cannot be established, because filtering on a guess is worse
  than showing a score that may not apply. Wrong-sex withholding only ever
  fires on an explicit profile value or an inference.

- **Withholding is a reporting decision, not a data change.** Scores gated by
  this module stay in `prs.json` unchanged and appear in the report's
  "Scores withheld" table with reason
  `not applicable to the sample's sex (trait: female-only)` (or `male-only`).
"""

from __future__ import annotations

import re

SampleSex = str  # "female" or "male"; None means unknown.
"""Resolved sample sex used for PRS applicability. A plain str alias rather
than a Literal so callers can pass enum values (`SexAtBirth.FEMALE`) and raw
provenance strings through one normalisation path."""

# Word/phrase patterns, matched case-insensitively against the trait name.
# Ordered and named so the policy stays a table, not an accident.
FEMALE_KEYWORDS: tuple[str, ...] = (
    r"ovarian",
    r"endometrial",
    r"uterine",
    r"cervical",
    r"gestational",
    r"pregnancy",
    r"menopause",
    r"polycystic\s+ovary",
    r"\bPCOS\b",
)
MALE_KEYWORDS: tuple[str, ...] = (
    r"prostate",
    r"testicular",
    r"male[- ]pattern",
)

# The explicit female breast rule: the trait name itself must label the model
# female. Plain "Breast cancer" is deliberately unrestricted.
FEMALE_BREAST_PATTERN = re.compile(
    r"\bfemale\s+breast\b|\bbreast\b[^\n;)]*\(\s*female\s*\)", re.IGNORECASE
)

_COMPILED_FEMALE = tuple(re.compile(p, re.IGNORECASE) for p in FEMALE_KEYWORDS)
_COMPILED_MALE = tuple(re.compile(p, re.IGNORECASE) for p in MALE_KEYWORDS)

FEMALE_WITHHOLD_REASON = "not applicable to the sample's sex (trait: female-only)"
MALE_WITHHOLD_REASON = "not applicable to the sample's sex (trait: male-only)"


def resolve_sample_sex(
    profile_sex: str | None, inferred_sex: str | None
) -> SampleSex | None:
    """Resolve the effective sample sex, or None when it cannot be known.

    Profile sex wins when it names female or male. An explicit `intersex` or
    `undisclosed` profile value returns None rather than falling through to
    the chip inference -- the person told us, and overriding them with a
    genotype guess is exactly the failure this gate must not commit.
    """
    if profile_sex:
        value = str(profile_sex).strip().casefold()
        if value in ("female", "male"):
            return value
        return None
    if inferred_sex:
        value = inferred_sex.strip().casefold()
        if value in ("female", "male"):
            return value
    return None


def trait_required_sex(trait: str | None) -> SampleSex | None:
    """Which sex a trait name restricts to, or None when unrestricted."""
    if not trait or not trait.strip():
        return None
    if FEMALE_BREAST_PATTERN.search(trait):
        return "female"
    for pattern in _COMPILED_MALE:
        if pattern.search(trait):
            return "male"
    for pattern in _COMPILED_FEMALE:
        if pattern.search(trait):
            return "female"
    return None


def applies_to_sample(trait: str | None, sample_sex: SampleSex | None) -> bool:
    """Whether a trait applies to the sample.

    Unknown sample sex or an unrestricted trait always applies, so unknown sex
    withholds nothing.
    """
    required = trait_required_sex(trait)
    if required is None or sample_sex is None:
        return True
    return required == sample_sex


def sex_withhold_reason(trait: str | None) -> str:
    """The exact 'Scores withheld' reason for a trait that does not apply."""
    required = trait_required_sex(trait)
    if required == "male":
        return MALE_WITHHOLD_REASON
    return FEMALE_WITHHOLD_REASON


__all__ = [
    "FEMALE_BREAST_PATTERN",
    "FEMALE_KEYWORDS",
    "FEMALE_WITHHOLD_REASON",
    "MALE_KEYWORDS",
    "MALE_WITHHOLD_REASON",
    "SampleSex",
    "applies_to_sample",
    "resolve_sample_sex",
    "sex_withhold_reason",
    "trait_required_sex",
]

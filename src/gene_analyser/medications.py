"""Match a person's free-text medication list against drug names PharmCAT/CPIC
print, so a pharmacogenomic finding can be ranked against what they actually
take.

This is string matching, not a drug ontology. It handles the shapes an
Australian prescription or repeat list is actually written in -- a dose and
form suffix, a salt, a combination product -- and a short curated table of
Australian Approved Names that differ from the USAN/INN spelling PharmCAT and
CPIC use. It deliberately does not map brand names: getting that wrong (a
false match) is worse than the honest "not matched" outcome, and every
unmatched medication is still reported rather than silently dropped (see
`recommend.from_profile`).

Stdlib only, and importable without pysam, jinja or pydantic-settings:
`recommend.py` imports this and is deliberately thin.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

# Splitting a combination product into candidate ingredient names. Australian
# prescriptions write combinations as "sulfamethoxazole + trimethoprim" or
# "amoxicillin/clavulanic acid". Applied *before* normalising, because the
# separator characters themselves do not survive `normalise`.
SEPARATORS = ("+", "/", " with ", " and ", ",", ";", "&")

# Dose, form, route, frequency and salt/ester tokens. Digit-only tokens are
# also treated as noise (handled separately in `candidates`).
NOISE_TOKENS = frozenset(
    {
        # strength
        "mg",
        "mcg",
        "ug",
        "g",
        "ml",
        "iu",
        "units",
        "unit",
        # form
        "tab",
        "tabs",
        "tablet",
        "tablets",
        "cap",
        "caps",
        "capsule",
        "capsules",
        "patch",
        "patches",
        "inj",
        "injection",
        "solution",
        "syrup",
        "cream",
        "sr",
        "cr",
        "xr",
        "er",
        "mr",
        "modified",
        "controlled",
        "sustained",
        "release",
        "oral",
        "po",
        "im",
        "iv",
        "subcut",
        "topical",
        # frequency
        "daily",
        "nocte",
        "mane",
        "bd",
        "tds",
        "qid",
        "prn",
        "weekly",
        "once",
        "twice",
        "three",
        "times",
        "day",
        "night",
        "morning",
        # salts and esters
        "sodium",
        "potassium",
        "calcium",
        "magnesium",
        "hydrochloride",
        "hcl",
        "sulfate",
        "sulphate",
        "bisulfate",
        "hydrobromide",
        "maleate",
        "tartrate",
        "besylate",
        "mesylate",
        "succinate",
        "citrate",
        "phosphate",
        "acetate",
        "fumarate",
        "oxalate",
        "carbonate",
        "chloride",
        "nitrate",
        "valerate",
    }
)

# Australian Approved Name -> the name PharmCAT/CPIC prints.
#
# This is a spelling table, not a drug ontology and not a brand-name index.
# It exists because an Australian prescription says "sodium valproate" and
# CPIC says "valproic acid", and refusing to match those two would make the
# feature useless here. It is deliberately short: every entry is a pair of
# names for one substance, never a class, never a brand, never a therapeutic
# equivalence. If a drug is missing, the honest outcome is the
# unmatched-medication item in `recommend.from_profile` -- not a guess.
AU_SYNONYMS: dict[str, str] = {
    "amfetamine": "amphetamine",
    "dexamfetamine": "amphetamine",
    "ciclosporin": "cyclosporine",
    "cyclosporin": "cyclosporine",
    "dosulepin": "dothiepin",
    "frusemide": "furosemide",
    "glibenclamide": "glyburide",
    "lignocaine": "lidocaine",
    "methylthioninium": "methylene blue",
    "methylthioninium chloride": "methylene blue",
    "phenobarbitone": "phenobarbital",
    "rifampicin": "rifampin",
    "sodium valproate": "valproic acid",
    "sulphamethoxazole": "sulfamethoxazole",
    "tioguanine": "thioguanine",
    "valproate": "valproic acid",
}

# Reverse mapping for Australian display names (PharmCAT USAN -> Australian Approved Name).
# Built once at import. Extra display pairs (paracetamol, adrenaline, etc.) are display-only
# and deliberately NOT inserted into AU_SYNONYMS.
_AU_DISPLAY_MAP: dict[str, str] = {}
for _au, _pharmcat in AU_SYNONYMS.items():
    _key = _pharmcat.casefold()
    if _key not in _AU_DISPLAY_MAP:
        _AU_DISPLAY_MAP[_key] = _au

_AU_DISPLAY_EXTRAS: dict[str, str] = {
    "acetaminophen": "paracetamol",
    "epinephrine": "adrenaline",
    "lidocaine": "lignocaine",
    "meclizine": "meclozine",
}
_AU_DISPLAY_MAP.update({k.casefold(): v for k, v in _AU_DISPLAY_EXTRAS.items()})

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SEPARATOR_PATTERN = re.compile(
    "|".join(re.escape(sep) for sep in SEPARATORS), re.IGNORECASE
)
_SEPARATOR_SPLIT_PATTERN = re.compile(
    f"({'|'.join(re.escape(sep) for sep in SEPARATORS)})", re.IGNORECASE
)


def _display_au_single(token: str) -> str:
    raw = token.strip()
    if not raw:
        return token
    cf = raw.casefold()
    if cf in _AU_DISPLAY_MAP:
        au = _AU_DISPLAY_MAP[cf]
        if au.casefold() == cf:
            return token
        l_ws = token[: len(token) - len(token.lstrip())]
        r_ws = token[len(token.rstrip()) :]
        return f"{l_ws}{au} ({raw}){r_ws}"
    return token


def display_au(name: str) -> str:
    """Format a drug name for Australian display (AAN name, with USAN/INN in parens if differing)."""
    if not name or not name.strip():
        return name
    stripped = name.strip()
    cf = stripped.casefold()
    if cf in _AU_DISPLAY_MAP:
        au = _AU_DISPLAY_MAP[cf]
        if au.casefold() == cf:
            return name
        return f"{au} ({stripped})"

    parts = _SEPARATOR_SPLIT_PATTERN.split(name)
    if len(parts) > 1:
        return "".join(_display_au_single(p) for p in parts)

    return name


def normalise(text: str) -> str:
    """Casefold, replace non-alphanumeric characters with spaces, collapse
    whitespace.

    Turns 'alfa-2b' into 'alfa 2b' and 'sulfamethoxazole/trimethoprim' into
    two words separated by a space -- everything downstream tokenises on
    whitespace.
    """
    if not text:
        return ""
    # `_NON_ALNUM` already collapses runs of non-alphanumeric characters
    # (including whitespace) into a single space, so `.strip()` on the ends
    # is the only cleanup left to do.
    return _NON_ALNUM.sub(" ", text.casefold()).strip()


def ingredients(entry: str) -> list[str]:
    """Split one medication line into candidate ingredient names.

    Returns the whole entry as well as each split part, so a genuinely
    hyphenated single drug name (e.g. 'peginterferon alfa-2b') is not lost by
    a separator that only coincidentally appears inside it.
    """
    parts = [p.strip() for p in _SEPARATOR_PATTERN.split(entry) if p.strip()]
    out = [entry] + parts
    # Dedupe while preserving order.
    seen: set[str] = set()
    result = []
    for item in out:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _strip_noise(tokens: list[str]) -> list[str]:
    stripped = [t for t in tokens if t not in NOISE_TOKENS and not t.isdigit()]
    return stripped


def _apply_synonyms(normalised: str) -> set[str]:
    """Map a normalised string, and each of its tokens, through AU_SYNONYMS."""
    out: set[str] = set()
    if normalised in AU_SYNONYMS:
        out.add(AU_SYNONYMS[normalised])
    tokens = normalised.split()
    mapped_tokens = [AU_SYNONYMS.get(t, t) for t in tokens]
    if mapped_tokens != tokens:
        out.add(" ".join(mapped_tokens))
    return out


def candidates(entry: str) -> set[str]:
    """Every normalised form of one medication line worth matching on.

    Salt stripping must not be destructive: 'sodium valproate' should strip
    to 'valproate' (right), but stripping tokens from 'magnesium' alone would
    leave nothing. So this builds a set of candidate keys per ingredient
    rather than a single canonical string -- the fully normalised form, and
    the noise-stripped form when stripping leaves at least one token -- and
    maps each candidate through the AU synonym table as well.
    """
    out: set[str] = set()
    for part in ingredients(entry):
        normalised = normalise(part)
        if not normalised:
            continue
        out.add(normalised)
        out |= _apply_synonyms(normalised)

        tokens = normalised.split()
        stripped_tokens = _strip_noise(tokens)
        if stripped_tokens and stripped_tokens != tokens:
            stripped = " ".join(stripped_tokens)
            out.add(stripped)
            out |= _apply_synonyms(stripped)

    return out


class DrugMatch(NamedTuple):
    medication: str  # exactly as the user wrote it
    drug: str  # exactly as PharmCAT/CPIC printed it


def _token_subsequence(needle: list[str], haystack: list[str]) -> bool:
    """True when `needle` appears as a contiguous run inside `haystack`."""
    if not needle or len(needle) > len(haystack):
        return False
    n = len(needle)
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def _drug_matches_candidate(drug_normalised: str, candidate: str) -> bool:
    """Token-subsequence match, never a raw substring match.

    A raw substring test on short names produces nonsense pairs (e.g.
    'nortriptyline' contains no token of 'amitriptyline', but a substring
    test on other short names would still misfire). The drug's token
    sequence must appear contiguously inside the candidate's tokens, or the
    candidate's inside the drug's -- so a multi-word drug name like
    'peginterferon alfa-2b' still matches whole.
    """
    drug_tokens = drug_normalised.split()
    candidate_tokens = candidate.split()
    if not drug_tokens or not candidate_tokens:
        return False
    return _token_subsequence(drug_tokens, candidate_tokens) or _token_subsequence(
        candidate_tokens, drug_tokens
    )


def match(medications: Sequence[str], drugs: Iterable[str]) -> list[DrugMatch]:
    """Every (medication, drug) pair that matches by normalised name.

    A drug matches a medication when the drug's normalised token sequence is
    a contiguous subsequence of one of the medication's candidate token
    sequences (or vice versa, for a single-token drug name). Deduped, and
    ordered by the order the medications were listed in.
    """
    drug_list = list(drugs)
    drug_normalised = {drug: normalise(drug) for drug in drug_list}

    out: list[DrugMatch] = []
    seen: set[tuple[str, str]] = set()
    for medication in medications:
        med_candidates = candidates(medication)
        if not med_candidates:
            continue
        for drug in drug_list:
            dn = drug_normalised[drug]
            if not dn:
                continue
            if any(_drug_matches_candidate(dn, c) for c in med_candidates):
                key = (medication, drug)
                if key not in seen:
                    seen.add(key)
                    out.append(DrugMatch(medication=medication, drug=drug))
    return out


def unmatched(medications: Sequence[str], drugs: Iterable[str]) -> list[str]:
    """Medication entries no drug in `drugs` matched, in the order given."""
    matched_medications = {m.medication for m in match(medications, drugs)}
    return [m for m in medications if m not in matched_medications]


__all__ = [
    "AU_SYNONYMS",
    "DrugMatch",
    "NOISE_TOKENS",
    "SEPARATORS",
    "candidates",
    "display_au",
    "ingredients",
    "match",
    "normalise",
    "unmatched",
]

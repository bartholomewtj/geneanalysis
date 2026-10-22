"""Align sample genotypes to a reference panel's allele representation.

This is the highest-risk step in the whole pipeline. Consumer arrays report
genotypes without recording which DNA strand was assayed, so the same variant
can appear as A/G in the sample and T/C in the panel. Imputation software
matches on allele identity, so an unresolved strand flip does not error — it
silently drops or miscodes the site, and the resulting imputed genome looks
plausible while being wrong.

Four relationships between a sample site and its panel site are resolvable:

  match     sample REF/ALT == panel REF/ALT                  -> keep as-is
  swap      sample REF/ALT == panel ALT/REF                  -> invert dosage
  flip      complement(sample REF/ALT) == panel REF/ALT      -> relabel alleles
  flip+swap complement(sample REF/ALT) == panel ALT/REF      -> both

Anything else is genuinely ambiguous and is dropped rather than guessed at.

Palindromic (strand-ambiguous) A/T and C/G sites cannot be resolved by allele
identity at all: a flip maps the pair onto itself. Resolving them needs allele
frequency comparison, which is unreliable for a single sample, so they are
kept only on exact match and never flipped.

**Homozygous-reference sites are a separate case.** `ingest` writes a call where
both alleles read as reference with `ALT='.'`, which is an observation, not a
gap — it says this person carries two copies of the reference base, and that
constrains haplotype matching exactly as a het or hom-alt call does. On a real
677K array these are 52% of all rows, so treating them as unusable throws away
half the evidence before imputation starts. `resolve_homref` handles them.

They are also *harder* to resolve, not easier. With only one observed allele
there is no pair to compare, so a palindromic **panel** site is ambiguous even
when the observed base equals the panel REF exactly: the same base is consistent
with panel REF read forward and panel ALT read reverse, leaving 0/0 and 1/1
equally supported. Such sites are refused outright, where the polymorphic path
would have kept an exact match.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")

# Genotype recoding for the swap case: REF and ALT exchange roles.
_SWAP_GT = {
    "0/0": "1/1",
    "0/1": "0/1",
    "1/0": "0/1",
    "1/1": "0/0",
    "0|0": "1|1",
    "0|1": "1|0",
    "1|0": "0|1",
    "1|1": "0|0",
    "./.": "./.",
    ".": ".",
}


def complement(allele: str) -> str:
    return allele.translate(_COMPLEMENT)


def is_palindromic(ref: str, alt: str) -> bool:
    """True for A/T and C/G sites, where strand cannot be inferred from alleles."""
    return complement(ref) == alt


class Resolution(str):
    """Marker strings for how a site was reconciled with the panel."""

    MATCH = "match"
    SWAP = "swap"
    FLIP = "flip"
    FLIP_SWAP = "flip_swap"


@dataclass
class ConformStats:
    """Per-chromosome accounting, surfaced so a bad run is visible not silent."""

    chrom: str
    total: int = 0
    match: int = 0
    swap: int = 0
    flip: int = 0
    flip_swap: int = 0
    dropped_not_in_panel: int = 0
    dropped_allele_mismatch: int = 0
    dropped_palindromic: int = 0
    dropped_multiallelic: int = 0
    dropped_no_call: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def kept(self) -> int:
        return self.match + self.swap + self.flip + self.flip_swap

    @property
    def dropped(self) -> int:
        return (
            self.dropped_not_in_panel
            + self.dropped_allele_mismatch
            + self.dropped_palindromic
            + self.dropped_multiallelic
            + self.dropped_no_call
        )

    @property
    def flip_rate(self) -> float:
        """Fraction of kept sites needing a strand flip.

        Expected to be near 0 (vendor already on the forward strand) or near 1
        (whole file on the reverse strand). A value in between suggests the file
        mixes strands or is not the assembly we think it is.
        """
        return (self.flip + self.flip_swap) / self.kept if self.kept else 0.0

    @property
    def keep_rate(self) -> float:
        return self.kept / self.total if self.total else 0.0


def resolve_alleles(
    sample_ref: str,
    sample_alt: str,
    panel_ref: str,
    panel_alt: str,
) -> str | None:
    """Return how to reconcile a sample site with its panel site, or None if unresolvable.

    Exact match is tested before any flip so palindromic sites resolve correctly
    when they already agree with the panel.
    """
    s_ref, s_alt = sample_ref.upper(), sample_alt.upper()
    p_ref, p_alt = panel_ref.upper(), panel_alt.upper()

    if (s_ref, s_alt) == (p_ref, p_alt):
        return Resolution.MATCH
    if (s_ref, s_alt) == (p_alt, p_ref):
        return Resolution.SWAP

    # Never infer a flip for a strand-ambiguous site: complementing A/T or C/G
    # yields the same pair, so a "successful" flip match carries no information.
    if is_palindromic(s_ref, s_alt):
        return None

    c_ref, c_alt = complement(s_ref), complement(s_alt)
    if (c_ref, c_alt) == (p_ref, p_alt):
        return Resolution.FLIP
    if (c_ref, c_alt) == (p_alt, p_ref):
        return Resolution.FLIP_SWAP
    return None


def resolve_homref(
    sample_ref: str, panel_ref: str, panel_alt: str
) -> str | None:
    """Reconcile an assayed homozygous-reference site with its panel site.

    The sample carries two copies of `sample_ref`. Which panel allele that base
    corresponds to decides the panel-relative genotype, and the four outcomes
    reuse the same vocabulary as `resolve_alleles` so `apply_resolution` recodes
    them unchanged: MATCH and FLIP mean the base is the panel REF (0/0), SWAP and
    FLIP_SWAP mean it is the panel ALT (1/1).

    Returns None for a palindromic panel site, where one observed base cannot
    distinguish 0/0 from 1/1 — see the module docstring. Note this tests the
    *panel's* alleles: the sample has no pair to test.

    That refusal is the only way an ACGT SNV fails here, which bounds the risk
    of restoring these sites. Every non-palindromic pair holds one base from
    {A,T} and one from {C,G}, and a base plus its complement spans exactly one
    of those pairs, so one of the four resolutions always applies. Only a
    non-ACGT ambiguity code reaches the final `return None`.
    """
    s = sample_ref.upper()
    p_ref, p_alt = panel_ref.upper(), panel_alt.upper()

    if is_palindromic(p_ref, p_alt):
        return None

    if s == p_ref:
        return Resolution.MATCH
    if s == p_alt:
        return Resolution.SWAP

    # A non-palindromic panel site cannot have the complement match both alleles,
    # so these two branches stay mutually exclusive with the two above.
    c = complement(s)
    if c == p_ref:
        return Resolution.FLIP
    if c == p_alt:
        return Resolution.FLIP_SWAP
    return None


def apply_resolution(
    genotype: str, resolution: str, panel_ref: str, panel_alt: str
) -> tuple[str, str, str]:
    """Return (ref, alt, genotype) recoded into the panel's representation.

    Alleles are always taken from the panel, so output is consistent by
    construction. Only the genotype needs adjusting, and only when REF and ALT
    exchanged roles.
    """
    if resolution in (Resolution.SWAP, Resolution.FLIP_SWAP):
        genotype = _SWAP_GT.get(genotype, "./.")
    return panel_ref, panel_alt, genotype


def check_stats(stats: ConformStats, *, min_keep_rate: float = 0.5) -> list[str]:
    """Return human-readable warnings for a suspicious conformance result.

    Called per chromosome so a systematic problem is reported before hours of
    imputation compute are spent on unusable input.
    """
    warnings: list[str] = []
    if stats.total == 0:
        return [f"chr{stats.chrom}: no sample sites found"]

    if stats.keep_rate < min_keep_rate:
        warnings.append(
            f"chr{stats.chrom}: only {stats.keep_rate:.1%} of {stats.total} sites "
            f"conformed to the panel (expected >{min_keep_rate:.0%}). Check that the "
            f"sample and panel are the same assembly."
        )
    if 0.05 < stats.flip_rate < 0.95:
        warnings.append(
            f"chr{stats.chrom}: {stats.flip_rate:.1%} of conformed sites needed a "
            "strand flip. A mixed flip rate suggests inconsistent strand "
            "conventions; near 0% or near 100% would be expected."
        )
    if stats.dropped_allele_mismatch > stats.kept:
        warnings.append(
            f"chr{stats.chrom}: more sites mismatched on alleles "
            f"({stats.dropped_allele_mismatch}) than conformed ({stats.kept}); the "
            "sample is probably on a different assembly than the panel."
        )
    return warnings

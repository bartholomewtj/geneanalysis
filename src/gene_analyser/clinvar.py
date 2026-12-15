"""Stage 4 — report clinically significant variants the sample actually carries.

Two rules shape this module, and both exist because getting them wrong is the
characteristic failure of consumer DNA report tools:

1. **Genotype awareness.** A variant is only reported when the sample carries the
   pathogenic allele. Matching on position alone tells a homozygous-reference
   person they "have" a pathogenic variant, which is both wrong and alarming.

2. **Evidence separation.** Measured and imputed calls are reported in separate
   tiers. An imputed pathogenic call is a statistical inference about a rare
   variant — precisely the regime where imputation is least reliable — so it is
   never presented with the same weight as an observed one.
"""

from __future__ import annotations

import gzip
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, NamedTuple

import pysam

from . import inheritance
from .config import Settings, require_file
from .gnomad import GnomadAF, GnomadMT, MitochondrialFrequency, PopulationFrequency
from .models import ClinicalFinding, GenotypeOrigin
from .vcfio import info_float, info_get, info_str

logger = logging.getLogger(__name__)

# ClinVar's review status strings mapped to the star ratings it displays.
# Stars encode how much independent review a classification received, which
# matters more than the classification itself: a 0-star "Pathogenic" from one
# submitter is far weaker evidence than a 3-star expert-panel call.
LIMITED_REVIEW_STARS = 1

REVIEW_STARS: dict[str, int] = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_conflicting_classifications": 1,
    "criteria_provided,_conflicting_interpretations": 1,
    "criteria_provided,_single_submitter": 1,
    "no_assertion_criteria_provided": 0,
    "no_classification_provided": 0,
    "no_classification_for_the_single_variant": 0,
    "no_interpretation_for_the_single_variant": 0,
}

# Only these classifications are actionable enough to surface. Variants of
# uncertain significance are deliberately excluded: they are the most numerous
# category and carry no interpretable meaning for an individual.
#
# These are single *components* of ClinVar's primary classification, not whole
# classification strings. A primary classification can aggregate several
# components with "/" when submitters disagree about which of two adjacent
# levels applies -- "Pathogenic/Likely_pathogenic",
# "Pathogenic/Pathogenic,_low_penetrance",
# "Likely_pathogenic/Likely_risk_allele" -- and ClinVar never mixes a benign
# component with a pathogenic one, so any pathogenic component makes the whole
# call actionable. Matching whole strings instead is what caused issue #48 and
# then issue #9: listing "Pathogenic/Likely_pathogenic" fixed one form and
# left every other aggregate to be discovered one real dropped finding at a
# time.
PATHOGENIC_SIGNIFICANCE = frozenset(
    {
        "Pathogenic",
        "Likely_pathogenic",
    }
)


def review_status_to_stars(review_status: str | None) -> int:
    if not review_status:
        return 0
    return REVIEW_STARS.get(review_status.strip(), 0)


def is_pathogenic(clnsig: str | None) -> bool:
    """True when a ClinVar significance string denotes (likely) pathogenic.

    Three separators are peeled off, in this order, and each one means
    something different:

    "," — CLNSIG is Number=. so pysam hands back a tuple that `vcfio.info_str`
    rejoins with commas. The split is not purely a list split: ClinVar's own
    term "Pathogenic, low penetrance" carries an internal comma, so
    "Pathogenic/Pathogenic,_low_penetrance" arrives as two pieces. Splitting
    here is still right — the leading piece keeps the verdict and the trailing
    "_low_penetrance" is a modifier we would ignore anyway.

    "|" — modifier tags appended after the verdict (|risk_factor, |association,
    |drug_response, |protective, |other). They qualify a verdict rather than
    replace it, so only the segment before the first "|" is read (issue #48).

    "/" — an aggregate primary classification, used when submitters disagree
    between two adjacent levels. Any pathogenic component is enough, because
    ClinVar never aggregates across the benign/pathogenic divide (issue #9).

    Components are compared against an explicit allowlist rather than substring
    matched, because "Likely_benign" contains "benign" while
    `Conflicting_classifications_of_pathogenicity` contains "pathogenic" —
    substring logic inverts the meaning of both.
    """
    if not clnsig:
        return False
    for value in clnsig.split(","):
        primary = value.strip().split("|", 1)[0]
        for component in primary.split("/"):
            if component.strip() in PATHOGENIC_SIGNIFICANCE:
                return True
    return False


def vcf_file_date(path: Path) -> str | None:
    """Return ##fileDate from a VCF header, or None.

    Reads only header lines. Does not fetch anything: the point of recording
    the date is that annotate uses the cached ClinVar file, not a live download.
    YYYYMMDD is normalized to YYYY-MM-DD so two reports compare as dates.
    """
    if not path.exists():
        return None
    opener = gzip.open if path.name.endswith(".gz") else open
    try:
        with opener(path, "rt") as fh:  # type: ignore[operator]
            for line in fh:
                if not line.startswith("##"):
                    break
                if line.startswith("##fileDate="):
                    raw = line[len("##fileDate=") :].strip()
                    if len(raw) == 8 and raw.isdigit():
                        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
                    return raw or None
    except OSError:
        return None
    return None


def _parse_conditions(clndn: str | None) -> list[str]:
    """Split ClinVar's disease-name field, dropping its placeholder values."""
    if not clndn:
        return []
    placeholders = {"not_provided", "not_specified", "See_cases", ""}
    seen: list[str] = []
    for raw in clndn.replace("|", ",").split(","):
        name = raw.strip()
        if name and name not in placeholders and name not in seen:
            seen.append(name.replace("_", " "))
    return seen


# Population allele-frequency fields carried by the ClinVar VCF, most complete
# first. These are legacy, sparsely populated annotations: there is no gnomAD
# field at all, ESP covers exomes only, and 1000 Genomes cannot resolve
# frequencies below roughly 2e-4. A record with none of them has an *unknown*
# frequency, not a tiny one (issue #59).
#
# Issue #4 adds a fourth, much better source: a local gnomAD v4.1 exomes table
# (`gnomad.GnomadAF`), consulted separately in `annotate` and combined with
# these three by `_best_frequency`. These three legacy fields carry none of
# these variants for 93.9% of pathogenic/likely-pathogenic ClinVar records, so
# most of the real signal now comes from gnomAD when a table is installed —
# but the table is optional, and these fields still stand alone when it isn't.
AF_FIELDS = ("AF_EXAC", "AF_TGP", "AF_ESP")

# Below this allele frequency, a homozygote is implausible enough that a
# genotyping error is the better explanation. Under Hardy-Weinberg the expected
# homozygote frequency is af^2, so 1e-3 corresponds to roughly one person in a
# million — against an array's per-call error rate of about 1 in 10,000. At
# these frequencies the errors outnumber the true homozygotes by orders of
# magnitude, which is the whole point.
MIN_PLAUSIBLE_HOMOZYGOTE_AF = 1e-3

# The homozygote *rate* the check considers plausible — how often a variant is
# actually carried in two copies, rather than how often its allele appears.
# Used when gnomAD counted homozygotes directly and the frequency does not have
# to be turned into a prediction about them (issue #21).
#
# Derived from MIN_PLAUSIBLE_HOMOZYGOTE_AF rather than written down separately,
# because two literals meant to agree eventually do not: issue #25 was a
# confidence cap hardcoded at 0.5 mirroring a gate that defaulted to 0.8, and
# nothing surfaced the disagreement until someone loosened the gate. Loosening
# the frequency floor must loosen this in step.
#
# The Hardy-Weinberg squaring happens once, here, to translate an
# allele-frequency floor into the homozygote-rate floor it always implied. It
# is deliberately not applied to any individual variant — that inference is
# what `_decisive_homozygote_rate` exists to replace.
MIN_PLAUSIBLE_HOMOZYGOTE_RATE = MIN_PLAUSIBLE_HOMOZYGOTE_AF**2

# Below this allele frequency, a hemizygous call (a single copy — a male's X,
# or Y, or mitochondrial DNA) is implausible enough that a genotyping error is
# the better explanation. This is deliberately NOT af^2: with one copy the
# expected carrier rate is af itself, not af^2 — Hardy-Weinberg's squaring
# assumes two independently-inherited copies, which a single-copy chromosome
# does not have. The floor sits ten times below an array's ~1e-4 per-call error
# rate, the point where error clearly dominates rather than a true call. An
# unrecorded frequency still gets flagged: ExAC/1000G/ESP together resolve down
# to roughly this level, so absence from all three is real evidence of rarity,
# not just a database gap (issue #58).
MIN_PLAUSIBLE_HEMIZYGOTE_AF = 1e-5

# Below this many surveyed genomes, "gnomAD never saw this homoplasmic" says
# nothing (issue #244). gnomAD v3.1 mtDNA is 56,434 people; half of that is
# the floor so a truncated or hand-built file cannot reach it.
#
# Two arithmetic facts that shape the branches, and that a future reader
# will otherwise "simplify" wrong:
#
# 1. AN maxes out near 56,434 (people, not chromosomes — MT is single-copy).
#    The smallest non-zero AF_hom a real file can carry is 1/56,434 = 1.8e-5,
#    which is *above* MIN_PLAUSIBLE_HEMIZYGOTE_AF (1e-5). So the "recorded
#    frequency below the floor" branch cannot fire against today's gnomAD MT
#    release. Keep it anyway: it is the rule the check means, it is what a
#    larger future survey would exercise, and the tests pin it with a fixture.
#    The zero-observation branch is the one that does the work in practice.
#
# 2. The zero branch is justified by consistency, not by the rule of three.
#    Rule of three at 56,434 bounds an unobserved variant at 3/56,434 = 5.3e-5,
#    about 5x above the floor — so this is deliberately *not* the same
#    standard as `_decisive_homozygote_rate`, which refuses to act on
#    `nhomalt == 0`. What makes it defensible: the `hemizygous` branch already
#    flags a call whose frequency is merely *unrecorded* (#58, left alone by
#    #59), and "surveyed in 56,434 genomes and never seen homoplasmic" is
#    strictly stronger evidence than "unrecorded". This is bringing MT up to
#    the standard single-copy calls already get, not inventing a stricter one.
#
# AF_hom == 0.0 from a survey below this floor must return None, not fall
# through into the `af_hom < MIN_PLAUSIBLE_HEMIZYGOTE_AF` comparison (0.0 <
# 1e-5 is true and would fire on a truncated or hand-built file).
MIN_DECISIVE_MT_AN = 30_000


def _population_af(record) -> float | None:
    """Highest recorded population allele frequency, or None if unrecorded.

    None means no AF field is present on this ClinVar record at all — the
    frequency is unknown, not zero and not necessarily tiny (issue #59). An
    explicit 0.0 is a different thing: a survey looked and recorded none,
    which the plausibility check may legitimately act on.
    """
    values = [
        value for field in AF_FIELDS if (value := info_float(record, field)) is not None
    ]
    return max(values) if values else None


def _best_frequency(
    clinvar_af: float | None,
    gnomad: PopulationFrequency | None,
    mt: MitochondrialFrequency | None = None,
) -> tuple[float | None, str | None]:
    """Pick the frequency to judge by, and name where it came from.

    Takes the maximum across sources, which is the conservative direction: the
    check fires on a *low* frequency, so a disagreement resolves toward
    reporting the finding rather than suppressing it. gnomAD is the better
    survey by a wide margin, but if a legacy field claims a higher frequency
    the likelier explanation is a mismatched allele or coordinate, not that
    731,000 exomes missed something 1000 Genomes caught.

    The MT candidate is appended first so a tie (both 0.0) reports the MT
    source, which is the one that actually covers the position. `max` returns
    the first maximal element; that is what makes the ordering do that.

    Returns (None, None) when no source has anything.
    """
    candidates: list[tuple[float, str]] = []
    # MT first: a 0.0/0.0 tie with ClinVar or the nuclear table should name
    # the mitochondrial survey, which is the one that actually covers MT.
    if mt is not None:
        candidates.append((mt.af_hom, mt.label))
    if clinvar_af is not None:
        candidates.append((clinvar_af, "ClinVar"))
    if gnomad is not None:
        candidates.append((gnomad.af, gnomad.label))
    if not candidates:
        return None, None
    return max(candidates, key=lambda c: c[0])


def _decisive_homozygote_rate(surveyed: PopulationFrequency | None) -> float | None:
    """How often gnomAD actually saw this variant in two copies (issue #21).

    `nhomalt` is a count of observed homozygotes, so `nhomalt / (an / 2)` is
    the homozygote rate *measured* in the surveyed population — no
    Hardy-Weinberg step, no random-mating assumption, and nothing inferred
    about this particular variant. That is the whole reason to prefer it over
    the af^2 prediction: af^2 is wrong in a specific, predictable direction for
    founder and population-specific pathogenic alleles, which are exactly the
    variants this check meets.

    Returns None — meaning "this source has no verdict, fall through to the
    frequency floor" — in four cases:

    - No table installed, or no row at this position (`surveyed is None`).
    - `nhomalt is None`: the table recorded `.`, which is not the same as `0`
      and must never be read as one.
    - `an < 2`: nothing to divide by.
    - **`nhomalt == 0`**, and this is the one that will look wrong to a future
      reader, because it is the case issue #21 asked for and it resembles the
      zero-versus-absent confusion this module warns about everywhere else. It
      is deliberate, and the arithmetic is the reason. gnomAD v4.1 exomes is
      730,947 people. A variant sitting exactly at
      `MIN_PLAUSIBLE_HOMOZYGOTE_RATE` produces 0.73 expected homozygotes in
      that many, so the chance of observing none is e^-0.73 = **48%** — a coin
      flip for a variant the check already considers plausible. Read the other
      way, the rule of three bounds the rate of anything never seen in two
      copies at 3/730,947 = 4.1e-6, which is *above* the 1e-6 floor rather than
      below it. Zero homozygotes narrows the rate to within about 4x of the
      floor; it does not clear it. So zero corroborates the frequency floor
      where that already fires, and is not grounds to start firing where it
      does not. Acting on it would re-create issue #59's bug — reading a
      survey's silence as evidence of rarity — with a better survey behind it.
      Hence "decisive" in the name rather than "measured".

    One approximation, deliberately left in: on X, `an / 2` overstates the
    number of people who could have been homozygous, since XY samples
    contribute one allele each. That understates the rate by up to ~1.5x. The
    floor spans orders of magnitude and a female X homozygote is rare enough
    that correcting it would be more machinery than evidence.
    """
    if surveyed is None or surveyed.nhomalt is None:
        return None
    if surveyed.nhomalt == 0 or surveyed.an < 2:
        return None
    return surveyed.nhomalt / (surveyed.an / 2)


def implausible_homozygote(
    zygosity: str,
    population_af: float | None,
    *,
    surveyed: PopulationFrequency | None = None,
    mt: MitochondrialFrequency | None = None,
) -> str | None:
    """Explain why an all-alt call is more likely an error than a finding.

    Covers three call types, each with its own arithmetic:

    - `homozygous_alt` (two copies): fires only on an *annotated* frequency
      below `MIN_PLAUSIBLE_HOMOZYGOTE_AF`. Under Hardy-Weinberg a variant at
      frequency af produces homozygotes at af^2, so a variant recorded as
      genuinely rare should have vanishingly few. A missing AF_EXAC/AF_TGP/
      AF_ESP annotation is *not* treated as evidence of rarity (issue #59):
      those three are legacy, sparsely populated fields, and reading their
      absence as "rarer than any survey can measure" silently deleted real
      findings — six of the first real run's seven pathogenic calls had no
      recorded frequency at all and were wrongly rejected under the old rule. Such a call is now reported
      with `frequency_unknown_caveat` instead. When a local gnomAD table
      (issue #4) reports `population_af == 0.0` — surveyed and never seen,
      not merely unannotated — this fires directly, with no Hardy-Weinberg
      arithmetic needed at all; see the `surveyed` argument below.

      **A counted homozygote outranks a predicted one** (issue #21). When the
      gnomAD row carries a positive `nhomalt`, the homozygote rate is measured
      rather than predicted from af, and the measurement decides — including
      when it clears a call the frequency floor would have rejected, which is
      the case this exists for. A zero `nhomalt` decides nothing either way;
      `_decisive_homozygote_rate` carries the arithmetic for why not.
    - `hemizygous` (one copy — a male's X, or Y): af^2 does not apply here.
      With a single copy the expected carrier rate is af itself, so the floor
      (`MIN_PLAUSIBLE_HEMIZYGOTE_AF`) is set directly against af, not af^2. See
      that constant's comment for the reasoning. Unlike `homozygous_alt`, an
      unrecorded frequency here is *still* treated as evidence of rarity and
      flagged (issue #58, deliberately left alone by #59) — the same
      "absence is evidence" tension applies, but that branch just landed and
      is out of scope for this change.
    - `homoplasmic` (mitochondrial DNA, one copy and no Hardy-Weinberg
      expectation at all): judged from `mt`, never from `population_af`, so a
      legacy ClinVar AF or a stray nuclear-table row cannot decide an MT
      call. With no MT source (or no row at this position) the #58 exemption
      stands: AF_EXAC/AF_TGP/AF_ESP are nuclear surveys that barely cover MT,
      and the local gnomAD table is built from exomes, so an unrecorded
      frequency is a database gap, not evidence of rarity. With a source,
      two branches (issue #244): a recorded `AF_hom` below
      `MIN_PLAUSIBLE_HEMIZYGOTE_AF`, or `AC_hom == 0` with `AN` above
      `MIN_DECISIVE_MT_AN`. See that constant's comment for the two
      arithmetic facts that shape those branches — the frequency-floor
      branch cannot fire against today's gnomAD MT release (smallest
      non-zero `AF_hom` is 1.8e-5, above the 1e-5 floor), and the zero
      branch is the one that does the work. A missing row is not evidence:
      gnomAD excludes artefact-prone homopolymer regions from the MT
      release. (A real MT call was one of the six original artifacts under
      the old, incorrect af^2 treatment; without an MT source it is still
      reported — see CLAUDE.md.)

    Heterozygous calls get no such treatment: at af they are orders of
    magnitude more likely, and plenty are real.

    `surveyed` is the gnomAD row for this variant when the table has one
    (issue #4), whether or not gnomAD is the source `_best_frequency` picked.
    The two branches that read it are guarded differently, and deliberately:

    - The direct-absence message also requires `population_af == 0.0`, so it
      cannot fire while some other source reports the variant as present. A
      ClinVar `AF_TGP=0.0` with no gnomAD row still falls through to the
      Hardy-Weinberg message instead — that is what keeps
      `test_zero_frequency_is_an_annotation_not_an_absence` passing.
    - The measured-rate branch (issue #21) reads `nhomalt` on its own, because
      a count of observed homozygotes answers the question directly and does
      not need a frequency to agree with it first.

    Returns None when the call is plausible, so a truthy result reads as
    "suspect this".
    """
    if zygosity == "homoplasmic":
        if mt is None:
            return None  # No MT survey installed, or no row here: #58 stands.
        if mt.ac_hom == 0:
            # Small-survey 0.0 must not fall through into the floor
            # comparison: 0.0 < 1e-5 is true and would fire on a truncated
            # or hand-built file (see MIN_DECISIVE_MT_AN).
            if mt.an < MIN_DECISIVE_MT_AN:
                return None
            return (
                f"Called as the only mitochondrial allele for a variant never "
                f"seen homoplasmic in {mt.an:,} genomes surveyed by gnomAD. "
                f"Mitochondrial DNA has one copy and no Hardy-Weinberg "
                f"expectation, so the frequency itself is the expected carrier "
                f"rate — a genotyping error is far more likely than a true result."
            )
        if mt.af_hom < MIN_PLAUSIBLE_HEMIZYGOTE_AF:
            return (
                f"Called as the only mitochondrial allele for a variant seen "
                f"homoplasmic in {mt.ac_hom:,} of {mt.an:,} genomes surveyed by "
                f"gnomAD — a frequency of {mt.af_hom:.2g}, well below an array's "
                f"per-call error rate, so a misread is the better explanation "
                f"than a true result."
            )
        return None

    if zygosity == "hemizygous":
        if population_af is None:
            return (
                "Called with a single copy of a variant with no recorded "
                "frequency in ExAC, 1000 Genomes or ESP. With one copy the "
                "expected carrier rate is the frequency itself — a variant "
                "this rare should be vanishingly uncommon, so a genotyping "
                "error is far more likely than a true result."
            )
        if population_af < MIN_PLAUSIBLE_HEMIZYGOTE_AF:
            return (
                f"Called with a single copy of a variant with population "
                f"frequency {population_af:.2g}. With one copy the expected "
                f"carrier rate is the frequency itself, which is well below "
                f"an array's per-call error rate, so a misread is the better "
                f"explanation than a true result."
            )
        return None

    if zygosity != "homozygous_alt":
        return None

    # Issue #59: an unannotated frequency is not judged here. Absence of
    # AF_EXAC/AF_TGP/AF_ESP usually means nobody recorded a frequency, not
    # that the variant is vanishingly rare — see `frequency_unknown_caveat`
    # for how that case is reported instead.
    if population_af is None:
        return None

    # Issue #4: gnomAD surveyed this position and never saw the alt allele at
    # all, which is direct evidence rather than a Hardy-Weinberg inference.
    # `surveyed` is only set when gnomAD itself produced `population_af`, so a
    # legacy ClinVar AF_TGP=0.0 does not take this branch — it falls through
    # to the ordinary floor comparison below.
    if population_af == 0.0 and surveyed is not None:
        seen = " and no homozygote among them" if surveyed.nhomalt == 0 else ""
        return (
            f"Called homozygous for a variant never seen once in "
            f"{surveyed.an:,} chromosomes surveyed by gnomAD{seen}. A variant "
            f"that absent cannot plausibly appear here in two copies, so a "
            f"genotyping error is far more likely than a true result."
        )

    # Issue #21: where gnomAD counted homozygotes, judge by the count it
    # observed rather than by predicting one from the frequency. A measurement
    # outranks an inference in *both* directions, so this sits above the floor
    # comparison and can clear a call the frequency alone would reject.
    #
    # At gnomAD v4.1 exomes scale it can only ever clear one, and that is
    # arithmetic rather than luck: the smallest positive count is 1, so the
    # smallest measurable rate is 1/(an/2) = 1.4e-6 at an = 1.4M, already above
    # the floor.
    #
    # Rejecting needs a rate under the floor, so it needs an > 2M -- over a
    # million people. **No table anyone is going to build reaches that.**
    # gnomAD v4.1 exomes is 730,947 people; the joint exomes+genomes file adds
    # ~76,000 genomes for ~807,000, which is 10% more, not the 40% needed. Do
    # not read this branch as dormant until someone builds a bigger table, and
    # do not spend the ~350 GB rebuild expecting it to switch on.
    #
    # It is written as a rate comparison anyway, rather than as
    # `if nhomalt > 0: return None`, because the comparison is what the rule
    # actually means. A shortcut would be right by coincidence at one survey
    # size and silently wrong at another, and the coincidence is not worth
    # inheriting.
    measured_rate = _decisive_homozygote_rate(surveyed)
    if measured_rate is not None and surveyed is not None:
        if measured_rate >= MIN_PLAUSIBLE_HOMOZYGOTE_RATE:
            return None
        people = surveyed.an // 2
        return (
            f"Called homozygous for a variant gnomAD saw in two copies only "
            f"{surveyed.nhomalt:,} time(s) among {people:,} people surveyed — "
            f"a measured homozygote rate of {measured_rate:.1g}, well below an "
            f"array's per-call error rate, so a misread is the better "
            f"explanation than a true result."
        )

    if population_af < MIN_PLAUSIBLE_HOMOZYGOTE_AF:
        expected = population_af**2
        return (
            f"Called homozygous for a variant with population frequency "
            f"{population_af:.2g}. Under Hardy-Weinberg that predicts roughly "
            f"{expected:.1g} homozygotes per person — far rarer than an array "
            f"genotyping error, so this is much more likely to be a misread call "
            f"than a real homozygote."
        )

    return None


def frequency_unknown_caveat(
    zygosity: str,
    population_af: float | None,
    gnomad_consulted: bool = False,
) -> str | None:
    """Flag an all-alt call whose plausibility could not be checked (issue #59).

    A homozygous call is only checked against Hardy-Weinberg when a consulted
    survey carries a frequency. When none does, the check cannot run — which
    is not the same as the call being implausible, and treating it that way
    silently deleted real findings. The finding is reported, with this caveat
    attached so the reader knows what was not verified.

    Scoped to `homozygous_alt` only: `heterozygous` was never demoted,
    `homoplasmic` is exempt unless an MT frequency source is installed
    (#58, #244), and `hemizygous` with an unknown frequency is still
    treated as an artifact — none of them needs this caveat.

    `gnomad_consulted` (issue #4) picks between two texts. When a local
    gnomAD table was installed and still had nothing at this position, that
    is a meaningfully stronger statement than "three legacy fields are
    silent" — gnomAD's ~730,947 exomes is by far the largest of the surveys
    that were tried, so the reader should be told it was tried and came up
    empty, not left to assume only the old three were ever checked.

    Returns None when there is nothing to caveat, so a truthy result reads as
    "say this out loud".
    """
    if zygosity != "homozygous_alt" or population_af is not None:
        return None
    if gnomad_consulted:
        return (
            "No population frequency is recorded for this variant in ExAC, "
            "1000 Genomes, ESP or gnomAD, so it was not possible to check "
            "whether a homozygous call is plausible. gnomAD's ~730,947 exomes "
            "is the largest of the surveys consulted and still has nothing "
            "at this position — usually because it falls outside gnomAD's "
            "covered regions, not because the variant is rare — so this is "
            "reported rather than set aside. It does mean the usual sanity "
            "check on a two-copy call could not be applied."
        )
    return (
        "No population frequency is recorded for this variant in ExAC, "
        "1000 Genomes or ESP, so it was not possible to check whether a "
        "homozygous call is plausible. Those three surveys are patchy — a "
        "missing frequency usually means nobody recorded one, not that the "
        "variant is vanishingly rare — so this is reported rather than set "
        "aside. It does mean the usual sanity check on a two-copy call could "
        "not be applied."
    )


def gene_symbols(geneinfo: str | None) -> list[str]:
    """Return every gene symbol in a ClinVar GENEINFO field."""
    if not geneinfo:
        return []
    return [
        part.split(":", 1)[0] for part in geneinfo.split("|") if part.split(":", 1)[0]
    ]


def _parse_gene(geneinfo: str | None) -> str | None:
    symbols = gene_symbols(geneinfo)
    return symbols[0] if symbols else None


# Chromosome names that mean mitochondrial DNA, before the "chr" prefix is
# stripped and the rest upper-cased.
MT_NAMES = frozenset({"M", "MT"})


def canonical_chrom(chrom: str) -> str:
    """'chrX' -> 'X', 'chrM' -> 'MT'. Naming varies by source."""
    bare = chrom.removeprefix("chr").upper()
    return "MT" if bare in MT_NAMES else bare


_canonical_chrom = canonical_chrom


def assayed_positions(vcf: Path) -> set[tuple[str, int]]:
    """Every (canonical chrom, pos) the array assayed, any genotype — hom-ref included."""
    with pysam.VariantFile(str(vcf)) as vf:
        return {(canonical_chrom(rec.chrom), rec.pos) for rec in vf}


def _is_male(inferred_sex: str | None) -> bool:
    return (inferred_sex or "").strip().lower() == "male"


def _single_copy(chrom: str, ploidy: int, inferred_sex: str | None) -> bool:
    """True when the sample has one copy of this chromosome to read.

    Y and MT are always single-copy. X is single-copy when the sample is male
    or the record itself is written haploid — the array writes male X haploid,
    but Beagle output can write X diploid, and a 1/1 on X in a male is still
    hemizygous. Anything else (including a diploid X with unknown or female
    sex) is left alone: guessing "single copy" without evidence would only
    ever push a call in the direction of being reported, which is not
    warranted without knowing the sex.

    Deliberately imprecise for pseudoautosomal regions, which are genuinely
    diploid in males — this does not add PAR coordinate bounds. Arrays write
    male X haploid regardless, and the error direction (report a pathogenic
    call for confirmation) is the safe one.
    """
    canonical = canonical_chrom(chrom)
    if canonical in {"Y", "MT"}:
        return True
    if canonical == "X":
        return ploidy == 1 or _is_male(inferred_sex)
    return False


def _zygosity(
    gt: tuple[int | None, ...],
    *,
    chrom: str = "",
    inferred_sex: str | None = None,
) -> str | None:
    """Classify a genotype, or None when the alt allele is absent.

    Returning None for hom-ref is what keeps non-carriers out of the report.

    An all-alt call is classified by how many copies of the chromosome the
    sample actually has, not just by allele count: two copies (or unknown/
    diploid-non-male X) is `homozygous_alt`; a single copy (a male's X, or Y)
    is `hemizygous`; mitochondrial DNA (always single-copy, no pairs to speak
    of) is `homoplasmic`. The distinction matters downstream in
    `implausible_homozygote`, which uses different Hardy-Weinberg
    arithmetic for each, and for MT a per-variant frequency from the
    gnomAD mitochondrial sites VCF when one is installed (issues #58, #244).
    """
    alleles = [a for a in gt if a is not None]
    if not alleles:
        return None
    alt_count = sum(1 for a in alleles if a > 0)
    if alt_count == 0:
        return None
    if alt_count != len(alleles):
        return "heterozygous"
    if _single_copy(chrom, len(alleles), inferred_sex):
        return "homoplasmic" if canonical_chrom(chrom) == "MT" else "hemizygous"
    return "homozygous_alt"


class _OptionalTables(NamedTuple):
    """Resolved paths of annotate's optional inputs, and whether each exists."""

    clingen_path: Path
    clingen_available: bool
    gnomad_path: Path
    gnomad_available: bool
    mt_path: Path
    mt_available: bool


def _optional_tables(
    settings: Settings,
    clingen_table: Path | None,
    gnomad_table: Path | None,
    gnomad_mt_vcf: Path | None,
) -> _OptionalTables:
    """Resolve the optional ClinGen, gnomAD and gnomAD-MT inputs and which exist."""
    resolved_clingen_path = clingen_table or settings.clingen_table
    clingen_available = resolved_clingen_path.exists()
    if clingen_available:
        inheritance.load(resolved_clingen_path)

    resolved_gnomad_path = gnomad_table or settings.gnomad_af_table
    gnomad_available = resolved_gnomad_path.exists()
    if not gnomad_available:
        logger.info(
            "No gnomAD frequency table at %s; homozygote plausibility falls "
            "back to ClinVar's three legacy fields, which are absent for 94%% "
            "of pathogenic records. Build one with "
            "`scripts/build_gnomad_af.py`.",
            resolved_gnomad_path,
        )

    resolved_mt_path = gnomad_mt_vcf or settings.gnomad_mt_vcf
    mt_available = resolved_mt_path.exists()
    if not mt_available:
        logger.info(
            "No gnomAD mitochondrial sites VCF at %s; homoplasmic calls stay "
            "exempt from the frequency check. Fetch one with "
            "`scripts/fetch_reference_data.py --what gnomad-mt`.",
            resolved_mt_path,
        )
    return _OptionalTables(
        resolved_clingen_path,
        clingen_available,
        resolved_gnomad_path,
        gnomad_available,
        resolved_mt_path,
        mt_available,
    )


def _sample_alt(rec, gt) -> str | None:
    """The first alt allele the call carries, or None when its index is unusable."""
    alt_index = next((a for a in gt if a is not None and a > 0), 1)
    try:
        return rec.alleles[alt_index]
    except (IndexError, TypeError):
        return None


def _evidence_tier(
    stars: int, threshold: int, limited: bool
) -> Literal["standard", "limited"] | None:
    """The evidence tier a record's review stars earn, or None when below every floor."""
    evidence_tier: Literal["standard", "limited"] = "standard"
    if stars < threshold:
        if limited and stars == LIMITED_REVIEW_STARS:
            evidence_tier = "limited"
        else:
            return None
    return evidence_tier


def _first_pathogenic_match(
    clinvar, contig: str, rec, sample_alt: str, *, threshold: int, limited: bool
) -> tuple[int, tuple | None]:
    """Count allele-matched ClinVar records and return the first pathogenic one.

    The match is (record, CLNSIG, review status, stars, evidence tier), or None
    when no matched record is pathogenic at or above the star floor.
    """
    considered = 0
    for cv in clinvar.fetch(contig, rec.pos - 1, rec.pos):
        if cv.pos != rec.pos or cv.ref != rec.ref or not cv.alts:
            continue
        if sample_alt not in cv.alts:
            continue
        considered += 1

        clnsig = info_str(cv, "CLNSIG")
        if not is_pathogenic(clnsig):
            continue
        review_status = info_str(cv, "CLNREVSTAT")
        stars = review_status_to_stars(review_status)
        evidence_tier = _evidence_tier(stars, threshold, limited)
        if evidence_tier is None:
            continue
        return considered, (cv, clnsig, review_status, stars, evidence_tier)
    return considered, None


def _inheritance_for(
    gene_symbol: str | None, clingen_path: Path | None
) -> tuple[str, str]:
    """Mode of inheritance and its source for a gene, else ("unknown", "")."""
    if gene_symbol:
        inh = inheritance.lookup(
            gene_symbol,
            table=clingen_path,
        )
        inh_mode = inh.mode
        inh_source = inh.source
    else:
        inh_mode = "unknown"
        inh_source = ""
    return inh_mode, inh_source


def _clinical_finding(
    rec,
    cv,
    gt,
    *,
    zygosity: str,
    sample_alt: str,
    clnsig: str | None,
    review_status: str | None,
    stars: int,
    evidence_tier: Literal["standard", "limited"],
    origin: GenotypeOrigin,
    gnomad: GnomadAF | None,
    gnomad_mt: GnomadMT | None,
    clingen_path: Path | None,
) -> ClinicalFinding:
    """Build the finding for a carried call matched to a pathogenic ClinVar record."""
    clinvar_af = _population_af(cv)
    gnomad_hit = (
        gnomad.lookup(rec.chrom, rec.pos, rec.ref, sample_alt) if gnomad else None
    )
    mt_hit = (
        gnomad_mt.lookup(rec.pos, rec.ref, sample_alt)
        if gnomad_mt is not None and canonical_chrom(rec.chrom) == "MT"
        else None
    )
    population_af, af_source = _best_frequency(clinvar_af, gnomad_hit, mt=mt_hit)
    artifact = implausible_homozygote(
        zygosity, population_af, surveyed=gnomad_hit, mt=mt_hit
    )
    caveat = (
        None
        if artifact
        else frequency_unknown_caveat(
            zygosity, population_af, gnomad_consulted=gnomad is not None
        )
    )

    dr2 = info_float(rec, "DR2")
    # Beagle output interleaves observed and inferred sites. Only
    # those flagged IMP were actually imputed, so a directly typed
    # site keeps its measured status even in an imputed VCF.
    site_origin = origin
    if origin is GenotypeOrigin.IMPUTED and not info_get(rec, "IMP", False):
        site_origin = GenotypeOrigin.MEASURED

    gene_symbol = _parse_gene(info_str(cv, "GENEINFO"))
    inh_mode, inh_source = _inheritance_for(gene_symbol, clingen_path)

    return ClinicalFinding(
        rsid=rec.id or (f"rs{info_str(cv, 'RS')}" if info_str(cv, "RS") else None),
        chrom=rec.chrom,
        pos=rec.pos,
        ref=rec.ref,
        alt=sample_alt,
        genotype="/".join("." if a is None else str(a) for a in gt),
        zygosity=zygosity,
        gene=gene_symbol,
        clinical_significance=clnsig or "unknown",
        review_status=review_status,
        review_stars=stars,
        conditions=_parse_conditions(info_str(cv, "CLNDN")),
        clinvar_variation_id=cv.id,
        origin=site_origin,
        dr2=dr2,
        population_af=population_af,
        population_af_source=af_source,
        # Display evidence only (issue #289): the plausibility
        # gate deliberately does not read this. A continental
        # AF is generally below grpmax, so gating on it would
        # suppress findings — the opposite of the conservative
        # direction #4 chose.
        population_af_by_group=(
            {g: v.af for g, v in gnomad_hit.groups.items()} if gnomad_hit else {}
        ),
        artifact_reason=artifact,
        frequency_caveat=caveat,
        evidence_tier=evidence_tier,
        inheritance=inh_mode,
        inheritance_source=inh_source,
    )


def _log_annotate_summary(
    findings: list[ClinicalFinding],
    *,
    carried: int,
    considered: int,
    threshold: int,
    dropped_sub_floor: int,
    limited_found: int,
) -> None:
    """Log the ClinVar match funnel and where each finding's inheritance came from."""
    logger.info(
        "ClinVar: %d carried sites, %d matched a ClinVar record, %d pathogenic at "
        ">=%d stars (dropped %d sub-floor IMP; %d additional at %d star under the "
        "limited-evidence pass)",
        carried,
        considered,
        len(findings) - limited_found,
        threshold,
        dropped_sub_floor,
        limited_found,
        LIMITED_REVIEW_STARS,
    )
    known_inh = sum(1 for f in findings if f.inheritance != "unknown")
    clingen_inh = sum(1 for f in findings if "ClinGen" in f.inheritance_source)
    override_inh = sum(
        1 for f in findings if "inheritance_overrides" in f.inheritance_source
    )
    logger.info(
        "Inheritance: %d findings with mode (%d from ClinGen, %d from overrides), %d unknown",
        known_inh,
        clingen_inh,
        override_inh,
        len(findings) - known_inh,
    )


def _strongest_first(findings: list[ClinicalFinding]) -> list[ClinicalFinding]:
    """Findings ordered standard tier first, then by review stars, then copy count."""
    # Strongest evidence first so the report leads with what matters. Any
    # single- or two-copy all-alt call outranks a heterozygous one; comparing
    # against "not heterozygous" (rather than "== homozygous_alt") is what
    # keeps a hemizygous or homoplasmic finding from sorting below one.
    return sorted(
        findings,
        key=lambda f: (
            f.evidence_tier != "limited",
            f.review_stars,
            f.zygosity != "heterozygous",
        ),
        reverse=True,
    )


def annotate(
    sample_vcf: Path,
    settings: Settings,
    *,
    origin: GenotypeOrigin = GenotypeOrigin.MEASURED,
    clinvar_vcf: Path | None = None,
    min_stars: int | None = None,
    limited: bool = False,
    inferred_sex: str | None = None,
    gnomad_table: Path | None = None,
    clingen_table: Path | None = None,
    gnomad_mt_vcf: Path | None = None,
) -> list[ClinicalFinding]:
    """Return pathogenic ClinVar variants carried by the sample.

    Iteration is driven by the sample rather than by ClinVar: the sample has at
    most a few million sites where ClinVar has millions of records most people do
    not carry, and only carried variants can produce a finding anyway.

    `inferred_sex` is used to tell a hemizygous X call from a homozygous one;
    without it, X is treated as diploid unless the record itself is haploid.

    `gnomad_table` (issue #4) resolves to the argument, else
    `settings.gnomad_af_table`. It is optional — checked with `.exists()`, not
    `require_file`, since a missing table must not fail the stage — and when
    absent, homozygote plausibility falls back to exactly today's behaviour:
    ClinVar's three legacy AF fields alone.

    `clingen_table` (issue #243) resolves to the argument, else
    `settings.clingen_table`. It is optional — checked with `.exists()`, not
    `require_file`, since a missing table must not fail the stage — and when
    absent, mode of inheritance falls back to 'unknown' everywhere.

    `gnomad_mt_vcf` (issue #244) resolves to the argument, else
    `settings.gnomad_mt_vcf`. It is optional — checked with `.exists()`, not
    `require_file` — and when absent, homoplasmic calls stay exempt from
    the frequency check exactly as they did before #244 (chunk 03's
    sample-level noise gate is unchanged).
    """
    clinvar_path = require_file(
        clinvar_vcf or settings.clinvar_vcf,
        "ClinVar VCF",
        "Run `scripts/fetch_reference_data.py` to download the GRCh38 ClinVar VCF.",
    )
    threshold = (
        min_stars if min_stars is not None else settings.clinvar_min_review_stars
    )
    tables = _optional_tables(settings, clingen_table, gnomad_table, gnomad_mt_vcf)

    findings: list[ClinicalFinding] = []
    considered = carried = dropped_sub_floor = limited_found = 0

    with (
        pysam.VariantFile(str(sample_vcf)) as sample,
        pysam.VariantFile(str(clinvar_path)) as clinvar,
        (
            GnomadAF(tables.gnomad_path)
            if tables.gnomad_available
            else nullcontext(None)
        ) as gnomad,
        (
            GnomadMT(tables.mt_path) if tables.mt_available else nullcontext(None)
        ) as gnomad_mt,
    ):
        sample_name = sample.header.samples[0]
        clinvar_contigs = set(clinvar.header.contigs)

        for rec in sample:
            if rec.alts is None or rec.ref is None:
                continue
            if origin is GenotypeOrigin.IMPUTED and info_get(rec, "IMP", False):
                dr2 = info_float(rec, "DR2")
                if dr2 is None or dr2 < settings.min_dr2:
                    dropped_sub_floor += 1
                    continue
            gt = rec.samples[sample_name].get("GT")
            if gt is None:
                continue
            zygosity = _zygosity(gt, chrom=rec.chrom, inferred_sex=inferred_sex)
            if zygosity is None:
                continue  # Homozygous reference — not a carrier.
            carried += 1

            contig = _matching_contig(rec.chrom, clinvar_contigs)
            if contig is None:
                continue

            sample_alt = _sample_alt(rec, gt)
            if sample_alt is None:
                continue

            matched, match = _first_pathogenic_match(
                clinvar, contig, rec, sample_alt, threshold=threshold, limited=limited
            )
            considered += matched
            if match is None:
                continue
            cv, clnsig, review_status, stars, evidence_tier = match
            if evidence_tier == "limited":
                limited_found += 1

            findings.append(
                _clinical_finding(
                    rec,
                    cv,
                    gt,
                    zygosity=zygosity,
                    sample_alt=sample_alt,
                    clnsig=clnsig,
                    review_status=review_status,
                    stars=stars,
                    evidence_tier=evidence_tier,
                    origin=origin,
                    gnomad=gnomad,
                    gnomad_mt=gnomad_mt,
                    clingen_path=(
                        tables.clingen_path if tables.clingen_available else None
                    ),
                )
            )

    _log_annotate_summary(
        findings,
        carried=carried,
        considered=considered,
        threshold=threshold,
        dropped_sub_floor=dropped_sub_floor,
        limited_found=limited_found,
    )
    return _strongest_first(findings)


def _matching_contig(chrom: str, available: set[str]) -> str | None:
    """Reconcile 'chr1' vs '1' naming between the sample and ClinVar."""
    bare = chrom.removeprefix("chr")
    for candidate in (chrom, bare, f"chr{bare}"):
        if candidate in available:
            return candidate
    return None

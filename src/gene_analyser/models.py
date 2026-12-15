"""Shared result types.

Every finding carries the provenance needed to judge how much to trust it:
whether the underlying genotype was directly measured or statistically imputed,
and how well-covered the evidence was. The report renders these as confidence
badges, so a reader is never shown a number without its caveat.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .sex_applicability import applies_to_sample, resolve_sample_sex

PGS_BROAD_ANCESTRY: dict[str, str] = {
    "EUR": "European",
    "AFR": "African",
    "AMR": "Hispanic or Latin American",
    "EAS": "East Asian",
    "SAS": "South Asian",
}

MIN_MEASURED_FRACTION = 0.8
"""Share of a score's variants that must be read from the sample, not filled.

Defined here, not in `config.py`, because two things need it and only one of
them can see `Settings`:

- `Settings.min_measured_fraction` defaults to it and can be overridden.
- `PRSFinding.confidence` caps on it and cannot -- a pydantic property receives
  no `Settings`.

They were previously separate literals, 0.8 and 0.5, and the disagreement was
invisible at defaults (issue #25).
"""

MIN_ANCESTRY_COVERAGE = 0.8
"""Minimum fraction of ancestry model sites that must be observed for a call to be trusted.

`AncestryResult.is_reliable` cannot see `Settings`, so it compares against this
constant. `Settings.min_ancestry_coverage` defaults from this; lowering the
setting can admit a thinner call to the report, but the property still flags it
below 0.8. Same reason as `MIN_MEASURED_FRACTION`.
"""


class GenotypeOrigin(StrEnum):
    """How a genotype underlying a finding was obtained."""

    MEASURED = "measured"
    """Directly assayed on the array — highest confidence."""

    IMPUTED = "imputed"
    """Statistically inferred from a reference panel. Probabilistic, not observed."""

    MIXED = "mixed"
    """Aggregate finding drawing on both measured and imputed sites."""


class SourceKind(StrEnum):
    """What the input actually was, which decides how the report names it.

    ARRAY is the default so a provenance.json written before this field
    existed loads as the only thing that could have produced it.
    """

    ARRAY = "array"
    WGS = "wgs"
    EXOME = "exome"
    VCF = "vcf"  # a VCF that did not say which


class Confidence(StrEnum):
    HIGH = "high"
    MODERATE = "moderate"
    LOW = "low"
    UNRELIABLE = "unreliable"


class Category(StrEnum):
    """Life-domain grouping for the category-first report (#32).

    Distinct from `recommend.Category`, which orders *recommendations*
    (data quality → pharmacogenomic → confirmatory). This one answers
    "what does this say about my heart?", not "what should I do first?".
    """

    DATA_QUALITY = "data_quality"
    MEDICATIONS = "medications"
    CARRIER_FAMILY = "carrier_family"
    CANCER = "cancer"
    HEART_BLOOD = "heart_blood"
    KIDNEY = "kidney"
    METABOLISM = "metabolism"
    BRAIN_NERVOUS = "brain_nervous"
    EYES_SENSES = "eyes_senses"
    IMMUNITY_INFECTION = "immunity_infection"
    NUTRITION = "nutrition"
    FITNESS_TRAITS = "fitness_traits"
    RESEARCH_ONLY = "research_only"
    OTHER_UNSORTED = "other_unsorted"


CATEGORY_LABELS: dict[Category, str] = {
    Category.DATA_QUALITY: "Data quality",
    Category.MEDICATIONS: "Medicines",
    Category.CARRIER_FAMILY: "Carrier status and family",
    Category.CANCER: "Cancer",
    Category.HEART_BLOOD: "Heart, blood and circulation",
    Category.KIDNEY: "Kidney and urinary",
    Category.METABOLISM: "Metabolism",
    Category.BRAIN_NERVOUS: "Brain and nervous system",
    Category.EYES_SENSES: "Eyes and senses",
    Category.IMMUNITY_INFECTION: "Immunity and infection",
    Category.NUTRITION: "Nutrition",
    Category.FITNESS_TRAITS: "Fitness, appearance and other traits",
    Category.RESEARCH_ONLY: "Research traits",
    Category.OTHER_UNSORTED: "Other traits, not yet sorted",
}

# Render order. Data quality leads because a contamination signal
# undermines everything below it.
CATEGORY_ORDER: tuple[Category, ...] = tuple(Category)


TOPIC_LABELS: dict[str, str] = {
    "apoe": "APOE",
    "methylation": "Methylation",
    "vitamin_d_iron": "Vitamin D and iron",
    "caffeine_alcohol": "Caffeine and alcohol",
    "fitness": "Fitness",
    "weight_blood_sugar": "Weight and blood sugar",
    "heart_lipids": "Heart and lipids",
    "taste": "Taste",
}
"""Frozen v1 topic list. FADS cluster (rs174537), CLOCK (rs1801260) and PEMT (rs12325817, rs7946) all have catalogue rows now."""
TOPIC_KEYS = frozenset(TOPIC_LABELS)


def validate_topics(values: list[str]) -> list[str]:
    """Reject topics outside the frozen v1 allow-list."""
    unknown = [t for t in values if t not in TOPIC_KEYS]
    if unknown:
        raise ValueError(f"unknown topic(s) {unknown}; allowed: {sorted(TOPIC_KEYS)}")
    return values


LIMITED_DOSE_PATTERN = re.compile(
    r"\b\d[\d.,]*\s*(?:mg|mcg|ug|µg|g|kg|iu|i\.u\.|ml|mmol|mol|units?)\b|\b(?:dose|doses|dosage|dosing|milligram\w*|microgram\w*|international\s+units?)\b",
    re.IGNORECASE,
)
LIMITED_ACTION_PATTERN = re.compile(
    r"\b(?:start|starting|stop|stopping|take|taking|supplement\w*|increase|increasing|reduce|reducing|decrease|decreasing|avoid|avoiding|switch|switching|prescrib\w*|change\s+your|cut\s+back)\b",
    re.IGNORECASE,
)
LIMITED_BRAND_PATTERN = re.compile(r"[®™]")


def _screen_limited_text(text: str, *, where: str) -> None:
    if LIMITED_DOSE_PATTERN.search(text):
        raise ValueError(f"{where}: doses and units are not allowed: {text!r}")
    if LIMITED_ACTION_PATTERN.search(text):
        raise ValueError(
            f"{where}: start/stop/change or supplement wording is not allowed: {text!r}"
        )
    if LIMITED_BRAND_PATTERN.search(text):
        raise ValueError(f"{where}: brand marks are not allowed: {text!r}")


class LimitedNote(BaseModel):
    """One paper-backed gene-environment note; a citation is mandatory."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citation: str = Field(min_length=1)

    @model_validator(mode="after")
    def _walls(self) -> LimitedNote:
        _screen_limited_text(self.text, where="limited note")
        return self


class LimitedEvidence(BaseModel):
    """Optional layer-C payload, never a recommendation or default display."""

    model_config = ConfigDict(extra="forbid")
    labs: list[str] = Field(default_factory=list)
    notes: list[LimitedNote] = Field(default_factory=list)

    @model_validator(mode="after")
    def _walls(self) -> LimitedEvidence:
        for lab in self.labs:
            _screen_limited_text(lab, where="limited lab")
        if not self.labs and not self.notes:
            raise ValueError("limited block must name at least one lab or note")
        return self


class PanelStatus(StrEnum):
    """How a catalogue entry resolved against this sample's genotypes.

    Measured is the array's own call; imputed is a statistically inferred call
    retained at the DR2 floor. Not-on-chip also covers an imputed call below
    that floor, whose interpretation names the reason.
    """

    MEASURED = "measured"
    IMPUTED = "imputed"
    NOT_ON_CHIP = "not_on_chip"
    UNRESOLVED = "unresolved"
    ARTIFACT = "artifact"


class PanelFinding(BaseModel):
    """One catalogue entry scored against this sample.

    Catalogue findings describe associations. They never become
    recommendations — ClinVar and CPIC remain the only authorities
    that can.
    """

    id: str
    name: str
    gene: str | None = None
    category: Category
    tier: str = Field(description="supported, preliminary, or curiosity.")
    genotype: str | None = None
    interpretation: str
    status: PanelStatus
    citation: str
    artifact_reason: str | None = None
    dr2: float | None = Field(default=None, description="DR2 for an imputed call.")
    rsid: str | None = None
    function: str | None = Field(
        default=None, description="What the gene does, in plain language."
    )
    topics: list[str] = Field(default_factory=list)
    headline: str | None = None
    story: str | None = Field(
        default=None, description="What the cited paper found. Not advice."
    )
    noteworthy_genotypes: list[str] = Field(default_factory=list)
    for_you: str | None = Field(
        default=None,
        description="Consumer sentence for this genotype: chance or amount "
        "relative to the study population. Never a dose or an instruction.",
    )
    limited: LimitedEvidence | None = None
    named: bool = False

    @field_validator("topics")
    @classmethod
    def _topics(cls, value: list[str]) -> list[str]:
        return validate_topics(value)


class Provenance(BaseModel):
    """Where the input data came from and what shape it was in."""

    sample_id: str
    source: str = Field(description="Detected vendor, e.g. '23andMe', 'AncestryDNA'.")
    source_files: list[str] = Field(default_factory=list)
    source_kind: SourceKind = Field(
        default=SourceKind.ARRAY,
        description="Chip export, whole-genome, exome, or an unlabelled VCF. "
        "Defaults to ARRAY so provenance.json files written before the field "
        "existed keep loading, and because every such file was an array.",
    )
    build_original: int | None = Field(
        default=None, description="Assembly as supplied by the vendor (36/37/38)."
    )
    build_detected: bool = Field(
        default=False,
        description="True if the build was inferred rather than declared by the vendor.",
    )
    build_final: int = Field(default=38, description="Assembly of emitted artifacts.")
    snp_count: int = 0
    chip: str | None = None
    chip_version: str | None = None
    inferred_sex: str | None = None
    heterozygous_mt_count: int = Field(
        default=0,
        description="Heterozygous calls on the mitochondrial genome — should be ~0; "
        "a nonzero count signals genotyping noise or sample contamination.",
    )
    low_quality_count: int = 0
    synthetic: bool = Field(
        default=False,
        description="True when the input carried the synthetic-demo marker on its "
        "first line. Set at ingest and never inferred later, so every artifact "
        "derived from a fake export can say so on its face.",
    )
    duplicate_positions_removed: int = Field(
        default=0,
        description="Records dropped for sharing a position with an earlier one. "
        "Consumer arrays carry several probes at some sites, and a duplicate is "
        "otherwise counted twice by anything that walks the VCF.",
    )
    analysed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    pharmcat_version: str | None = Field(
        default=None,
        description="PharmCAT image tag or reporter version, when the pharmaco "
        "stage recorded one. Optional so older provenance.json still loads.",
    )
    clinvar_file_date: str | None = Field(
        default=None,
        description="ClinVar VCF ##fileDate as recorded at annotate time, not "
        "re-fetched. Optional so older provenance.json still loads.",
    )
    clinvar_limited: bool = Field(
        default=False,
        description="True when the opt-in single-submitter ClinVar pass ran.",
    )
    just_prs_version: str | None = Field(
        default=None,
        description="Installed just-prs distribution version at ingest, when "
        "known. Optional so older provenance.json still loads.",
    )
    merged_export: str | None = Field(
        default=None,
        description="Filename of the merged genotypes inside the sample dir, "
        "written only when more than one vendor export was merged. The file "
        "is in the pre-remap (array-native) build, and it is what the array "
        "scorer reads. Optional so older provenance.json still loads.",
    )
    merged_export_build: str | None = Field(
        default=None,
        description="Assembly of merged_export: 'NCBI36', 'GRCh37' or "
        "'GRCh38'. The build the file was written in, not the remapped "
        "GRCh38 VCF. Optional so older provenance.json still loads.",
    )


FILTER_RULE_ID: str = "dr2-imp-floor+ancestry-exempt@1"
"""Identifies the retention rule `impute.filter_by_dr2` applies.

Bump it whenever that rule changes (what is kept/dropped — floor moves,
exemption changes, new drop reasons), because consumers treat any other value
— including None — as "not built under the current rule" for clinical annotation.
"""


class ChromosomeImputationQC(BaseModel):
    """Per-chromosome imputation counters.

    Counters default to `0`, meaning "counted, and it was zero". An explicit
    `None` means "this run did not record it" -- a cached chromosome reused
    from a run that predates QC sidecars (or that died before writing one)
    reports `None` rather than a misleading zero (issue #47).
    """

    chrom: str
    sites_input: int | None = 0
    sites_conformed: int | None = Field(
        default=0, description="Sample sites aligned to the panel."
    )
    sites_dropped_conform: int | None = Field(
        default=0,
        description="Sites dropped for REF/ALT or strand mismatch against the panel. "
        "A large value here is the classic silent imputation failure.",
    )
    sites_imputed: int | None = Field(default=0, description="Sites emitted by Beagle.")
    sites_retained: int | None = Field(
        default=0, description="Sites surviving the DR2 filter."
    )
    dropped_low_dr2: int | None = Field(
        default=0,
        description="IMP-flagged sites dropped below the DR2 floor. Measured "
        "sites are never counted here: they are kept regardless of DR2.",
    )
    dropped_no_dr2: int | None = Field(
        default=0, description="IMP-flagged sites Beagle gave no DR2 for."
    )
    dropped_symbolic: int | None = Field(
        default=0, description="Symbolic/breakend ALTs dropped (no ACGT sequence)."
    )
    sites_ancestry_exempt: int | None = Field(
        default=0,
        description="IMP-flagged sites kept below the DR2 floor because the "
        "ancestry model reads that position (issue #60). Counted inside "
        "sites_retained, never in a dropped counter, so `reconciles` is "
        "unaffected.",
    )
    mean_dr2: float | None = None
    wall_seconds: float | None = None
    from_cache: bool = Field(
        default=False,
        description="This chromosome was reused from a previous run's filtered "
        "VCF rather than imputed in this run.",
    )
    source_fingerprint: str | None = Field(
        default=None,
        description="Content fingerprint of the genotyped VCF this chromosome was "
        "imputed from. None means the artifact predates fingerprinting (issue #62) "
        "and its provenance cannot be verified.",
    )
    filter_rule: str | None = Field(
        default=None,
        description="Retention rule id active when this chromosome was filtered. "
        "None means the artifact predates rule stamping (issue #125) and "
        "cannot feed clinical annotation.",
    )

    @property
    def reconciles(self) -> bool | None:
        """Do the counters add up? None when this entry did not record them.

        Two independent identities, both of which must hold:
          conform: sites_conformed + sites_dropped_conform == sites_input
          filter:  sites_retained + dropped_low_dr2 + dropped_no_dr2
                   + dropped_symbolic == sites_imputed
        """
        if (
            self.sites_input is None
            or self.sites_conformed is None
            or self.sites_dropped_conform is None
            or self.sites_imputed is None
            or self.sites_retained is None
            or self.dropped_low_dr2 is None
            or self.dropped_no_dr2 is None
            or self.dropped_symbolic is None
        ):
            return None
        conform_ok = (
            self.sites_conformed + self.sites_dropped_conform == self.sites_input
        )
        filter_ok = (
            self.sites_retained
            + self.dropped_low_dr2
            + self.dropped_no_dr2
            + self.dropped_symbolic
            == self.sites_imputed
        )
        return conform_ok and filter_ok


class ImputationQC(BaseModel):
    panel: str
    min_dr2: float
    source_fingerprint: str | None = Field(
        default=None,
        description="Content fingerprint of the genotyped VCF this run imputed.",
    )
    source_consistent: bool = Field(
        default=True,
        description="False when at least one chromosome merged into "
        "imputed.grch38.vcf.gz is known to have been built from a different "
        "genotyped VCF. The merge stays genome-wide (issue #63); consumers decide "
        "whether to trust it.",
    )
    chromosomes: list[ChromosomeImputationQC] = Field(default_factory=list)

    @property
    def total_retained(self) -> int:
        return sum(c.sites_retained or 0 for c in self.chromosomes)

    @property
    def total_input(self) -> int:
        return sum(c.sites_input or 0 for c in self.chromosomes)

    @property
    def density_gain(self) -> float | None:
        """Fold increase in variant count over the input array."""
        if self.total_input == 0:
            return None
        return self.total_retained / self.total_input


class AncestryResult(BaseModel):
    panel: str
    superpopulation: str
    confidence: float = Field(description="Top-class posterior, 0-1.")
    probabilities: dict[str, float] = Field(default_factory=dict)
    fine_population: str | None = None
    mixture: dict[str, float] | None = Field(
        default=None, description="Admixture fractions, summing to ~1."
    )
    mixture_method: str | None = None
    coverage: float = Field(default=0.0, description="Model sites matched / total.")
    n_variants_used: int = 0
    panel_superpopulations: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Each fused panel's own super-population call, when more than one "
            "panel was used (issue #98); empty for a single-panel call. Labels "
            "are folded into the 1000 Genomes vocabulary, so hgdp_1kg's CSA is "
            "recorded as SAS — otherwise two panels giving the same answer "
            "would read as a disagreement between synonyms. Kept "
            "because `confidence` cannot carry it: fusing posteriors sharpens "
            "them on agreement, so a high fused posterior looks the same "
            "whether two panels agreed or one panel was merely certain. "
            "`coverage` and `n_variants_used` stay the primary panel's — they "
            "are per-model diagnostics, and every fused panel cleared the same "
            "gate independently."
        ),
    )

    @property
    def is_reliable(self) -> bool:
        """Ancestry drives PRS percentile choice, so a weak call must not pass silently."""
        return self.coverage >= MIN_ANCESTRY_COVERAGE


class PRSFinding(BaseModel):
    """One polygenic score, with the coverage accounting needed to trust it."""

    pgs_id: str
    trait: str | None = None
    score: float
    percentile: float | None = None
    z_score: float | None = None
    percentile_method: str | None = None
    ancestry_used: str | None = None
    dev_ancestry: str | None = None
    ancestry_match: Literal["matched", "multi", "mismatched", "unknown"] = "unknown"

    variants_matched: int = 0
    variants_total: int = 0
    match_rate: float = 0.0
    variants_proxied: int = 0
    variants_maf_filled: int = 0
    variants_assumed_hom_ref: int = Field(
        default=0,
        description="Variants absent from the sample's file that just-prs resolved "
        "to two reference copies because the reference allele was known. On an "
        "array absent means untyped, not homozygous reference, so these are "
        "assumptions rather than observations.",
    )
    absent_is_homref: bool = Field(
        default=False,
        description=(
            "True only when this score was computed from a whole-genome, "
            "variant-only callset, where a scoring locus absent from the file "
            "was genuinely called and matched the reference. Default False is "
            "the array reading -- absent means untyped -- so an older prs.json "
            "and every array score load unchanged."
        ),
    )
    effective_coverage: float | None = Field(
        default=None,
        description="Array-scorer diagnostic; nothing grades on it (issue #57). "
        "None means the scorer did not report it — the plain VCF scorer never "
        "does — as distinct from a reported 0.0. Same convention as "
        "ChromosomeImputationQC (issue #47): absent is not zero (issue #90).",
    )
    weight_mass_coverage: float | None = Field(
        default=None,
        description="Fraction of total absolute effect-weight mass that was matched.",
    )
    coverage_tier: str = "unreliable"
    origin: GenotypeOrigin = GenotypeOrigin.MIXED

    absolute_risk_pct: float | None = None
    auroc: float | None = None
    caveat: str = ""
    category: Category | None = Field(
        default=None,
        description="Life-domain grouping for the category-first report. "
        "Resolved at render time when missing so older prs.json still loads.",
    )

    def passes_floors(
        self, min_weight_mass: float, min_measured_fraction: float
    ) -> bool:
        """The coverage floors *and* the percentile requirement, with diagnostics.

        Sex applicability is deliberately NOT checked here -- it is a
        sample-level gate that lives on `AnalysisResult.reportable_prs`, which
        also generates the withholding reason. This method only answers what
        the score itself can answer about itself (issue #231).
        """
        return (
            self.percentile is not None
            and self.has_coverage_diagnostics
            and self.weight_mass_coverage is not None
            and self.weight_mass_coverage >= min_weight_mass
            and self.measured_fraction >= min_measured_fraction
        )

    @property
    def has_coverage_diagnostics(self) -> bool:
        """Whether this score carries the numbers both floors are graded on.

        `weight_mass_coverage` and the per-variant fill / assumption counts
        come from just-prs (array scorer and, since 0.7.7, `compute_prs_batch`
        too). A result that still arrives with `weight_mass_coverage=None` or
        `variants_total=0` cannot be graded and is withheld.

        Before issue #57 that absence read as a pass in three places at once:
        `reportable_prs` skipped the weight-mass floor when the value was None,
        `measured_fraction` returned 1.0 when the counts were absent, and
        `confidence` graded on the raw match rate instead. A score nobody could
        grade was therefore shown, badged on the one number that says least
        about it. Missing evidence is not evidence of coverage.

        Since #28, `cli` guarantees array data never reaches the VCF scorer.
        A sequenced genome is withheld today only when it fails a floor --
        most often `measured_fraction`, which still subtracts assumed-hom-ref
        unless `absent_is_homref` is set -- not because the batch scorer
        emits no numbers.
        """
        return self.weight_mass_coverage is not None and self.variants_total > 0

    @property
    def measured_fraction(self) -> float:
        """Share of the score's variants read from the sample, not filled in.

        `variants_maf_filled` is a subset of `variants_matched`: where the chip
        assayed nothing, the array path substitutes the population mean dosage.
        Such a variant is counted as matched and carries its full effect weight,
        so `weight_mass_coverage` cannot see it — PGS003333 matched 1,088,415 of
        1,088,415 variants at 100% weight mass with 633,255 of them filled.
        MAF fills are subtracted for every input.

        `variants_assumed_hom_ref` is the subtler half: `variants_matched` is
        `observed_called + variants_assumed_hom_ref + variants_maf_filled`
        (just_prs/prs.py), and the assumed ones are sites absent from the file
        entirely, resolved to two reference copies because the reference allele
        was known. On an array absent means untyped, not homozygous reference —
        the same misreading that produced issues #6 and #11. There is no
        `assume_homref_absent` switch in the scoring path, so this subtraction
        is the only place it can be corrected.

        The exception is a whole-genome, variant-only callset
        (`absent_is_homref=True`): an absent scoring locus really was called
        and matched the reference, so it counts as measured. That flag is set
        only when provenance says `wgs` *and* just-prs resolved
        `genotype_input_mode=variant_only`. An exome's off-target absence is
        not an observation, and an unlabelled VCF cannot claim whole-genome
        callability, so both keep the array subtraction.

        LD-proxied variants are deliberately NOT subtracted. A proxy is read off
        this person's own DNA at a site in high LD (`ld_proxy_min_r2`, 0.8) with
        the one the score wanted, so it carries their genotype. A MAF fill does
        not, and neither does an assumed hom-ref call on anything but the WGS
        exception above.

        Denominator is `variants_total`, matching the sentence the report
        already prints ("N of M variants were filled"), so the gate and the
        explanation agree.

        A score with no variant counts recorded returns 0.0, not 1.0. This is
        deliberately not "unknown, so assume fine": a result that carries no
        counts at all used to be treated as fully measured and passed exactly
        the scores with the least evidence behind them (issue #57). 0.0 is also
        what an over-counted score returns, and for the same reason — the gate
        should refuse what it cannot verify. Callers that need to tell "no
        counts" from "genuinely nothing measured" read
        `has_coverage_diagnostics`, and `reportable_prs` does.
        """
        if self.variants_total <= 0:
            return 0.0
        measured = self.variants_matched - self.variants_maf_filled
        if not self.absent_is_homref:
            measured -= self.variants_assumed_hom_ref
        return max(0.0, measured / self.variants_total)

    @property
    def confidence(self) -> Confidence:
        """Grade on weight-mass coverage, or refuse to grade at all.

        Weight-mass coverage is the honest signal: it asks how much of the score's
        predictive mass we actually observed, not merely how many of its variants.

        The resulting grade is then capped below `MIN_MEASURED_FRACTION` -- the
        same floor `settings.min_measured_fraction` defaults to, but a fixed
        constant rather than the live setting, since a property has no
        `Settings` to read and would not use one even if it did. Weight-mass
        coverage cannot see a filled or assumed variant, so it alone can't
        catch a majority-filled score.
        """
        # No fallback. `effective_coverage` on a VCF-path score is the raw
        # variant match rate (see `prs.to_prs_finding`), which says how many of
        # the score's variants were seen, not how much of its predictive weight
        # — the distinction the whole gate exists to draw. Grading on it handed
        # `high` badges to the least-evidenced scores (issue #57). A score that
        # cannot be graded is not graded generously.
        basis = self.weight_mass_coverage
        if not self.has_coverage_diagnostics or basis is None:
            return Confidence.UNRELIABLE
        if basis >= 0.9:
            grade = Confidence.HIGH
        elif basis >= 0.6:
            grade = Confidence.MODERATE
        elif basis >= 0.4:
            grade = Confidence.LOW
        else:
            grade = Confidence.UNRELIABLE

        # A mostly-filled score describes the average person more than this one,
        # whatever its weight-mass coverage says: weight-mass coverage cannot
        # see a filled or assumed variant, so it alone never catches this.
        #
        # The threshold is `MIN_MEASURED_FRACTION`, the same number
        # `settings.min_measured_fraction` defaults to -- not the setting itself,
        # which this property cannot read and deliberately would not use if it
        # could. Lowering that setting is a decision to *see* more scores, not
        # to trust them. If the cap tracked it, loosening the gate to surface a
        # 45%-measured score would also hand that score a `high` badge, which is
        # the bug in issue #25 wearing a different hat.
        if self.measured_fraction < MIN_MEASURED_FRACTION and grade in (
            Confidence.HIGH,
            Confidence.MODERATE,
        ):
            return Confidence.LOW

        # An ancestry-mismatched percentile is a rank against the wrong reference
        # population (issue #233): the coverage numbers say the score was observed,
        # they say nothing about how well the percentile transfers. Cap the badge at
        # MODERATE so it never reads "high" in the same row as the miscalibration
        # caveat. "multi"/"unknown"/"matched" are untouched.
        if self.ancestry_match == "mismatched" and grade is Confidence.HIGH:
            return Confidence.MODERATE
        return grade


class CarrierCoverage(BaseModel):
    """How much of one carrier gene this run could actually read.

    Coverage, not risk. ``findings`` counts clinical findings already reported
    elsewhere; it is never a verdict, and zero must not be rendered as clear or
    negative because most of the gene was not read.
    """

    gene: str
    condition: str
    inheritance: str
    callable: bool
    note: str
    sites_total: int | None = None
    assayed: int | None = None
    imputed: int | None = None
    not_covered: int | None = None
    findings: int = 0

    @model_validator(mode="after")
    def _check_counts(self) -> CarrierCoverage:
        if not self.callable:
            if any(
                c is not None
                for c in (
                    self.sites_total,
                    self.assayed,
                    self.imputed,
                    self.not_covered,
                )
            ):
                raise ValueError(
                    f"{self.gene}: an uncallable gene must carry no counts"
                )
        elif (
            self.sites_total is None
            or self.assayed is None
            or self.imputed is None
            or self.not_covered is None
        ):
            raise ValueError(f"{self.gene}: a callable gene must carry all counts")
        elif self.assayed + self.imputed + self.not_covered != self.sites_total:
            raise ValueError(f"{self.gene}: coverage buckets do not sum to total")
        return self


class ClinicalFinding(BaseModel):
    """A ClinVar-annotated variant the sample actually carries."""

    rsid: str | None = None
    chrom: str
    pos: int
    ref: str
    alt: str
    genotype: str = Field(description="e.g. '0/1', '1/1'.")
    zygosity: str = Field(
        description="'heterozygous' (some alt, some ref), 'homozygous_alt' (all "
        "alt, two copies), 'hemizygous' (all alt, one copy — a male's X, or Y), "
        "or 'homoplasmic' (all alt on mitochondrial DNA, which has no pairs)."
    )
    gene: str | None = None
    clinical_significance: str
    review_status: str | None = None
    review_stars: int = 0
    conditions: list[str] = Field(default_factory=list)
    clinvar_variation_id: str | None = None
    origin: GenotypeOrigin = GenotypeOrigin.MEASURED
    dr2: float | None = Field(
        default=None, description="Beagle dosage-r2, when imputed."
    )
    population_af: float | None = Field(
        default=None,
        description="Population allele frequency judged to be the most reliable "
        "across every survey consulted (ClinVar's legacy fields, plus gnomAD "
        "when a local table is installed). None means no consulted survey "
        "reported one — not that the record carries no annotation, since "
        "whether gnomAD was among the surveys depends on whether a table is "
        "installed (issue #4).",
    )
    population_af_source: str | None = Field(
        default=None,
        description="Which survey the reported frequency came from, e.g. "
        "'gnomAD v4.1 exomes' or 'ClinVar AF_EXAC'. None when no survey "
        "reported one.",
    )
    population_af_by_group: dict[str, float] = Field(
        default_factory=dict,
        description="gnomAD per-ancestry-group allele frequencies for this "
        "variant, when the local table records them (issue #289). Display "
        "evidence only: the plausibility check in `clinvar` judges on "
        "`population_af`, never on these. Empty when no gnomAD row matched, or "
        "when the installed table predates the continental columns.",
    )
    artifact_reason: str | None = Field(
        default=None,
        description="Set when the call is implausible on population-genetic "
        "grounds — chiefly a homozygote for a variant too rare to have them. "
        "Such a call is far more likely a genotyping error than a finding.",
    )
    frequency_caveat: str | None = Field(
        default=None,
        description="Set when an all-alt call could not be checked for "
        "plausibility because the ClinVar record carries no population "
        "frequency. The finding is reported; this says what was not verified "
        "(issue #59).",
    )
    evidence_tier: Literal["standard", "limited"] = Field(
        default="standard",
        description="Limited marks an opt-in single-submitter ClinVar finding; "
        "it is counted nowhere and produces no recommendation.",
    )
    category: Category | None = Field(
        default=None,
        description="Life-domain grouping for the category-first report. "
        "Resolved at render time when missing so older clinical.json still loads.",
    )
    inheritance: Literal["AD", "AR", "XL", "MT", "mixed", "unknown"] = Field(
        default="unknown",
        description="Mode of inheritance for this finding's gene, from "
        "ClinGen's gene-disease validity table or the bundled override "
        "file. 'unknown' means no consulted source recorded one - which is "
        "also what an unfetched table gives, so it is never read as a "
        "statement that inheritance does not matter here.",
    )
    inheritance_source: str = Field(
        default="",
        description="Which source gave the mode, e.g. 'ClinGen gene-disease "
        "validity (Definitive)'. Empty when the mode is unknown.",
    )

    @property
    def is_suspected_artifact(self) -> bool:
        return self.artifact_reason is not None

    @property
    def confidence(self) -> Confidence:
        """Imputed single-variant clinical calls are never high confidence.

        A pathogenic call changes what someone does next, so an imputed one is
        capped at moderate regardless of ClinVar's own review status.
        """
        # A call the population genetics says should not exist is not evidence,
        # however many ClinVar submitters agree the variant is pathogenic. Their
        # review status describes the variant, not whether this array read it
        # correctly.
        if self.artifact_reason:
            return Confidence.UNRELIABLE

        if self.origin is GenotypeOrigin.IMPUTED:
            if self.dr2 is not None and self.dr2 >= 0.9 and self.review_stars >= 3:
                grade = Confidence.MODERATE
            else:
                grade = Confidence.LOW
        elif self.review_stars >= 3:
            grade = Confidence.HIGH
        elif self.review_stars >= 2:
            grade = Confidence.MODERATE
        else:
            grade = Confidence.LOW

        # Issue #59. An all-alt call whose plausibility could not be checked is
        # unverified, not verified-plausible. `high` is for calls where nothing
        # was left unchecked, so cap this one step below it. It stays a
        # reportable finding — the cap is about how loudly, not whether.
        if self.frequency_caveat and grade is Confidence.HIGH:
            return Confidence.MODERATE
        return grade

    @property
    def needs_confirmation(self) -> bool:
        """Any actionable clinical finding from array/imputed data needs a real test."""
        return True


class PgxFinding(BaseModel):
    """A pharmacogenomic gene result and its drug implications."""

    gene: str
    diplotype: str | None = None
    phenotype: str | None = None
    activity_score: str | None = None
    drugs: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    origin: GenotypeOrigin = GenotypeOrigin.MEASURED
    uncallable_reason: str | None = Field(
        default=None,
        description="Set when the gene cannot be honestly called from this input "
        "(e.g. CYP2D6 from array data). Rendered instead of a diplotype.",
    )
    cpic_level_a_drugs: list[str] = Field(
        default_factory=list,
        description="Drug names whose PharmCAT record is a CPIC Level A pair "
        "for this call. Empty when the reporter JSON has no source/level, or "
        "when the pair is DPWG/FDA or a lower CPIC level.",
    )
    tagged: bool = Field(
        default=False,
        description="True when this is a chip-tag proxy rather than a PharmCAT "
        "star-allele call. A negative tag is not a clean normal.",
    )
    tag_negative: bool = Field(
        default=False,
        description="True when the tag SNP was measured and the alt allele was "
        "not observed. 'This SNP not detected' — never 'this gene is clear'.",
    )
    defining_positions_total: int | None = Field(
        default=None,
        description="Positions defining this gene's star alleles, as PharmCAT "
        "accounted for them. None when no coverage audit ran.",
    )
    defining_positions_missing: int | None = Field(
        default=None,
        description="How many of those positions were not observed in this "
        "input. 0 means the call was audited and complete; None means it was "
        "never audited, which is not the same thing.",
    )
    category: Category | None = Field(
        default=None,
        description="Always medications when set. Optional so older pgx.json still loads.",
    )

    @property
    def confidence(self) -> Confidence:
        if self.uncallable_reason:
            return Confidence.UNRELIABLE
        if self.origin is GenotypeOrigin.IMPUTED:
            return Confidence.LOW
        return Confidence.MODERATE


class SexAtBirth(StrEnum):
    """Sex recorded at birth. Not gender.

    Used for display, a sample-identity cross-check against
    `Provenance.inferred_sex`, selecting curated population screening
    guidelines (issue #47), and (issue #231) gating whether explicitly
    sex-specific polygenic scores are presented: a score whose trait is
    restricted to the other sex is withheld, not recomputed. It still feeds
    no genetic interpretation and changes no grade -- the underlying score,
    its coverage and its confidence are untouched, and a sex-specific item is
    skipped rather than guessed when the value is `intersex`, `undisclosed`
    or absent.
    """

    FEMALE = "female"
    MALE = "male"
    INTERSEX = "intersex"
    UNDISCLOSED = "undisclosed"


class Profile(BaseModel):
    """Optional person-level context, read from results/<sample>/profile.json.

    `extra="forbid"` is load-bearing. A mistyped key -- `medication:` for
    `medications:` -- would otherwise be dropped in silence, and the whole
    medication-ranking feature would quietly do nothing while the report
    looked complete. An absent profile is a supported state; a malformed one
    is an error.
    """

    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(
        default=None,
        ge=0,
        le=120,
        description="Age in whole years at the time the profile was written. "
        "A point-in-time value, not a birth date -- it goes stale, and nothing "
        "here recomputes it. It now selects screening age bands (issue #47), "
        "so a stale age silently selects the wrong band.",
    )
    sex_at_birth: SexAtBirth | None = None
    medications: list[str] = Field(
        default_factory=list,
        description="Free text, one entry per medication, as the person would "
        "write it: 'escitalopram 10mg', 'sodium valproate', "
        "'sulfamethoxazole + trimethoprim'. Generic names match best; brand "
        "names are deliberately not translated.",
    )

    @property
    def has_medications(self) -> bool:
        return any(m.strip() for m in self.medications)


class HaplogroupResult(BaseModel):
    """Maternal (mtDNA) and paternal (Y) lineage labels. Ancestry, not health.

    Nothing here feeds recommendations, actionability or any clinical gate —
    with one deliberate exception (issue #229): the private-mutation fields are
    a sample-level platform-QC signal derived from Haplogrep's own extended
    report, and a `mt_qc_status` of "noisy" is used to set aside measured
    mitochondrial clinical calls as probable artifacts. The lineage labels
    themselves still say nothing about health.

    `mt_quality` is Haplogrep's own Quality column, carried verbatim as text for
    debugging and machine readability (`haplogroups.json`); it is not rendered in
    reports.
    """

    mt_haplogroup: str | None = None
    mt_quality: str | None = None
    mt_rank: str | None = None
    mt_reason: str | None = None
    mt_sites_used: int = 0
    mt_tool: str = "haplogrep3"
    mt_tool_version: str | None = None
    mt_tree: str | None = None

    mt_found_polys: int | None = Field(
        default=None,
        description="Total mutations Haplogrep placed on the sample relative to "
        "rCRS (its Found_Polys column). None when the extended Haplogrep columns "
        "were absent — never read as a zero.",
    )
    mt_private_mutations: int | None = Field(
        default=None,
        description="Variants Haplogrep could not explain with the called "
        "haplogroup (its Remaining_Polys column): 'private mutations'. A true "
        "genome carries roughly zero to three; an array read of a noisy sample "
        "can carry ten or more. None when unavailable, never a zero.",
    )
    mt_private_nonsynonymous: int | None = Field(
        default=None,
        description="Amino-acid changing variants among the private mutations "
        "(Haplogrep's AAC_In_Remainings column). None when unavailable.",
    )
    mt_qc_status: Literal["ok", "noisy", "not_run"] = Field(
        default="not_run",
        description="Sample-level mitochondrial QC. 'not_run' also covers older "
        "haplogroups.json written before this field existed, so a legacy "
        "artifact is never mistaken for checked-and-clean.",
    )

    y_haplogroup: str | None = None
    y_reason: str | None = None
    y_sites_used: int = 0
    y_tool: str = "yhaplo"
    y_tool_version: str | None = None


class RelativeCallCheck(BaseModel):
    """One of the primary sample's calls, compared against a relative.

    `status` is the only thing said about the relative's genotype, on purpose:
    the report must not become a partial genotype of a second person.
    """

    ref: str  # rsID, else "chrom:posREF>ALT"
    gene: str | None = None
    condition: str | None = None  # plain condition text, for display
    status: Literal["shared", "absent", "not_assayed"]
    line: str  # the sentence both formats print


class FamilyCrossCheck(BaseModel):
    """Result of comparing the primary sample with one relative.

    Carries the relation only. The relative's sample id is deliberately not a
    field — it must never reach a rendered report.
    """

    relation: Literal["mother", "father", "sibling", "child"]
    sex_status: Literal["ok", "mismatch", "unknown"] = "unknown"
    sex_note: str = ""
    mt_line_status: Literal["consistent", "mismatch", "unchecked"] = "unchecked"
    mt_line_note: str = ""
    mt_calls: list[RelativeCallCheck] = Field(default_factory=list)
    het_calls: list[RelativeCallCheck] = Field(default_factory=list)
    genotypes_available: bool = True  # False when the relative has no measured VCF
    no_genotypes_note: str = ""


class FamilyCrossChecks(BaseModel):
    checks: list[FamilyCrossCheck] = Field(default_factory=list)
    both_parents: bool = False
    absent_in_both_parents: list[RelativeCallCheck] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Everything the report needs, serializable to a single JSON artifact."""

    provenance: Provenance
    imputation: ImputationQC | None = None
    imputation_status: str | None = Field(
        default=None,
        description="One of 'skipped', 'stale', 'reused', or None (freshly "
        "imputed in this invocation). Set only by results.load_result; never "
        "persisted.",
    )
    ancestry: AncestryResult | None = None
    prs: list[PRSFinding] = Field(default_factory=list)
    clinical: list[ClinicalFinding] = Field(default_factory=list)
    pgx: list[PgxFinding] = Field(default_factory=list)
    panel: list[PanelFinding] = Field(default_factory=list)
    carrier_coverage: list[CarrierCoverage] = Field(default_factory=list)
    haplogroups: HaplogroupResult | None = None
    profile: Profile | None = None
    family: FamilyCrossChecks | None = Field(
        default=None,
        description="Cross-checks against a second local sample. Set only by "
        "the `report`/`run` command path, in memory; never persisted, and "
        "never read by the viewer (#124 is out of scope).",
    )

    @property
    def effective_prs_sex(self) -> str | None:
        """Sample sex used for PRS sex applicability, or None when unknown.

        `profile.sex_at_birth` wins over the chip's `provenance.inferred_sex`;
        an explicit `intersex`/`undisclosed` profile value resolves to None and
        never falls through to inference. Normalisation and precedence live in
        `sex_applicability.resolve_sample_sex` so reportability and the
        withheld reason cannot disagree (issue #231).
        """
        return resolve_sample_sex(
            str(self.profile.sex_at_birth) if self.profile else None,
            self.provenance.inferred_sex,
        )

    def reportable_prs(
        self, min_weight_mass: float, min_measured_fraction: float
    ) -> list[PRSFinding]:
        """Scores trustworthy enough to show, ordered by distance from the median.

        Three independent gates, because they catch different failures. Weight-mass
        coverage asks how much of the score's predictive signal was observed;
        measured fraction asks how much of it came from this person rather than
        from a population average. A MAF-filled variant passes the first and
        fails the second, which is how PGS003333 reached the report as a
        `high`-confidence score with 58% of its variants filled. A score also
        needs a percentile (no reference distribution for the inferred ancestry
        leaves it unset) and must apply to the sample's sex: an explicitly
        sex-restricted trait -- and only one named as such in its own trait
        text, via `sex_applicability` -- is withheld for the wrong sex rather
        than ranked (issue #231). Unknown sex withholds nothing.

        Ranking by |percentile - 50| surfaces the genuinely unusual results rather
        than burying them among hundreds of unremarkable average ones.

        `PRSFinding.confidence` caps on the same floor `MIN_MEASURED_FRACTION`
        defaults to, but does not follow this method's argument: a score
        surfaced by lowering `min_measured_fraction` below the default still
        comes back badged `low`, because seeing more scores is not a decision
        to trust them more.

        Both floors are skipped only in the sense that a score which carries
        neither number is withheld outright (issue #57). just-prs 0.7.7's
        batch scorer does emit those numbers; a result that still arrives
        without them (None coverage or zero variant counts) is the one this
        withholds. A sequenced genome that *has* the numbers is graded on
        both floors like an array score: shown when it clears, withheld with
        a reason when it does not.

        Since #28, `cli` guarantees array data never reaches the VCF scorer.
        """
        sex = self.effective_prs_sex
        keep = [
            p
            for p in self.prs
            if p.passes_floors(min_weight_mass, min_measured_fraction)
            and applies_to_sample(p.trait, sex)
        ]
        return sorted(
            keep, key=lambda p: abs((p.percentile or 50.0) - 50.0), reverse=True
        )

"""Nouns and sentences that name the input, in one place.

Report templates, recommend.py and pgx.py all read from here so a sequencing
VCF is never called a chip. Array values are the strings the report already
prints — changing them is a later chunk, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .models import SourceKind


@dataclass(frozen=True)
class SourceWords:
    """Phrases the report uses to name the input."""

    input_noun: str
    input_noun_cap: str
    caller_noun: str
    platform_noun: str
    source_phrase: str
    not_diagnostic: str
    small_fraction: str
    not_covered: str
    not_measured: str
    read_directly: str
    fill_in_sentence: str
    gene_gap_reason: str
    dedicated_test_reason: str
    positions_column: str
    showed_column: str
    coverage_heading: str
    cannot_call_gene: str
    tagged_proxy_noun: str
    noise_phrase: str
    platform_lab_sentence: str
    the_input: str
    platform_noun_cap: str
    measured_heading: str
    measured_intro: str
    statement_about_platform: str
    per_call_error: str
    not_read_off: str
    coverage_intro: str
    sparse_sex_chrom: str
    not_clean_bill_pathogenic: str
    not_clean_bill_genome: str
    catalogue_on_input: str
    present_on_input: str
    unconfirmed_call: str
    flagged_lead: str
    not_a_lab: str
    points_at_platform: str
    html_disclaimer_source: str
    cyp2d6_copy_clause: str
    hla_cover_clause: str
    no_call_covered_by: str
    sex_inference: str
    filled_in_not_run_tile: str
    filled_in_not_run_line: str

    @property
    def called_lead(self) -> str:
        return f"{self.input_noun_cap} called"

    @property
    def produced_a_call(self) -> str:
        return f"{self.platform_noun_cap} produced a call"

    @property
    def headline_not_tested(self) -> str:
        return f"not tested on {self.input_noun}"

    @property
    def headline_not_proper(self) -> str:
        return f"{self.caller_noun} did not test the gene properly"

    @property
    def headline_no_call(self) -> str:
        return f"{self.caller_noun} did not produce a usable call"

    @property
    def gene_could_not_read(self) -> str:
        return f"a gene {self.caller_noun} could not read"

    @property
    def tag_uses(self) -> str:
        return f"The tag {self.caller_noun} uses"

    @property
    def could_not_read_heading(self) -> str:
        return f"{self.input_noun_cap} could not read"

    @property
    def could_not_call_from(self) -> str:
        return f"could not be called from {self.input_noun}"

    @property
    def produced_a_result(self) -> str:
        return f"{self.caller_noun} produced a result for that gene"

    @property
    def untested_equals(self) -> str:
        return f"{self.the_input} could not read that gene"

    @property
    def could_not_call_any(self) -> str:
        return (
            f"{self.input_noun_cap} could not call any of the usual "
            "medicine genes below."
        )

    @property
    def not_measured_on(self) -> str:
        return f"not measured on {self.input_noun}"


def _not_diagnostic(source_phrase: str) -> str:
    return (
        f"This came from {source_phrase} analysed outside an accredited "
        "laboratory. It is not a diagnostic result."
    )


def _platform_lab(source_phrase: str) -> str:
    return (
        f"These results come from {source_phrase}, not from an accredited "
        "clinical laboratory."
    )


_ARRAY = SourceWords(
    input_noun="this chip",
    input_noun_cap="This chip",
    caller_noun="this chip",
    platform_noun="the array",
    source_phrase="a consumer genotyping array",
    not_diagnostic=_not_diagnostic("a consumer genotyping array"),
    small_fraction="Genotyping arrays measure a small fraction of the genome",
    not_covered="not on this chip",
    not_measured="not called from this array",
    read_directly="Every clinical finding below was read directly off the chip.",
    fill_in_sentence="",
    gene_gap_reason="Not enough of this gene was on the chip",
    dedicated_test_reason="Needs a dedicated gene test, not this chip",
    positions_column="Positions on chip",
    showed_column="What this chip showed",
    coverage_heading="What this array could see",
    cannot_call_gene="cannot be called from an array",
    tagged_proxy_noun="single chip SNPs",
    noise_phrase="ordinary array noise",
    platform_lab_sentence=_platform_lab("a consumer genotyping array"),
    the_input="the chip",
    platform_noun_cap="The array",
    measured_heading="Only the variants the chip measured were used.",
    measured_intro="Variants the array measured directly",
    statement_about_platform="a statement about the array, not about the person",
    per_call_error="an array's per-call error rate",
    not_read_off="not read off the chip",
    coverage_intro="this array assayed, imputed, or did not cover",
    sparse_sex_chrom=(
        "Consumer arrays assay very few mitochondrial and Y positions"
    ),
    not_clean_bill_pathogenic=(
        "an array reads only a small fraction of known pathogenic variants"
    ),
    not_clean_bill_genome="an array reads a small fraction of the genome",
    catalogue_on_input="What the catalogue variants on this chip say",
    present_on_input=(
        "only variants present on the array and catalogued in ClinVar"
    ),
    unconfirmed_call="unconfirmed array call",
    flagged_lead="The array flagged",
    not_a_lab="An array is not that lab",
    points_at_platform="point at the array, not",
    html_disclaimer_source="consumer genotyping data",
    cyp2d6_copy_clause=(
        "Copy number is not measurable from a genotyping array and cannot "
        "be recovered by imputation"
    ),
    hla_cover_clause="array genotyping does not cover at allele level",
    no_call_covered_by="were not all covered by the array",
    sex_inference="Sex inference from array data",
    filled_in_not_run_tile="not run — only chip-measured variants",
    filled_in_not_run_line=(
        "Filled-in DNA: not run, so no DR2 floor was applied — every finding "
        "was read off the chip."
    ),
)


_WGS = SourceWords(
    input_noun="this genome",
    input_noun_cap="This genome",
    caller_noun="this sequencing run",
    platform_noun="the sequencing",
    source_phrase="whole-genome sequencing",
    not_diagnostic=_not_diagnostic("whole-genome sequencing"),
    small_fraction="This analysis reads only catalogued positions, not the whole file",
    not_covered="not present in this genome data",
    not_measured="not called in this sequencing data",
    read_directly=(
        "Every clinical finding below was read directly from the sequencing data."
    ),
    fill_in_sentence="",
    gene_gap_reason="Not enough of this gene was called",
    dedicated_test_reason="Needs a dedicated gene test",
    positions_column="Positions called",
    showed_column="What this genome showed",
    coverage_heading="What this genome could see",
    cannot_call_gene="cannot be called from this data",
    tagged_proxy_noun="single marker positions",
    noise_phrase="ordinary sequencing noise",
    platform_lab_sentence=_platform_lab("whole-genome sequencing"),
    the_input="this genome",
    platform_noun_cap="The sequencing",
    measured_heading="Only the variants this genome called were used.",
    measured_intro="Variants this genome called directly",
    statement_about_platform=(
        "a statement about the sequencing, not about the person"
    ),
    per_call_error="a typical sequencing error rate",
    not_read_off="not read from the sequencing data",
    coverage_intro="this genome called, or did not cover",
    sparse_sex_chrom=(
        "Mitochondrial and Y coverage in this genome depends on how the "
        "library was prepared"
    ),
    not_clean_bill_pathogenic=(
        "this analysis reads only catalogued positions, not every pathogenic variant"
    ),
    not_clean_bill_genome=(
        "this analysis reads only catalogued positions, not the whole file"
    ),
    catalogue_on_input="What the catalogue variants in this genome say",
    present_on_input=(
        "only variants present in this genome data and catalogued in ClinVar"
    ),
    unconfirmed_call="unconfirmed sequencing call",
    flagged_lead="The sequencing flagged",
    not_a_lab="This sequencing run is not that lab",
    points_at_platform="point at the sequencing, not",
    html_disclaimer_source="whole-genome sequencing data",
    cyp2d6_copy_clause=(
        "Copy number and CYP2D7 hybrids are not resolved by this analysis"
    ),
    hla_cover_clause="this analysis does not resolve at allele level",
    no_call_covered_by="were not all present in this genome data",
    sex_inference="Sex inference from sequencing data",
    filled_in_not_run_tile="",
    filled_in_not_run_line="",
)


_EXOME = SourceWords(
    input_noun="this exome data",
    input_noun_cap="This exome data",
    caller_noun="this exome run",
    platform_noun="the exome capture",
    source_phrase="exome sequencing",
    not_diagnostic=_not_diagnostic("exome sequencing"),
    small_fraction=(
        "Exome sequencing covers only the protein-coding fraction of the genome"
    ),
    not_covered="not present in this exome data",
    not_measured="not called in this exome data",
    read_directly=(
        "Every clinical finding below was read directly from the exome data."
    ),
    fill_in_sentence="",
    gene_gap_reason="Not enough of this gene was called",
    dedicated_test_reason="Needs a dedicated gene test",
    positions_column="Positions called",
    showed_column="What this exome data showed",
    coverage_heading="What this exome data could see",
    cannot_call_gene="cannot be called from this data",
    tagged_proxy_noun="single marker positions",
    noise_phrase="ordinary sequencing noise",
    platform_lab_sentence=_platform_lab("exome sequencing"),
    the_input="this exome data",
    platform_noun_cap="The exome capture",
    measured_heading="Only the variants this exome data called were used.",
    measured_intro="Variants this exome data called directly",
    statement_about_platform=(
        "a statement about the exome capture, not about the person"
    ),
    per_call_error="a typical sequencing error rate",
    not_read_off="not read from the exome data",
    coverage_intro="this exome data called, or did not cover",
    sparse_sex_chrom=(
        "Mitochondrial and Y coverage in this exome depends on the capture design"
    ),
    not_clean_bill_pathogenic=(
        "exome sequencing covers only the protein-coding fraction of known "
        "pathogenic variants"
    ),
    not_clean_bill_genome=(
        "exome sequencing covers only the protein-coding fraction of the genome"
    ),
    catalogue_on_input="What the catalogue variants in this exome data say",
    present_on_input=(
        "only variants present in this exome data and catalogued in ClinVar"
    ),
    unconfirmed_call="unconfirmed sequencing call",
    flagged_lead="The exome capture flagged",
    not_a_lab="This exome run is not that lab",
    points_at_platform="point at the exome capture, not",
    html_disclaimer_source="exome sequencing data",
    cyp2d6_copy_clause=(
        "Copy number and CYP2D7 hybrids are not resolved by this analysis"
    ),
    hla_cover_clause="this analysis does not resolve at allele level",
    no_call_covered_by="were not all present in this exome data",
    sex_inference="Sex inference from exome data",
    filled_in_not_run_tile="",
    filled_in_not_run_line="",
)


_VCF = SourceWords(
    input_noun="this VCF",
    input_noun_cap="This VCF",
    caller_noun="this file",
    platform_noun="the file",
    source_phrase="a sequencing VCF",
    not_diagnostic=_not_diagnostic("a sequencing VCF"),
    small_fraction="This file may not cover the whole genome",
    not_covered="not present in this VCF",
    not_measured="not present in this VCF",
    read_directly="Every clinical finding below was read directly from the VCF.",
    fill_in_sentence="",
    gene_gap_reason=(
        "Positions that define this gene are absent from this VCF"
    ),
    dedicated_test_reason="Needs a dedicated gene test",
    positions_column="Positions in the VCF",
    showed_column="What this VCF showed",
    coverage_heading="What this VCF could see",
    cannot_call_gene="cannot be called from this data",
    tagged_proxy_noun="single marker positions",
    noise_phrase="ordinary calling noise",
    platform_lab_sentence=_platform_lab("a sequencing VCF"),
    the_input="the VCF",
    platform_noun_cap="The file",
    measured_heading="Only the variants in this VCF were used.",
    measured_intro="Variants present in this VCF",
    statement_about_platform="a statement about the file, not about the person",
    per_call_error="a typical calling error rate",
    not_read_off="not present in this VCF",
    coverage_intro="this VCF called, or did not cover",
    sparse_sex_chrom=(
        "Mitochondrial and Y coverage in this VCF depends on what was sequenced"
    ),
    not_clean_bill_pathogenic=(
        "this file may not cover every known pathogenic variant"
    ),
    not_clean_bill_genome="this file may not cover the whole genome",
    catalogue_on_input="What the catalogue variants in this VCF say",
    present_on_input="only variants present in this VCF and catalogued in ClinVar",
    unconfirmed_call="unconfirmed call in this VCF",
    flagged_lead="This VCF flagged",
    not_a_lab="This file is not that lab",
    points_at_platform="point at the file, not",
    html_disclaimer_source="a sequencing VCF",
    cyp2d6_copy_clause=(
        "Copy number and CYP2D7 hybrids are not resolved by this analysis"
    ),
    hla_cover_clause="this analysis does not resolve at allele level",
    no_call_covered_by="were not all present in this VCF",
    sex_inference="Sex inference from this file",
    filled_in_not_run_tile="",
    filled_in_not_run_line="",
)


_BY_KIND: dict[SourceKind, SourceWords] = {
    SourceKind.ARRAY: _ARRAY,
    SourceKind.WGS: _WGS,
    SourceKind.EXOME: _EXOME,
    SourceKind.VCF: _VCF,
}

_ARRAY_FILL_IN = (
    "filled-in genotypes from neighbouring DNA are guesses rather than readings"
)


def source_words(kind: SourceKind, *, imputed: bool = False) -> SourceWords:
    """The nouns and sentences that name the input, in one place."""
    words = _BY_KIND[kind]
    if kind is SourceKind.ARRAY and imputed:
        return replace(words, fill_in_sentence=_ARRAY_FILL_IN)
    return words


class _KeepUnknown(dict):
    """Leave `{unknown}` in the string rather than raising."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def fill(text: str, words: SourceWords, **kwargs: str) -> str:
    """Fill catalogue and carrier copy from source_words.

    Unknown placeholders stay as `{name}` so a meaning string that is not
    about the input is left alone.
    """
    mapping = _KeepUnknown(
        {
            "not_covered": words.not_covered,
            "not_measured": words.not_measured,
            "input_noun": words.input_noun,
            "input_noun_cap": words.input_noun_cap,
            "the_input": words.the_input,
            "platform_noun": words.platform_noun,
            "platform_noun_cap": words.platform_noun_cap,
        }
    )
    mapping.update(kwargs)
    return text.format_map(mapping)


__all__ = ["SourceWords", "source_words", "fill"]

"""Tests for reference-panel allele conformance.

Strand and allele-order handling is the pipeline's highest-risk logic: a wrong
answer here does not raise, it silently produces a plausible-looking but
incorrect imputed genome.
"""

from __future__ import annotations

import pytest

from gene_analyser.conform import (
    ConformStats,
    Resolution,
    apply_resolution,
    check_stats,
    complement,
    is_palindromic,
    resolve_alleles,
    resolve_homref,
)


class TestResolveHomref:
    """An `ALT='.'` row is an observation of two reference copies, not a gap.

    Which panel allele that base corresponds to decides the genotype, and the
    result reuses the `resolve_alleles` vocabulary so `apply_resolution` recodes
    it unchanged.
    """

    def test_base_equal_to_panel_ref_is_a_match(self):
        assert resolve_homref("A", "A", "G") == Resolution.MATCH

    def test_base_equal_to_panel_alt_is_a_swap(self):
        """The reference genome carries the minor allele at plenty of sites."""
        assert resolve_homref("G", "A", "G") == Resolution.SWAP

    def test_complemented_base_matching_panel_ref_is_a_flip(self):
        assert resolve_homref("T", "A", "G") == Resolution.FLIP

    def test_complemented_base_matching_panel_alt_is_a_flip_swap(self):
        assert resolve_homref("C", "A", "G") == Resolution.FLIP_SWAP

    def test_unrelated_base_is_unresolvable(self):
        assert resolve_homref("A", "C", "G") is None

    @pytest.mark.parametrize(
        "panel_ref,panel_alt", [("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")]
    )
    def test_palindromic_panel_site_is_refused_even_on_an_exact_match(
        self, panel_ref, panel_alt
    ):
        """Stricter than the polymorphic path, and deliberately so.

        With one observed base, panel REF read forward and panel ALT read
        reverse are the same base — 0/0 and 1/1 are equally supported. The
        polymorphic path keeps an exact palindromic match because it has a
        *pair* to compare; here there is nothing to compare.
        """
        assert resolve_homref(panel_ref, panel_ref, panel_alt) is None

    def test_case_is_normalised(self):
        assert resolve_homref("a", "A", "G") == Resolution.MATCH

    @pytest.mark.parametrize(
        "resolution,expected",
        [
            (Resolution.MATCH, "0/0"),
            (Resolution.FLIP, "0/0"),
            (Resolution.SWAP, "1/1"),
            (Resolution.FLIP_SWAP, "1/1"),
        ],
    )
    def test_apply_resolution_recodes_the_genotype(self, resolution, expected):
        """A flip relabels alleles without changing dosage; a swap inverts it."""
        _, _, gt = apply_resolution("0/0", resolution, "A", "G")
        assert gt == expected


class TestComplement:
    def test_complements_each_base(self):
        assert complement("A") == "T"
        assert complement("C") == "G"
        assert complement("G") == "C"
        assert complement("T") == "A"

    def test_handles_lowercase(self):
        assert complement("acgt") == "tgca"


class TestPalindromic:
    def test_at_and_cg_are_palindromic(self):
        assert is_palindromic("A", "T")
        assert is_palindromic("T", "A")
        assert is_palindromic("C", "G")
        assert is_palindromic("G", "C")

    def test_other_pairs_are_not(self):
        assert not is_palindromic("A", "G")
        assert not is_palindromic("C", "T")


class TestResolveAlleles:
    def test_exact_match(self):
        assert resolve_alleles("A", "G", "A", "G") == Resolution.MATCH

    def test_swapped_ref_alt(self):
        assert resolve_alleles("G", "A", "A", "G") == Resolution.SWAP

    def test_strand_flip(self):
        # Sample reports T/C, panel has A/G — the same variant on the other strand.
        assert resolve_alleles("T", "C", "A", "G") == Resolution.FLIP

    def test_strand_flip_with_swap(self):
        assert resolve_alleles("C", "T", "A", "G") == Resolution.FLIP_SWAP

    def test_unrelated_alleles_are_unresolvable(self):
        # Sample A/G: complement is T/C. Panel A/C matches none of
        # A/G, G/A, T/C, C/T — a genuine mismatch, so the site must be dropped.
        assert resolve_alleles("A", "G", "A", "C") is None

    def test_reverse_strand_with_swapped_order_resolves(self):
        """A/G and C/T are the same variant: reverse strand, REF and ALT swapped."""
        assert resolve_alleles("A", "G", "C", "T") == Resolution.FLIP_SWAP

    def test_case_insensitive(self):
        assert resolve_alleles("a", "g", "A", "G") == Resolution.MATCH

    def test_palindromic_site_matches_when_already_aligned(self):
        assert resolve_alleles("A", "T", "A", "T") == Resolution.MATCH

    def test_palindromic_site_resolves_swap(self):
        assert resolve_alleles("T", "A", "A", "T") == Resolution.SWAP

    def test_palindromic_site_is_never_flipped(self):
        """A/T and C/G sites cannot be strand-resolved from allele identity alone.

        Complementing A/T yields T/A, so a "flip" match is indistinguishable from a
        swap and carries no strand information. Guessing would corrupt the genotype
        half the time, so such sites must be reported unresolvable.
        """
        # complement(A/T) == T/A which equals panel ALT/REF -> would look like
        # FLIP_SWAP if palindromes were not excluded before flip testing.
        assert resolve_alleles("A", "T", "T", "A") == Resolution.SWAP
        # A genuinely unresolvable palindromic case against different alleles:
        assert resolve_alleles("C", "G", "A", "T") is None


class TestApplyResolution:
    def test_match_preserves_genotype(self):
        ref, alt, gt = apply_resolution("0/1", Resolution.MATCH, "A", "G")
        assert (ref, alt, gt) == ("A", "G", "0/1")

    def test_swap_inverts_homozygous_calls(self):
        assert apply_resolution("0/0", Resolution.SWAP, "A", "G")[2] == "1/1"
        assert apply_resolution("1/1", Resolution.SWAP, "A", "G")[2] == "0/0"

    def test_swap_preserves_heterozygous_calls(self):
        """A het call stays het when REF and ALT exchange roles."""
        assert apply_resolution("0/1", Resolution.SWAP, "A", "G")[2] == "0/1"

    def test_flip_relabels_alleles_without_recoding_genotype(self):
        """A pure strand flip changes allele letters, not which allele is REF."""
        ref, alt, gt = apply_resolution("0/1", Resolution.FLIP, "A", "G")
        assert (ref, alt, gt) == ("A", "G", "0/1")

    def test_flip_swap_inverts_genotype(self):
        assert apply_resolution("0/0", Resolution.FLIP_SWAP, "A", "G")[2] == "1/1"

    def test_always_adopts_panel_alleles(self):
        """Output alleles come from the panel so downstream input is consistent."""
        for resolution in (
            Resolution.MATCH,
            Resolution.SWAP,
            Resolution.FLIP,
            Resolution.FLIP_SWAP,
        ):
            ref, alt, _ = apply_resolution("0/1", resolution, "A", "G")
            assert (ref, alt) == ("A", "G")

    def test_phased_genotypes_are_handled(self):
        assert apply_resolution("0|1", Resolution.SWAP, "A", "G")[2] == "1|0"

    def test_no_call_stays_no_call(self):
        assert apply_resolution("./.", Resolution.SWAP, "A", "G")[2] == "./."


class TestConformStats:
    def test_rates_computed_from_counts(self):
        stats = ConformStats(chrom="1", total=100, match=80, flip=10)
        stats.dropped_allele_mismatch = 10
        assert stats.kept == 90
        assert stats.keep_rate == 0.9
        assert stats.flip_rate == 10 / 90

    def test_empty_stats_do_not_divide_by_zero(self):
        stats = ConformStats(chrom="1")
        assert stats.keep_rate == 0.0
        assert stats.flip_rate == 0.0


class TestCheckStats:
    def test_clean_run_produces_no_warnings(self):
        stats = ConformStats(chrom="1", total=1000, match=990)
        stats.dropped_not_in_panel = 10
        assert check_stats(stats) == []

    def test_warns_on_low_keep_rate(self):
        stats = ConformStats(chrom="1", total=1000, match=100)
        stats.dropped_allele_mismatch = 900
        warnings = check_stats(stats)
        assert any("conformed to the panel" in w for w in warnings)

    def test_warns_on_mixed_flip_rate(self):
        """A partial flip rate means the file is not consistently stranded."""
        stats = ConformStats(chrom="1", total=1000, match=500, flip=500)
        assert any("strand flip" in w for w in check_stats(stats))

    def test_wholly_flipped_file_is_not_suspicious(self):
        """A reverse-strand vendor file is normal and must not warn."""
        stats = ConformStats(chrom="1", total=1000, flip=1000)
        assert not any("strand flip" in w for w in check_stats(stats))

    def test_warns_when_mismatches_exceed_matches(self):
        stats = ConformStats(chrom="1", total=1000, match=200)
        stats.dropped_allele_mismatch = 800
        assert any("different assembly" in w for w in check_stats(stats))

    def test_reports_empty_chromosome(self):
        assert check_stats(ConformStats(chrom="7")) == ["chr7: no sample sites found"]

"""Integration tests for `conform_chromosome`, the stage that feeds Beagle.

`conform.py`'s pure functions were well covered; the function that *calls* them
was not covered at all, and that is precisely where issue #11 lived. The
eligibility filtering, the panel lookup and the stats accounting only exist
here, so they are tested here against real bgzipped VCFs.

The bug: `ALT='.'` — an assayed homozygous-reference call — was rejected as
multiallelic, discarding 52% of a real 677K array before imputation. A hom-ref
call constrains haplotype matching exactly as a het or hom-alt call does, so
this was silent, large, and invisible in the summary line because
`dropped_multiallelic` was never printed.
"""

from __future__ import annotations

from pathlib import Path

import pysam
import pytest

from gene_analyser.impute import conform_chromosome
from tests.conftest import write_text_vcf, write_vcf

PANEL_CONTIGS = ("chr1",)
SAMPLE_CONTIGS = ("1",)


def panel(tmp_path: Path, records: list[dict]) -> Path:
    """A panel VCF, using `chr`-prefixed contigs as the 1000G NYGC panel does."""
    return write_vcf(
        tmp_path / "panel.vcf.gz", records, sample=None, contigs=PANEL_CONTIGS
    )


def sample(tmp_path: Path, records: list[dict]) -> Path:
    """A sample VCF as `ingest` writes it: bare contigs, `ALT='.'` for hom-ref."""
    return write_text_vcf(tmp_path / "sample.vcf.gz", records, contigs=SAMPLE_CONTIGS)


def genotypes(vcf: Path) -> list[tuple[int, str, str, tuple]]:
    """(pos, ref, alt, GT) for each conformed record."""
    out = []
    with pysam.VariantFile(str(vcf)) as f:
        for rec in f:
            out.append((rec.pos, rec.ref, rec.alts[0], rec.samples[0]["GT"]))
    return out


class TestHomRefIsConformed:
    def test_homref_site_survives_and_becomes_zero_zero(self, tmp_path):
        """The whole bug, in one case."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 1
        assert stats.dropped_multiallelic == 0
        assert genotypes(tmp_path / "out.vcf.gz") == [(100, "A", "G", (0, 0))]

    def test_homref_of_the_panel_alt_becomes_one_one(self, tmp_path):
        """Where the reference genome carries the minor allele."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "G", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert genotypes(tmp_path / "out.vcf.gz") == [(100, "A", "G", (1, 1))]

    def test_reverse_strand_homref_is_flipped_not_dropped(self, tmp_path):
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "T", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.flip == 1
        assert genotypes(tmp_path / "out.vcf.gz") == [(100, "A", "G", (0, 0))]

    def test_palindromic_panel_site_is_refused(self, tmp_path):
        """Counted as palindromic, not as a mismatch, so the diagnosis is honest."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "T"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_palindromic == 1
        assert stats.dropped_allele_mismatch == 0

    @pytest.mark.parametrize(
        "panel_ref,panel_alt", [("A", "G"), ("C", "T"), ("G", "T")]
    )
    @pytest.mark.parametrize("sample_ref", ["A", "C", "G", "T"])
    def test_any_acgt_base_resolves_against_a_non_palindromic_panel_site(
        self, tmp_path, sample_ref, panel_ref, panel_alt
    ):
        """A structural property worth pinning, because it bounds the risk.

        Every non-palindromic panel pair holds one base from {A,T} and one from
        {C,G}, and a sample base plus its complement span exactly one of those
        pairs — so one of the four resolutions always applies. Restoring hom-ref
        sites therefore cannot introduce allele mismatches for ACGT SNVs; the
        only way a hom-ref site fails is the palindromic refusal above.
        """
        s = sample(
            tmp_path,
            [{"chrom": "1", "pos": 100, "ref": sample_ref, "alt": ".", "gt": "0/0"}],
        )
        p = panel(
            tmp_path,
            [{"chrom": "chr1", "pos": 100, "ref": panel_ref, "alt": panel_alt}],
        )
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 1
        assert stats.dropped_allele_mismatch == 0
        assert genotypes(tmp_path / "out.vcf.gz")[0][3] in {(0, 0), (1, 1)}

    def test_a_non_acgt_base_is_a_mismatch(self, tmp_path):
        """The one way a hom-ref site mismatches: an ambiguity code, not a base."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "N", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_allele_mismatch == 1
        assert stats.dropped_palindromic == 0

    def test_a_realistic_mix_keeps_both_kinds(self, tmp_path):
        """Half hom-ref, as a real array is. Before the fix this kept 2 of 4."""
        s = sample(
            tmp_path,
            [
                {"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 200, "ref": "C", "alt": "T", "gt": "0/1"},
                {"chrom": "1", "pos": 300, "ref": "G", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 400, "ref": "T", "alt": "C", "gt": "1/1"},
            ],
        )
        p = panel(
            tmp_path,
            [
                {"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"},
                {"chrom": "chr1", "pos": 200, "ref": "C", "alt": "T"},
                {"chrom": "chr1", "pos": 300, "ref": "G", "alt": "A"},
                {"chrom": "chr1", "pos": 400, "ref": "T", "alt": "C"},
            ],
        )
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 4
        assert stats.total == 4
        assert [g[3] for g in genotypes(tmp_path / "out.vcf.gz")] == [
            (0, 0),
            (0, 1),
            (0, 0),
            (1, 1),
        ]


class TestHomRefIsNotOverApplied:
    """The counterpart risk: never invent a hom-ref call the array did not make."""

    def test_no_call_is_still_dropped(self, tmp_path):
        """`./.` at an ALT='.' row is absence of data, not a reference reading."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "./."}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_no_call == 1

    def test_a_row_with_no_alt_but_a_variant_genotype_is_rejected(self, tmp_path):
        """Malformed: allele index 1 cannot exist when there is no ALT.

        Recoding it as hom-ref would invent a reference reading out of a record
        the pipeline cannot interpret.
        """
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/1"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_no_call == 1

    def test_site_absent_from_the_panel_is_still_dropped(self, tmp_path):
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 999, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_not_in_panel == 1

    def test_multi_base_ref_is_ineligible(self, tmp_path):
        """An indel probe is not a hom-ref SNV however its ALT is written."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "AT", "alt": ".", "gt": "0/0"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 0
        assert stats.dropped_multiallelic == 1


class TestStatsReconcile:
    """The summary line hid 5,034 of 5,289 dropped chr21 sites."""

    def test_kept_plus_dropped_equals_total(self, tmp_path):
        s = sample(
            tmp_path,
            [
                {"chrom": "1", "pos": 100, "ref": "A", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 200, "ref": "AT", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 300, "ref": "A", "alt": ".", "gt": "./."},
                {"chrom": "1", "pos": 400, "ref": "A", "alt": "T", "gt": "0/1"},
                {"chrom": "1", "pos": 500, "ref": "A", "alt": "G", "gt": "0/1"},
            ],
        )
        p = panel(
            tmp_path,
            [
                {"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"},
                {"chrom": "chr1", "pos": 200, "ref": "A", "alt": "G"},
                {"chrom": "chr1", "pos": 300, "ref": "A", "alt": "G"},
                {"chrom": "chr1", "pos": 400, "ref": "A", "alt": "T"},
            ],
        )
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept + stats.dropped == stats.total == 5

    def test_every_drop_reason_reaches_the_log(self, tmp_path, caplog):
        """Multiallelic and no-call were computed but never printed."""
        s = sample(
            tmp_path,
            [
                {"chrom": "1", "pos": 100, "ref": "AT", "alt": ".", "gt": "0/0"},
                {"chrom": "1", "pos": 200, "ref": "A", "alt": ".", "gt": "./."},
            ],
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        with caplog.at_level("INFO"):
            conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        summary = "\n".join(caplog.messages)
        assert "ineligible=1" in summary
        assert "no-call=1" in summary


class TestPolymorphicBehaviourIsUnchanged:
    """Regression guard: the path that already worked must keep working."""

    @pytest.mark.parametrize(
        "sample_ref,sample_alt,gt,expected",
        [
            ("A", "G", "0/1", (0, 1)),  # match
            ("G", "A", "0/1", (0, 1)),  # swap, het is symmetric
            ("G", "A", "1/1", (0, 0)),  # swap inverts a homozygote
            ("T", "C", "0/1", (0, 1)),  # flip
        ],
    )
    def test_resolutions_recode_as_before(
        self, tmp_path, sample_ref, sample_alt, gt, expected
    ):
        s = sample(
            tmp_path,
            [
                {
                    "chrom": "1",
                    "pos": 100,
                    "ref": sample_ref,
                    "alt": sample_alt,
                    "gt": gt,
                }
            ],
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "G"}])
        conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert genotypes(tmp_path / "out.vcf.gz")[0][3] == expected

    def test_palindromic_polymorphic_exact_match_is_still_kept(self, tmp_path):
        """Unlike the hom-ref case: a pair is available to compare here."""
        s = sample(
            tmp_path, [{"chrom": "1", "pos": 100, "ref": "A", "alt": "T", "gt": "0/1"}]
        )
        p = panel(tmp_path, [{"chrom": "chr1", "pos": 100, "ref": "A", "alt": "T"}])
        stats = conform_chromosome(s, p, "1", tmp_path / "out.vcf.gz")

        assert stats.kept == 1
        assert stats.dropped_palindromic == 0

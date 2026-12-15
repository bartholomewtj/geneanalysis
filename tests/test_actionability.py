"""Tests for the actionability axis (issue #46).

This is a second, independent dimension from `EvidenceGrade`: whether an
action exists at all. The tests below guard the traps the design explicitly
calls out — the curated YAML must validate and stay out of `catalogue/`, the
carrier list must come from the catalogue rather than `categories.py`, and
absence from every list must never be read as a guess.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser import catalogue
from gene_analyser.actionability import (
    LISTS_DIR,
    Actionability,
    ActionabilityListError,
    carrier_genes,
    classify,
    load_acmg_sf,
    load_cpic_level_a,
    normalise_gene,
)
from gene_analyser.models import Category


class TestCuratedListsLoad:
    def test_cpic_level_a_loads_and_validates(self):
        curated = load_cpic_level_a()
        assert curated.citation.strip()
        assert curated.url.strip()
        assert curated.notes.strip()
        assert curated.entries

    def test_acmg_sf_loads_and_validates(self):
        curated = load_acmg_sf()
        assert curated.citation.strip()
        assert curated.url.strip()
        assert curated.notes.strip()
        assert curated.entries

    def test_cpic_gene_count_matches_entries(self):
        curated = load_cpic_level_a()
        assert curated.gene_count == len(curated.entries)

    def test_acmg_gene_count_matches_entries(self):
        curated = load_acmg_sf()
        assert curated.gene_count == len(curated.entries)

    def test_cpic_genes_are_normalised_and_unique(self):
        curated = load_cpic_level_a()
        genes = [entry.gene for entry in curated.entries]
        assert all(normalise_gene(gene) == gene for gene in genes)
        assert len(set(genes)) == len(genes)

    def test_acmg_genes_are_normalised_and_unique(self):
        curated = load_acmg_sf()
        genes = [entry.gene for entry in curated.entries]
        assert all(normalise_gene(gene) == gene for gene in genes)
        assert len(set(genes)) == len(genes)

    def test_malformed_file_raises_naming_the_file(self, tmp_path: Path):
        bad = tmp_path / "acmg_sf.yaml"
        bad.write_text(
            "name: broken\nversion: v1\ncitation: x\nurl: y\nnotes: z\n"
            "gene_count: 2\nentries:\n  - gene: ONLYONE\n",
            encoding="utf-8",
        )
        with pytest.raises(ActionabilityListError) as excinfo:
            load_acmg_sf(tmp_path)
        assert "acmg_sf.yaml" in str(excinfo.value)


class TestPackagingTrap:
    """The curated YAML must not land where `catalogue._yaml_files` globs.

    `catalogue._yaml_files` validates every `*.yaml` in `catalogue/` as a
    `CatalogueEntry`; an actionability list dropped there raises
    `CatalogueError` on import and breaks `panel.score`.
    """

    def test_lists_dir_is_not_the_catalogue_dir(self):
        assert LISTS_DIR != catalogue.CATALOGUE_DIR

    def test_curated_yaml_is_not_inside_the_catalogue(self):
        assert not list(catalogue.CATALOGUE_DIR.glob("acmg_sf.yaml"))
        assert not list(catalogue.CATALOGUE_DIR.glob("cpic_level_a.yaml"))


class TestCarrierGenes:
    """Derived from the catalogue's `carrier_family` category, never guessed."""

    def test_matches_catalogue_carrier_family_entries(self):
        expected = frozenset(
            entry.gene.strip().upper()
            for entry in catalogue.validate()
            if entry.category is Category.CARRIER_FAMILY and entry.gene
        )
        assert carrier_genes() == expected

    def test_a_categories_py_only_carrier_gene_is_excluded(self):
        """BRCA2 is mapped to carrier by `categories.py` but is not a catalogue entry.

        Anchoring to `categories.CLINICAL_GENE_CATEGORY` instead would have made
        it "actionable" as carrier status, which is exactly the guessing this
        axis forbids.
        """
        assert "BRCA2" not in carrier_genes()


class TestClassify:
    def test_measured_clinical_category_is_actionable_on_an_off_list_gene(self):
        """Issue #228: the category outranks the gene lists. A measured P/LP
        call's confirmatory item is the action, whatever gene it sits in."""
        for category in ("confirmatory testing", "family and reproductive"):
            actionability, source = classify(category, "ZZZ9")
            assert actionability is Actionability.ACTIONABLE
            assert source == "measured pathogenic call"

    def test_measured_clinical_category_outranks_the_lists(self):
        """On-list genes in the clinical categories report the measured-call
        source too, never an ACMG or carrier-list claim."""
        assert "BTD" in load_acmg_sf().gene_set
        assert "CFTR" in carrier_genes()
        assert classify("confirmatory testing", "BTD") == (
            Actionability.ACTIONABLE,
            "measured pathogenic call",
        )
        assert classify("family and reproductive", "CFTR") == (
            Actionability.ACTIONABLE,
            "measured pathogenic call",
        )

    def test_negative_tag_wins_over_the_clinical_category(self):
        assert classify("confirmatory testing", "BTD", negative_tag=True) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )
        assert classify("family and reproductive", "ZZZ9", negative_tag=True) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )

    def test_off_list_gene_without_a_clinical_category_is_not_actionable(self):
        assert classify("screening discussion", "ZZZ9") == (
            Actionability.NOT_ACTIONABLE,
            "",
        )
        assert classify("pharmacogenomic", "ZZZ9") == (
            Actionability.NOT_ACTIONABLE,
            "",
        )

    def test_missing_gene_is_not_actionable(self):
        assert classify("screening discussion", None) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )
        assert classify("polygenic risk", None) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )

    def test_data_quality_is_always_actionable(self):
        assert classify("data quality", None) == (
            Actionability.ACTIONABLE,
            "data quality",
        )
        assert classify("data quality", "ZZZ9") == (
            Actionability.ACTIONABLE,
            "data quality",
        )

    def test_tagged_hla_b_allele_normalises_and_classifies(self):
        actionability, source = classify("pharmacogenomic", "HLA-B*57:01")
        assert actionability is Actionability.ACTIONABLE
        assert "CPIC Level A" in source

    def test_negative_tag_is_never_actionable(self):
        assert classify("pharmacogenomic", "HLA-B*57:01", negative_tag=True) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )
        assert classify("current medications", "HLA-B*57:01", negative_tag=True) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )
        assert classify("pharmacogenomic", "MT-RNR1", negative_tag=True) == (
            Actionability.NOT_ACTIONABLE,
            "",
        )

    def test_current_medications_classifies_like_pharmacogenomic(self):
        """A CPIC gene must not lose its actionability because a medication
        matched and `from_pgx` re-filed it under 'current medications'
        (issue #70). Same gene, same answer, either category."""
        assert classify("current medications", "CYP2C19") == classify(
            "pharmacogenomic", "CYP2C19"
        )
        actionability, source = classify("current medications", "CYP2C19")
        assert actionability is Actionability.ACTIONABLE
        assert "CPIC Level A" in source
        actionability, _ = classify("current medications", "ZZZ9")
        assert actionability is Actionability.NOT_ACTIONABLE

    def test_pharmacogenomic_gene_not_on_cpic_level_a_is_not_actionable(self):
        actionability, _ = classify("pharmacogenomic", "ZZZ9")
        assert actionability is Actionability.NOT_ACTIONABLE

    def test_acmg_beats_carrier_when_a_gene_is_on_both(self):
        """BTD is on both the ACMG SF list and the catalogue carrier list.

        Uses a non-overriding category: under 'confirmatory testing' the
        measured-call rule (issue #228) answers before any list is consulted.
        """
        assert "BTD" in load_acmg_sf().gene_set
        assert "BTD" in carrier_genes()
        actionability, source = classify("screening discussion", "BTD")
        assert actionability is Actionability.ACTIONABLE
        assert "ACMG SF" in source

    def test_carrier_only_gene_is_actionable_via_carrier_list(self):
        acmg_genes = load_acmg_sf().gene_set
        carrier_only = next(gene for gene in carrier_genes() if gene not in acmg_genes)
        actionability, source = classify("screening discussion", carrier_only)
        assert actionability is Actionability.ACTIONABLE
        assert source == "catalogue carrier list"

    def test_hfe_heterozygous_is_not_acmg(self):
        actionability, source = classify(
            "screening discussion", "HFE", zygosity="heterozygous"
        )
        assert actionability is Actionability.NOT_ACTIONABLE
        assert "ACMG" not in source

    def test_hfe_homozygous_alt_is_acmg(self):
        actionability, source = classify(
            "screening discussion", "HFE", zygosity="homozygous_alt"
        )
        assert actionability is Actionability.ACTIONABLE
        assert "ACMG SF" in source

    def test_hfe_default_zygosity_is_not_acmg(self):
        actionability, source = classify("screening discussion", "HFE")
        assert actionability is Actionability.NOT_ACTIONABLE
        assert "ACMG" not in source
        actionability_none, source_none = classify(
            "screening discussion", "HFE", zygosity=None
        )
        assert actionability_none is Actionability.NOT_ACTIONABLE
        assert "ACMG" not in source_none

    def test_gene_without_when_is_acmg_regardless_of_zygosity(self):
        for zyg in ("heterozygous", "homozygous_alt", None):
            act, src = classify("screening discussion", "BRCA1", zygosity=zyg)
            assert act is Actionability.ACTIONABLE
            assert "ACMG SF" in src
            act_btd, src_btd = classify("screening discussion", "BTD", zygosity=zyg)
            assert act_btd is Actionability.ACTIONABLE
            assert "ACMG SF" in src_btd


class TestNormaliseGene:
    def test_strips_and_uppercases(self):
        assert normalise_gene(" cftr ") == "CFTR"

    def test_none_is_none(self):
        assert normalise_gene(None) is None

    def test_empty_is_none(self):
        assert normalise_gene("   ") is None

    def test_cuts_at_star(self):
        assert normalise_gene("HLA-B*57:01") == "HLA-B"

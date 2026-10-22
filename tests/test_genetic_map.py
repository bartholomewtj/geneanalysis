"""Tests for locating Beagle's genetic map.

Beagle requires the map's chrom field to match the VCF's contig naming. The
upstream archive ships both conventions in sibling directories and
`extractall` puts nothing at the top level, so a lookup that reads `maps_dir`
directly finds nothing — and `_run_beagle` degrades to a warning and imputes on
a constant recombination rate. That is silent accuracy loss on every
chromosome, which is exactly the failure mode this project cares about, so the
layout is pinned here rather than trusted.
"""

from __future__ import annotations

from pathlib import Path

import pysam
import pytest

from gene_analyser import impute
from gene_analyser.config import Settings

# The archive's real layout, as `plink.GRCh38.map.zip` extracts it.
ARCHIVE_LAYOUT = (
    "no_chr_in_chrom_field/plink.chr21.GRCh38.map",
    "chr_in_chrom_field/plink.chrchr21.GRCh38.map",
)


@pytest.fixture
def maps(tmp_path: Path) -> Settings:
    """A data dir containing the map archive exactly as it extracts."""
    for rel in ARCHIVE_LAYOUT:
        target = tmp_path / "maps" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("21\t.\t0\t9411239\n")
    return Settings(data_dir=tmp_path)


class TestGeneticMapLookup:
    def test_bare_contig_resolves_into_the_archive(self, maps):
        found = maps.genetic_map("21")
        assert found.exists()
        assert found.parent.name == "no_chr_in_chrom_field"

    def test_chr_prefixed_contig_resolves_into_the_other_directory(self, maps):
        found = maps.genetic_map("chr21")
        assert found.exists()
        assert found.parent.name == "chr_in_chrom_field"

    def test_the_two_conventions_do_not_collide(self, maps):
        assert maps.genetic_map("21") != maps.genetic_map("chr21")

    def test_nothing_is_looked_for_at_the_top_level(self, maps):
        """The original bug: `maps_dir` is where `extractall` puts directories,
        never map files, so a flat lookup silently found nothing."""
        assert maps.genetic_map("21").parent != maps.maps_dir
        assert maps.genetic_map("chr21").parent != maps.maps_dir


class TestConformedContigNaming:
    """The map has to follow the conformed VCF, which inherits panel naming."""

    def _vcf(self, path: Path, contig: str) -> Path:
        header = pysam.VariantHeader()
        header.add_line("##fileformat=VCFv4.2")
        header.add_line(
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">'
        )
        header.contigs.add(contig, length=46_709_983)
        header.add_sample("s")
        with pysam.VariantFile(str(path), "wz", header=header) as out:
            rec = out.new_record(
                contig=contig, start=9_411_238, alleles=("A", "G")
            )
            rec.samples["s"]["GT"] = (0, 1)
            out.write(rec)
        return path

    def test_panel_style_contig_is_reported(self, tmp_path):
        vcf = self._vcf(tmp_path / "conformed.vcf.gz", "chr21")
        assert impute._conformed_contig(vcf, "21") == "chr21"

    def test_bare_contig_is_reported(self, tmp_path):
        vcf = self._vcf(tmp_path / "conformed.vcf.gz", "21")
        assert impute._conformed_contig(vcf, "21") == "21"

    def test_a_sample_renamed_by_conform_gets_the_panel_style_map(
        self, tmp_path, maps
    ):
        """End to end: sample says '21', panel says 'chr21', map must agree
        with the panel — the case the old code got wrong on real data."""
        vcf = self._vcf(tmp_path / "conformed.vcf.gz", "chr21")
        contig = impute._conformed_contig(vcf, "21")
        assert maps.genetic_map(contig).exists()
        assert maps.genetic_map(contig).parent.name == "chr_in_chrom_field"

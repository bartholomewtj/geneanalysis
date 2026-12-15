"""Tests for carrier-gene coverage accounting."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from gene_analyser.carrier import (
    CarrierGene,
    CarrierPanel,
    CarrierPanelError,
    count_coverage,
    load_panel,
)
from gene_analyser.models import (
    CarrierCoverage,
    ClinicalFinding,
    GenotypeOrigin,
    SourceKind,
)

from .conftest import CLINVAR_INFO_LINES, IMPUTED_INFO_LINES, write_vcf


def _panel() -> CarrierPanel:
    return CarrierPanel(
        name="test panel",
        version="1",
        notes="tests",
        genes=[
            CarrierGene(
                gene="CFTR",
                condition="Cystic fibrosis",
                inheritance="AR",
                callable=True,
                note="coverage",
            ),
            CarrierGene(
                gene="HBB",
                condition="Beta thalassaemia",
                inheritance="AR",
                callable=True,
                note="coverage",
            ),
            CarrierGene(
                gene="SMN1",
                condition="Spinal muscular atrophy",
                inheritance="AR",
                callable=False,
                note="copy number is not measured",
            ),
        ],
    )


def test_bundled_panel_is_valid_and_has_uppercase_unique_genes():
    panel = load_panel()
    names = [g.gene for g in panel.genes]
    assert names and all(name == name.upper() for name in names)
    assert len(names) == len(set(names))
    smn1 = next(g for g in panel.genes if g.gene == "SMN1")
    assert smn1.callable is False
    blm = next(g for g in panel.genes if g.gene == "BLM")
    assert blm.callable is False
    gba1 = next(g for g in panel.genes if g.gene == "GBA1")
    assert gba1.callable is True
    assert gba1.aliases == ["GBA"]
    assert not any(g.gene == "GBA" for g in panel.genes)


def test_panel_rejects_lowercase_and_duplicate_genes(tmp_path: Path):
    with pytest.raises(CarrierPanelError):
        load_panel(tmp_path / "missing.yaml")
    with pytest.raises(ValidationError):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[
                CarrierGene(
                    gene="CFTR",
                    condition="x",
                    inheritance="AR",
                    callable=True,
                    note="x",
                ),
                CarrierGene(
                    gene="CFTR",
                    condition="x",
                    inheritance="AR",
                    callable=True,
                    note="x",
                ),
            ],
        )
    with pytest.raises(ValidationError):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[
                CarrierGene(
                    gene="cftr",
                    condition="x",
                    inheritance="AR",
                    callable=True,
                    note="x",
                ),
            ],
        )


def test_panel_rejects_ambiguous_or_malformed_aliases():
    def _gene(gene: str, aliases: list[str]) -> CarrierGene:
        return CarrierGene(
            gene=gene,
            aliases=aliases,
            condition="x",
            inheritance="AR",
            callable=True,
            note="x",
        )

    # An alias that duplicates another gene's canonical symbol.
    with pytest.raises(ValidationError, match="ABCGENE"):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[
                _gene("CFTR", ["ABCGENE"]),
                _gene("ABCGENE", []),
            ],
        )
    # An alias equal to its own canonical symbol.
    with pytest.raises(ValidationError, match="its own symbol"):
        CarrierPanel(name="x", version="1", notes="x", genes=[_gene("CFTR", ["CFTR"])])
    # One ClinVar symbol must never map to two rows.
    with pytest.raises(ValidationError, match="OLDNAME"):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[
                _gene("CFTR", ["OLDNAME"]),
                _gene("HBB", ["OLDNAME"]),
            ],
        )
    # Duplicate within one alias list.
    with pytest.raises(ValidationError, match="duplicate alias"):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[_gene("CFTR", ["OLDNAME", "OLDNAME"])],
        )
    # Aliases must be stripped uppercase symbols.
    with pytest.raises(ValidationError, match="uppercase"):
        CarrierPanel(
            name="x", version="1", notes="x", genes=[_gene("CFTR", ["oldname"])]
        )
    with pytest.raises(ValidationError, match="non-empty"):
        CarrierPanel(name="x", version="1", notes="x", genes=[_gene("CFTR", [" "])])
    # An alias colliding with a *later* canonical symbol is caught too.
    with pytest.raises(ValidationError, match="ABCGENE"):
        CarrierPanel(
            name="x",
            version="1",
            notes="x",
            genes=[
                _gene("CFTR", ["ABCGENE"]),
                _gene("ABCGENE", []),
            ],
        )


def _finding(gene: str, *, artifact: str | None = None) -> ClinicalFinding:
    return ClinicalFinding(
        gene=gene,
        chrom="1",
        pos=100,
        ref="A",
        alt="G",
        genotype="0/1",
        zygosity="heterozygous",
        clinical_significance="Pathogenic",
        origin=GenotypeOrigin.MEASURED,
        artifact_reason=artifact,
    )


def test_count_coverage_separates_assayed_imputed_and_uncovered_sites(tmp_path: Path):
    clinvar = write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 100,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
            {
                "chrom": "1",
                "pos": 300,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "criteria_provided,_single_submitter",
                },
            },
            {
                "chrom": "1",
                "pos": 400,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "HBB:2",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": (0, 1)}],
        contigs=("1",),
    )
    imputed = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.9,), "IMP": True},
            }
        ],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )
    rows = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=measured,
        imputed=imputed,
        panel=_panel(),
        findings=[_finding("CFTR"), _finding("HBB", artifact="implausible")],
    )
    cftr, hbb, smn1 = rows
    assert (cftr.sites_total, cftr.assayed, cftr.imputed, cftr.not_covered) == (
        2,
        1,
        1,
        0,
    )
    assert (hbb.sites_total, hbb.assayed, hbb.imputed, hbb.not_covered) == (1, 0, 0, 1)
    assert cftr.findings == 1 and hbb.findings == 0
    assert smn1.sites_total is None and smn1.note == "copy number is not measured"


def test_coverage_note_fills_source_kind(tmp_path: Path):
    panel = CarrierPanel(
        name="x",
        version="1",
        notes="x",
        genes=[
            CarrierGene(
                gene="CFTR",
                condition="x",
                inheritance="AR",
                callable=True,
                note="{platform_noun_cap} carries only a small subset.",
            ),
        ],
    )
    clinvar = write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 100,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            }
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    row = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=None,
        imputed=None,
        panel=panel,
        source_kind=SourceKind.WGS,
    )[0]
    assert row.note == "The sequencing carries only a small subset."
    assert "array" not in row.note.lower()
    assert "chip" not in row.note.lower()


def test_low_dr2_is_not_coverage_and_missing_imputation_is_zero(tmp_path: Path):
    clinvar = write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    imputed = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.79,), "IMP": True},
            }
        ],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )
    row = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=None,
        imputed=imputed,
        panel=_panel(),
    )[0]
    assert (row.assayed, row.imputed, row.not_covered) == (0, 0, 1)
    rows = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=None,
        imputed=None,
        panel=_panel(),
    )
    assert all(r.imputed == 0 for r in rows if r.callable)


def test_assayed_wins_when_site_is_in_both_vcfs(tmp_path: Path):
    clinvar = write_vcf(
        tmp_path / "c.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 100,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            }
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    rec = {"chrom": "1", "pos": 100, "ref": "A", "alt": "G", "gt": (0, 1)}
    measured = write_vcf(tmp_path / "m.vcf.gz", [rec], contigs=("1",))
    imputed = write_vcf(
        tmp_path / "i.vcf.gz",
        [dict(rec, info={"DR2": (0.99,), "IMP": True})],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )
    row = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=measured,
        imputed=imputed,
        panel=_panel(),
    )[0]
    assert (row.assayed, row.imputed, row.not_covered) == (1, 0, 0)


def test_carrier_coverage_rejects_inconsistent_buckets():
    with pytest.raises(ValidationError):
        CarrierCoverage(
            gene="CFTR",
            condition="x",
            inheritance="AR",
            callable=True,
            note="x",
            sites_total=2,
            assayed=1,
            imputed=1,
            not_covered=1,
        )
    with pytest.raises(ValidationError):
        CarrierCoverage(
            gene="SMN1",
            condition="x",
            inheritance="AR",
            callable=False,
            note="x",
            sites_total=0,
        )


def _alias_panel() -> CarrierPanel:
    return CarrierPanel(
        name="alias panel",
        version="1",
        notes="tests",
        genes=[
            CarrierGene(
                gene="GBA1",
                aliases=["GBA"],
                condition="Gaucher disease",
                inheritance="AR",
                callable=True,
                note="coverage",
            ),
            CarrierGene(
                gene="SMN1",
                condition="Spinal muscular atrophy",
                inheritance="AR",
                callable=False,
                note="copy number is not measured",
            ),
        ],
    )


def test_clinvar_records_under_an_alias_count_on_the_canonical_row(tmp_path: Path):
    """A ClinVar record labelled GENEINFO=GBA (the old symbol) is reported
    under the panel's current symbol GBA1, for both sites and findings."""
    clinvar = write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            # GENEINFO names only the alias.
            {
                "chrom": "1",
                "pos": 100,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "GBA:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
            # This record names both the alias and the current symbol: one position.
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "GBA1:1|GBA:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
            # Current symbol directly.
            {
                "chrom": "1",
                "pos": 300,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "GBA1:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    rows = count_coverage(
        clinvar_vcf=clinvar,
        min_stars=2,
        min_dr2=0.8,
        genotyped=None,
        imputed=None,
        panel=_alias_panel(),
        findings=[_finding("GBA")],
    )
    gba1 = rows[0]
    assert gba1.gene == "GBA1"
    assert gba1.sites_total == 3
    assert gba1.findings == 1


def test_zero_match_warning_fires_for_callable_genes_only(tmp_path: Path, caplog):
    """A callable gene whose symbol and aliases match no ClinVar record at
    all is loud. Raw GENEINFO presence counts, so a matched record that
    fails the pathogenicity or review-star filter does not warn; neither
    does a non-callable gene."""
    clinvar = write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            # Matches CFTR and is a real pathogenic site.
            {
                "chrom": "1",
                "pos": 100,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
            # Matches CFTR by raw GENEINFO only: fails the review-star filter.
            {
                "chrom": "1",
                "pos": 200,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "criteria_provided,_single_submitter",
                },
            },
            # Matches CFTR by raw GENEINFO only: not pathogenic.
            {
                "chrom": "1",
                "pos": 300,
                "ref": "A",
                "alt": "G",
                "info": {
                    "GENEINFO": "CFTR:1",
                    "CLNSIG": "Benign",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                },
            },
        ],
        contigs=("1",),
        info_lines=CLINVAR_INFO_LINES,
        sample=None,
    )
    panel = CarrierPanel(
        name="warn panel",
        version="1",
        notes="tests",
        genes=[
            CarrierGene(
                gene="CFTR",
                condition="Cystic fibrosis",
                inheritance="AR",
                callable=True,
                note="coverage",
            ),
            CarrierGene(
                gene="OLDSYM1",
                aliases=["OLDSYM"],
                condition="Renamed disease",
                inheritance="AR",
                callable=True,
                note="coverage",
            ),
            CarrierGene(
                gene="SMN1",
                condition="Spinal muscular atrophy",
                inheritance="AR",
                callable=False,
                note="copy number is not measured",
            ),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="gene_analyser.carrier"):
        rows = count_coverage(
            clinvar_vcf=clinvar,
            min_stars=2,
            min_dr2=0.8,
            genotyped=None,
            imputed=None,
            panel=panel,
        )
    warnings_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "OLDSYM1" in warnings_text and "OLDSYM" in warnings_text
    assert "CFTR" not in warnings_text
    assert "SMN1" not in warnings_text
    # The warning does not change the accounting itself.
    cftr = next(r for r in rows if r.gene == "CFTR")
    assert cftr.sites_total == 1
    oldsym = next(r for r in rows if r.gene == "OLDSYM1")
    assert oldsym.sites_total == 0


def test_no_warning_when_no_local_clinvar_vcf(tmp_path, caplog):
    """Absence cannot be established without a ClinVar VCF to scan."""
    with caplog.at_level(logging.WARNING, logger="gene_analyser.carrier"):
        count_coverage(
            clinvar_vcf=tmp_path / "missing.vcf.gz",
            min_stars=2,
            min_dr2=0.8,
            genotyped=None,
            imputed=None,
            panel=_alias_panel(),
        )
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

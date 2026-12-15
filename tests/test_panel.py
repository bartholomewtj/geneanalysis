"""Stage tests for the genome panel (#32)."""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser.catalogue import CatalogueEntry, Grch38
from gene_analyser.models import Category, PanelStatus, SourceKind
from gene_analyser.panel import _align, _index_sites, _score_snp, _Site, score
from tests.conftest import IMPUTED_INFO_LINES, write_text_vcf, write_vcf


def _imputed_vcf(
    path: Path, *, pos: int = 1000, dr2: float = 0.95, gt=(0, 1), imp=True
) -> Path:
    info = {"DR2": (dr2,)}
    if imp:
        info["IMP"] = True
    return write_vcf(
        path,
        [{"chrom": "1", "pos": pos, "ref": "A", "alt": "G", "gt": gt, "info": info}],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )


def _entry(**kwargs) -> CatalogueEntry:
    data = {
        "id": "rsTEST",
        "name": "Test variant",
        "gene": "TEST",
        "category": Category.HEART_BLOOD,
        "tier": "supported",
        "citation": "a paper",
        "grch38": Grch38(chrom="1", pos=1000, ref="A", alt="G"),
        "genotypes": {
            "0/0": "no copies",
            "0/1": "one copy",
            "1/1": "two copies",
        },
    }
    data.update(kwargs)
    if "grch38" in kwargs and isinstance(kwargs["grch38"], dict):
        data["grch38"] = Grch38.model_validate(kwargs["grch38"])
    return CatalogueEntry.model_validate(data)


def test_alt_dot_is_assayed_homref(tmp_path: Path):
    vcf = write_text_vcf(
        tmp_path / "s.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": ".",
                "gt": "0/0",
                "id": "rsTEST",
            }
        ],
    )
    index = _index_sites(vcf)
    finding = _score_snp(_entry(), index, inferred_sex=None, gnomad=None)
    assert finding.status is PanelStatus.MEASURED
    assert finding.genotype == "0/0"
    assert "no copies" in finding.interpretation


def test_story_fields_reach_the_finding(tmp_path: Path):
    entry = _entry(
        function="Gene function",
        story="Paper finding",
        topics=["fitness"],
        noteworthy_genotypes=["0/1"],
    )
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "id": "rsTEST",
            }
        ],
    )
    finding = _score_snp(entry, _index_sites(vcf), inferred_sex=None, gnomad=None)
    assert finding.function == "Gene function"
    assert finding.story == "Paper finding"
    assert finding.topics == ["fitness"]
    assert finding.noteworthy_genotypes == ["0/1"]


def test_story_fields_survive_not_on_chip(tmp_path: Path):
    entry = _entry(function="Gene function", story="Paper finding")
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 1)}],
    )
    finding = _score_snp(entry, _index_sites(vcf), inferred_sex=None, gnomad=None)
    assert finding.status is PanelStatus.NOT_ON_CHIP
    assert finding.function == "Gene function"


def test_missing_site_is_not_on_chip(tmp_path: Path):
    vcf = write_text_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": "0/1"}],
    )
    index = _index_sites(vcf)
    finding = _score_snp(_entry(), index, inferred_sex=None, gnomad=None)
    assert finding.status is PanelStatus.NOT_ON_CHIP
    assert "not on this chip" in finding.interpretation


def test_het_resolves_to_catalogue_text(tmp_path: Path):
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "id": "rsTEST",
            }
        ],
    )
    index = _index_sites(vcf)
    finding = _score_snp(_entry(), index, inferred_sex=None, gnomad=None)
    assert finding.status is PanelStatus.MEASURED
    assert finding.genotype == "0/1"
    assert finding.interpretation == "one copy"


def test_composite_unresolved_names_the_missing_member(tmp_path: Path, monkeypatch):
    """APOE-shaped: one member present, one absent → unresolved, names the gap."""
    from gene_analyser import panel as panel_mod
    from gene_analyser.catalogue import CatalogueEntry

    present = CatalogueEntry.model_validate(
        {
            "id": "rs7412",
            "name": "APOE rs7412",
            "gene": "APOE",
            "category": "brain_nervous",
            "tier": "supported",
            "citation": "Corder 1994",
            "grch38": {"chrom": "19", "pos": 44908822, "ref": "C", "alt": "T"},
            "genotypes": {"0/0": "no e2", "0/1": "one e2", "1/1": "two e2"},
        }
    )
    missing = CatalogueEntry.model_validate(
        {
            "id": "rs429358",
            "name": "APOE rs429358",
            "gene": "APOE",
            "category": "brain_nervous",
            "tier": "supported",
            "citation": "Corder 1993",
            "grch38": {"chrom": "19", "pos": 44908684, "ref": "T", "alt": "C"},
            "genotypes": {"0/0": "no e4", "0/1": "one e4", "1/1": "two e4"},
        }
    )
    composite = CatalogueEntry.model_validate(
        {
            "id": "apoe",
            "kind": "composite",
            "name": "APOE haplotype",
            "gene": "APOE",
            "category": "brain_nervous",
            "tier": "supported",
            "citation": "Corder 1993",
            "members": ["rs429358", "rs7412"],
            "genotypes": {
                "TT+CC": "e3/e3",
                "unresolved": "APOE could not be determined: {missing} {not_covered}.",
            },
        }
    )
    monkeypatch.setattr(panel_mod, "validate", lambda: [missing, present, composite])
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "19", "pos": 44908822, "ref": "C", "alt": "T", "gt": (0, 0)}],
        contigs=("19",),
    )
    findings = {f.id: f for f in score(vcf)}
    assert findings["apoe"].status is PanelStatus.UNRESOLVED
    assert "rs429358" in findings["apoe"].interpretation
    assert "not on this chip" in findings["apoe"].interpretation
    assert findings["rs7412"].status is PanelStatus.MEASURED
    assert findings["rs429358"].status is PanelStatus.NOT_ON_CHIP


def test_male_x_het_is_an_artifact(tmp_path: Path):
    entry = _entry(
        id="rsX",
        grch38={"chrom": "X", "pos": 1000, "ref": "A", "alt": "G"},
        genotypes={
            "0/0": "diploid ref",
            "0/1": "diploid het",
            "1/1": "diploid alt",
            "0": "hap ref",
            "1": "hap alt",
        },
    )
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "X", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        contigs=("X",),
    )
    index = _index_sites(vcf)
    finding = _score_snp(entry, index, inferred_sex="male", gnomad=None)
    assert finding.status is PanelStatus.ARTIFACT
    assert "heterozygous" in finding.interpretation.lower()


def test_implausible_supported_hom_is_artifact(tmp_path: Path):
    from gene_analyser.clinvar import MIN_PLAUSIBLE_HOMOZYGOTE_AF

    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (1, 1)}],
    )
    index = _index_sites(vcf)

    class FakeGnomad:
        def lookup(self, chrom, pos, ref, alt):
            from gene_analyser.gnomad import PopulationFrequency

            return PopulationFrequency(
                af=MIN_PLAUSIBLE_HOMOZYGOTE_AF / 10,
                an=100_000,
                nhomalt=None,
                label="test",
            )

        def close(self):
            pass

    finding = _score_snp(_entry(), index, inferred_sex=None, gnomad=FakeGnomad())
    assert finding.status is PanelStatus.ARTIFACT
    assert finding.artifact_reason


def test_imputed_only_site_is_imputed_with_dr2(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz")
    finding = score(measured, imputed_vcf=imputed, settings=None)[0]
    assert finding.status is PanelStatus.IMPUTED
    assert finding.tier == "preliminary"
    assert finding.dr2 == pytest.approx(0.95)
    assert "one copy" in finding.interpretation


def test_imputed_below_the_floor_stays_not_on_chip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz", dr2=0.5)
    finding = score(measured, imputed_vcf=imputed)[0]
    assert finding.status is PanelStatus.NOT_ON_CHIP
    assert "0.80" in finding.interpretation and "imputed" in finding.interpretation
    assert finding.dr2 == pytest.approx(0.5)


def test_measured_wins_over_imputed(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz", gt=(1, 1), dr2=0.99)
    finding = score(measured, imputed_vcf=imputed)[0]
    assert finding.status is PanelStatus.MEASURED
    assert finding.genotype == "0/0"
    assert finding.dr2 is None


def test_directly_typed_site_in_the_imputed_vcf_is_measured(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz", imp=False)
    finding = score(measured, imputed_vcf=imputed)[0]
    assert finding.status is PanelStatus.MEASURED


def test_composite_with_one_imputed_member_is_unresolved(tmp_path: Path, monkeypatch):
    from gene_analyser import panel as panel_mod

    present = _entry(
        id="rsA", name="A", grch38={"chrom": "1", "pos": 1000, "ref": "A", "alt": "G"}
    )
    inferred = _entry(
        id="rsB", name="B", grch38={"chrom": "1", "pos": 1100, "ref": "A", "alt": "G"}
    )
    composite = _entry(
        id="combo",
        name="Combo",
        kind="composite",
        members=["rsA", "rsB"],
        genotypes={"0/1+0/1": "combined", "unresolved": "missing {missing}"},
    )
    monkeypatch.setattr(panel_mod, "validate", lambda: [present, inferred, composite])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 1000, "ref": "A", "alt": "G", "gt": (0, 1)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz", pos=1100)
    findings = {f.id: f for f in score(measured, imputed_vcf=imputed)}
    assert findings["combo"].status is PanelStatus.UNRESOLVED
    assert findings["combo"].genotype is None
    assert "rsB imputed, not measured" in findings["combo"].interpretation
    assert findings["rsA"].status is PanelStatus.MEASURED
    assert findings["rsB"].status is PanelStatus.IMPUTED


def test_imputed_only_site_tier_is_capped_below_supported(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "gene_analyser.panel.validate",
        lambda: [
            _entry(
                id="rs1",
                tier="supported",
                grch38={"chrom": "1", "pos": 1000, "ref": "A", "alt": "G"},
            ),
            _entry(
                id="rs2",
                tier="curiosity",
                grch38={"chrom": "1", "pos": 2000, "ref": "A", "alt": "G"},
            ),
        ],
    )
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.95,), "IMP": True},
            },
            {
                "chrom": "1",
                "pos": 2000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.95,), "IMP": True},
            },
        ],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )
    findings = {f.id: f for f in score(measured, imputed_vcf=imputed)}
    assert findings["rs1"].status is PanelStatus.IMPUTED
    assert findings["rs1"].tier == "preliminary"
    assert findings["rs2"].status is PanelStatus.IMPUTED
    assert findings["rs2"].tier == "curiosity"


def test_imputed_pgx_and_carrier_snps_are_refused(tmp_path: Path, monkeypatch):
    pgx_entry = _entry(
        id="rsPGX",
        name="PGx SNP",
        category=Category.MEDICATIONS,
        grch38={"chrom": "1", "pos": 1000, "ref": "A", "alt": "G"},
    )
    carrier_entry = _entry(
        id="rsCarrier",
        name="Carrier SNP",
        category=Category.CARRIER_FAMILY,
        grch38={"chrom": "1", "pos": 2000, "ref": "A", "alt": "G"},
    )
    pgx_below = _entry(
        id="rsPGXBelow",
        name="PGx Below",
        category=Category.MEDICATIONS,
        grch38={"chrom": "1", "pos": 3000, "ref": "A", "alt": "G"},
    )
    monkeypatch.setattr(
        "gene_analyser.panel.validate", lambda: [pgx_entry, carrier_entry, pgx_below]
    )
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.95,), "IMP": True},
            },
            {
                "chrom": "1",
                "pos": 2000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.95,), "IMP": True},
            },
            {
                "chrom": "1",
                "pos": 3000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "info": {"DR2": (0.50,), "IMP": True},
            },
        ],
        contigs=("1",),
        info_lines=IMPUTED_INFO_LINES,
    )
    findings = {f.id: f for f in score(measured, imputed_vcf=imputed)}
    assert findings["rsPGX"].status is PanelStatus.NOT_ON_CHIP
    assert findings["rsPGX"].interpretation == "PGx SNP was not on this chip."
    assert findings["rsPGX"].dr2 is None
    assert findings["rsCarrier"].status is PanelStatus.NOT_ON_CHIP
    assert findings["rsCarrier"].interpretation == "Carrier SNP was not on this chip."
    assert findings["rsCarrier"].dr2 is None
    assert findings["rsPGXBelow"].status is PanelStatus.NOT_ON_CHIP
    assert findings["rsPGXBelow"].interpretation == "PGx Below was not on this chip."
    assert findings["rsPGXBelow"].dr2 is None


def test_apoe_composite_with_imputed_member_is_unresolved(tmp_path: Path, monkeypatch):
    from gene_analyser import panel as panel_mod

    rs429358 = _entry(
        id="rs429358",
        name="APOE rs429358",
        category=Category.BRAIN_NERVOUS,
        grch38={"chrom": "19", "pos": 44908684, "ref": "T", "alt": "C"},
    )
    rs7412 = _entry(
        id="rs7412",
        name="APOE rs7412",
        category=Category.BRAIN_NERVOUS,
        grch38={"chrom": "19", "pos": 44908822, "ref": "C", "alt": "T"},
    )
    apoe = _entry(
        id="apoe",
        name="APOE haplotype",
        kind="composite",
        category=Category.BRAIN_NERVOUS,
        members=["rs429358", "rs7412"],
        genotypes={
            "TT+CC": "e3/e3",
            "unresolved": "APOE could not be determined: {missing} {not_covered}.",
        },
    )
    monkeypatch.setattr(panel_mod, "validate", lambda: [rs429358, rs7412, apoe])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "19", "pos": 44908822, "ref": "C", "alt": "T", "gt": (0, 0)}],
        contigs=("19",),
    )
    imputed = write_vcf(
        tmp_path / "imputed.vcf.gz",
        [
            {
                "chrom": "19",
                "pos": 44908684,
                "ref": "T",
                "alt": "C",
                "gt": (0, 0),
                "info": {"DR2": (0.95,), "IMP": True},
            }
        ],
        contigs=("19",),
        info_lines=IMPUTED_INFO_LINES,
    )
    findings = {f.id: f for f in score(measured, imputed_vcf=imputed)}
    assert findings["rs7412"].status is PanelStatus.MEASURED
    assert findings["rs429358"].status is PanelStatus.IMPUTED
    assert findings["apoe"].status is PanelStatus.UNRESOLVED
    assert findings["apoe"].genotype is None
    assert "rs429358 imputed, not measured" in findings["apoe"].interpretation


def test_no_imputed_vcf_is_unchanged(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    a = score(measured)
    b = score(measured, imputed_vcf=None)
    assert [f.model_dump(mode="json") for f in a] == [
        f.model_dump(mode="json") for f in b
    ]
    assert all(f.dr2 is None for f in a)


def test_ancestry_exempt_subfloor_site_is_not_scored(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("gene_analyser.panel.validate", lambda: [_entry()])
    measured = write_vcf(
        tmp_path / "measured.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": (0, 0)}],
        contigs=("1",),
    )
    imputed = _imputed_vcf(tmp_path / "imputed.vcf.gz", dr2=0.3)
    assert score(measured, imputed_vcf=imputed)[0].status is PanelStatus.NOT_ON_CHIP


def test_missing_site_wgs_does_not_say_chip(tmp_path: Path):
    vcf = write_text_vcf(
        tmp_path / "s.vcf.gz",
        [{"chrom": "1", "pos": 9999, "ref": "A", "alt": "G", "gt": "0/1"}],
    )
    finding = _score_snp(
        _entry(),
        _index_sites(vcf),
        inferred_sex=None,
        gnomad=None,
        source_kind=SourceKind.WGS,
    )
    assert finding.status is PanelStatus.NOT_ON_CHIP
    assert "chip" not in finding.interpretation.lower()
    assert "array" not in finding.interpretation.lower()
    assert "not present in this genome data" in finding.interpretation


def test_measured_copy_fills_input_noun(tmp_path: Path):
    entry = _entry(
        genotypes={
            "0/0": "no copies",
            "0/1": "{input_noun_cap} is not that blood test.",
            "1/1": "two copies",
        }
    )
    vcf = write_vcf(
        tmp_path / "s.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "gt": (0, 1),
                "id": "rsTEST",
            }
        ],
    )
    finding = _score_snp(
        entry,
        _index_sites(vcf),
        inferred_sex=None,
        gnomad=None,
        source_kind=SourceKind.WGS,
    )
    assert finding.interpretation == "This genome is not that blood test."


def test_align_swaps_inverted_alleles():
    entry = _entry()
    site = _Site(ref="G", alt="A", gt=(0, 0), chrom="1")
    aligned = _align(entry, site)
    assert aligned is not None
    ref, alt, gt = aligned
    assert ref == "A" and alt == "G"
    assert gt == (1, 1)

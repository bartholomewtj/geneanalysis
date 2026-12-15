"""`gene-analyser lookup` (issue #70 item 1).

Everything here is offline and synthetic. The four cases the issue names --
assayed hit, imputed hit with DR2 shown, absent site, rsID unknown to any
source -- each get a test, plus the ClinVar and PharmCAT annotations and the
CLI command itself.

Real rsIDs from the catalogue are used only where a *position* has to come
from the catalogue (rs429358, APOE; rs7412, APOE), because that is the point
being tested. The genotypes attached to them are made up.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gene_analyser import cli
from gene_analyser.config import Settings
from gene_analyser.lookup import (
    NOT_ASSAYED_NOT_IMPUTED,
    POSITION_UNKNOWN,
    format_all,
    lookup,
)
from gene_analyser.models import Category as CatalogueCategory
from gene_analyser.models import PanelFinding, PanelStatus, PgxFinding, Provenance

from .conftest import write_vcf

APOE_E4 = "rs429358"  # catalogue: chr19:44908684 T>C
APOE_E2 = "rs7412"  # catalogue: chr19:44908822 C>T


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


@pytest.fixture
def sample_dir(settings: Settings) -> Path:
    out = settings.sample_dir("s")
    out.mkdir(parents=True)
    (out / "provenance.json").write_text(
        Provenance(sample_id="s", source="23andMe").model_dump_json(), encoding="utf-8"
    )
    # The array read two sites: a made-up rsID and an rsID nothing else knows.
    write_vcf(
        out / "genotyped.grch38.vcf.gz",
        [
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "G",
                "alt": "A",
                "id": "rs100000001",
                "gt": (0, 1),
            },
            {
                "chrom": "1",
                "pos": 2000,
                "ref": "C",
                "alt": "T",
                "id": "rs100000002",
                "gt": (1, 1),
            },
        ],
        contigs=("1", "19"),
    )
    return out


def _write_imputed(out: Path, records: list[dict]) -> Path:
    return write_vcf(
        out / "imputed.grch38.vcf.gz",
        records,
        contigs=("chr1", "chr19"),
        info_lines=(
            '##INFO=<ID=DR2,Number=A,Type=Float,Description="Dosage R-Squared">',
            '##INFO=<ID=IMP,Number=0,Type=Flag,Description="Imputed marker">',
        ),
    )


class TestProvenance:
    def test_assayed_hit(self, sample_dir, settings):
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.provenance == "assayed"
        assert item.genotype == "G/A"
        assert (item.chrom, item.pos, item.position_source) == ("1", 1000, "array")

    def test_imputed_hit_shows_dr2(self, sample_dir, settings):
        """Position comes from the catalogue (Beagle IDs are chr:pos:ref:alt,
        so the imputed file cannot be searched by rsID); the genotype and its
        DR2 come from the imputed VCF."""
        _write_imputed(
            sample_dir,
            [
                {
                    "chrom": "chr19",
                    "pos": 44908684,
                    "ref": "T",
                    "alt": "C",
                    "id": "19:44908684:T:C",
                    "gt": (0, 1),
                    "info": {"DR2": 0.93, "IMP": True},
                }
            ],
        )
        (item,) = lookup([APOE_E4], sample_dir, settings)
        assert item.position_source == "catalogue"
        assert item.genotype == "T/C"
        assert item.provenance == "imputed (DR2=0.93)"
        assert "DR2=0.93" in format_all([item])

    def test_site_carried_through_the_imputed_file_is_not_called_imputed(
        self, sample_dir, settings
    ):
        """Beagle interleaves observed sites (no IMP flag) with inferred ones."""
        _write_imputed(
            sample_dir,
            [
                {
                    "chrom": "chr19",
                    "pos": 44908684,
                    "ref": "T",
                    "alt": "C",
                    "gt": (0, 0),
                    "info": {"DR2": 1.0},
                }
            ],
        )
        (item,) = lookup([APOE_E4], sample_dir, settings)
        assert item.provenance.startswith("assayed")
        assert "imputed (" not in item.provenance

    def test_absent_site_is_a_first_class_answer(self, sample_dir, settings):
        """Known position, no genotype anywhere: said explicitly, never
        rendered as reference."""
        _write_imputed(sample_dir, [])
        (item,) = lookup([APOE_E2], sample_dir, settings)
        assert item.pos == 44908822
        assert item.genotype is None
        assert item.provenance == NOT_ASSAYED_NOT_IMPUTED
        text = format_all([item])
        assert "not observed" in text
        assert "C/C" not in text  # the reference genotype must not be invented

    def test_absent_site_without_imputation_says_so(self, sample_dir, settings):
        (item,) = lookup([APOE_E2], sample_dir, settings)
        assert item.provenance == NOT_ASSAYED_NOT_IMPUTED
        assert any("imputation has not been run" in n for n in item.notes)

    def test_rsid_unknown_to_every_source(self, sample_dir, settings):
        (item,) = lookup(["rs999999999"], sample_dir, settings)
        assert item.pos is None
        assert item.provenance == POSITION_UNKNOWN
        text = format_all([item])
        assert "unknown position" in text
        assert "not looked up (position unknown)" in text

    def test_multiple_rsids_keep_the_order_asked(self, sample_dir, settings):
        items = lookup(["rs999999999", "rs100000001", APOE_E2], sample_dir, settings)
        assert [i.rsid for i in items] == ["rs999999999", "rs100000001", APOE_E2]

    def test_no_call_on_the_array_is_not_reference(self, sample_dir, settings):
        write_vcf(
            sample_dir / "genotyped.grch38.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "G",
                    "alt": "A",
                    "id": "rs100000001",
                    "gt": (None, None),
                }
            ],
        )
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.genotype is None
        assert "no call" in item.provenance


class TestAnnotations:
    def test_clinvar_hit_says_whether_the_alt_is_carried(self, sample_dir, settings):
        settings.clinvar_vcf.parent.mkdir(parents=True)
        write_vcf(
            settings.clinvar_vcf,
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "G",
                    "alt": "A",
                    "id": "12345",
                    "info": {
                        "CLNSIG": "Pathogenic",
                        "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                        "GENEINFO": "TESTGENE:1",
                        "CLNDN": "Made_up_condition",
                    },
                }
            ],
            sample=None,
            info_lines=(
                '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="x">',
                '##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="x">',
                '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="x">',
                '##INFO=<ID=CLNDN,Number=.,Type=String,Description="x">',
            ),
        )
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.clinvar and item.clinvar[0].significance == "Pathogenic"
        assert item.clinvar[0].stars == 2
        assert item.clinvar[0].carried is True
        text = format_all([item])
        assert "Pathogenic (2★) TESTGENE, ALT A carried" in text
        assert "— inheritance: not recorded" in text
        assert "ClinVar 12345" in text

    def test_missing_clinvar_file_is_stated_not_silent(self, sample_dir, settings):
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.clinvar is None
        assert "ClinVar not consulted" in format_all([item])

    def test_no_clinvar_record_at_position(self, sample_dir, settings):
        settings.clinvar_vcf.parent.mkdir(parents=True)
        write_vcf(settings.clinvar_vcf, [], sample=None)
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.clinvar == []
        assert "no record at this position" in format_all([item])

    def test_pharmcat_context_from_match_json(self, sample_dir, settings):
        """A defining position PharmCAT read, and one it needed but did not
        have; the gene's own call comes from pgx.json."""
        pharmcat = sample_dir / "pharmcat"
        pharmcat.mkdir()
        (pharmcat / "pgx_ready.match.json").write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "gene": "CYP2C19",
                            "chromosome": "chr10",
                            "variants": [
                                {
                                    "position": 94761900,
                                    "rsid": "rs12248560",
                                    "vcfCall": "C/T",
                                }
                            ],
                            "matchData": {
                                "missingPositions": [
                                    {
                                        "chromosome": "chr10",
                                        "position": 94842866,
                                        "rsid": "rs4244285",
                                    }
                                ]
                            },
                        }
                    ]
                }
            )
        )
        (sample_dir / "pgx.json").write_text(
            json.dumps(
                [
                    PgxFinding(
                        gene="CYP2C19",
                        diplotype="*1/*17",
                        phenotype="Rapid Metabolizer",
                    ).model_dump(mode="json")
                ]
            )
        )
        seen, missing = lookup(["rs12248560", "rs4244285"], sample_dir, settings)
        assert seen.pgx.gene == "CYP2C19" and seen.pgx.pharmcat_call == "C/T"
        assert seen.position_source == "PharmCAT" and seen.pos == 94761900
        assert missing.pgx.pharmcat_call is None
        text = format_all([seen, missing])
        assert "PharmCAT saw C/T; CYP2C19: *1/*17 Rapid Metabolizer" in text
        assert "PharmCAT needed this position and it was missing" in text

    def test_catalogue_entry_and_panel_finding(self, sample_dir, settings):
        (sample_dir / "panel.json").write_text(
            json.dumps(
                [
                    PanelFinding(
                        id=APOE_E4,
                        name="APOE rs429358 (e4-defining)",
                        gene="APOE",
                        category=CatalogueCategory.BRAIN_NERVOUS,
                        tier="supported",
                        genotype="TT",
                        interpretation="Made-up interpretation.",
                        status=PanelStatus.MEASURED,
                        citation="x",
                        rsid=APOE_E4,
                    ).model_dump(mode="json")
                ]
            )
        )
        (item,) = lookup([APOE_E4], sample_dir, settings)
        assert item.catalogue is not None and item.catalogue.gene == "APOE"
        assert item.panel is not None
        text = format_all([item])
        assert "catalogue:  APOE rs429358 (e4-defining) (APOE), supported tier" in text
        assert "Made-up interpretation." in text

    def test_not_in_catalogue_is_stated(self, sample_dir, settings):
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert "not in the panel catalogue" in format_all([item])


class TestMtSampleQc:
    """One caveat line on MT rsIDs when the sample's MT reads are noisy (issue #229)."""

    NOISY_TEXT = (
        "This sample's mitochondrial reads carry 12 unexplained changes "
        "(5 amino-acid changing) against its haplogroup; that is the "
        "platform, not the person. Set aside."
    )

    def _write_haplogroups(self, sample_dir: Path, **fields) -> None:
        from gene_analyser.models import HaplogroupResult

        defaults = dict(mt_haplogroup="H1", mt_tool="Haplogrep")
        defaults.update(fields)
        (sample_dir / "haplogroups.json").write_text(
            HaplogroupResult(**defaults).model_dump_json(), encoding="utf-8"
        )

    def _mt_on_array(self, sample_dir: Path) -> None:
        write_vcf(
            sample_dir / "genotyped.grch38.vcf.gz",
            [
                {
                    "chrom": "1",
                    "pos": 1000,
                    "ref": "G",
                    "alt": "A",
                    "id": "rs100000001",
                    "gt": (0, 1),
                },
                {
                    "chrom": "MT",
                    "pos": 8993,
                    "ref": "T",
                    "alt": "C",
                    "id": "rsMT8993",
                    "gt": (1,),
                },
            ],
            contigs=("1", "19", "MT"),
        )

    def test_noisy_status_adds_one_note_to_mt_rsid(self, sample_dir, settings):
        self._mt_on_array(sample_dir)
        self._write_haplogroups(
            sample_dir,
            mt_found_polys=20,
            mt_private_mutations=12,
            mt_private_nonsynonymous=5,
            mt_qc_status="noisy",
        )
        (item,) = lookup(["rsMT8993"], sample_dir, settings)
        matches = [n for n in item.notes if self.NOISY_TEXT in n]
        assert len(matches) == 1
        text = format_all([item])
        assert text.count(self.NOISY_TEXT) == 1
        # The four provenance states are untouched.
        assert item.provenance == "assayed"

    def test_ok_status_adds_no_note(self, sample_dir, settings):
        self._mt_on_array(sample_dir)
        self._write_haplogroups(
            sample_dir,
            mt_found_polys=20,
            mt_private_mutations=1,
            mt_private_nonsynonymous=0,
            mt_qc_status="ok",
        )
        (item,) = lookup(["rsMT8993"], sample_dir, settings)
        assert item.notes == []

    def test_nuclear_rsid_gets_no_note_on_a_noisy_sample(self, sample_dir, settings):
        self._mt_on_array(sample_dir)
        self._write_haplogroups(
            sample_dir,
            mt_found_polys=20,
            mt_private_mutations=12,
            mt_private_nonsynonymous=5,
            mt_qc_status="noisy",
        )
        (item,) = lookup(["rs100000001"], sample_dir, settings)
        assert item.chrom == "1"
        assert item.notes == []


class TestCli:
    def test_lookup_command_prints_one_block_per_rsid(
        self, sample_dir, settings, monkeypatch
    ):
        monkeypatch.setattr(cli.settings, "data_dir", settings.data_dir)
        monkeypatch.setattr(cli.settings, "results_dir", settings.results_dir)
        result = CliRunner().invoke(
            cli.app, ["lookup", "rs100000001", "rs999999999", "-s", "s"]
        )
        assert result.exit_code == 0, result.output
        assert "rs100000001" in result.output
        assert "[assayed]" in result.output
        assert "unknown position" in result.output

    def test_lookup_without_a_run_fails_plainly(self, settings, monkeypatch):
        monkeypatch.setattr(cli.settings, "data_dir", settings.data_dir)
        monkeypatch.setattr(cli.settings, "results_dir", settings.results_dir)
        result = CliRunner().invoke(cli.app, ["lookup", "rs100000001", "-s", "nope"])
        assert result.exit_code == 1
        assert "provenance.json" in result.output

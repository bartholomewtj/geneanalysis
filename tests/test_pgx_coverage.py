"""Tests for the star-allele coverage audit (issue #40).

PharmCAT assigns a gene's reference star allele wherever nothing observed
contradicts it. The audit reads PharmCAT's own coverage accounting --
`*.match.json` and `*.missing_pgx_var.vcf` -- and refuses any diplotype whose
defining positions were not all observed, so a partial-coverage call never
reaches the report looking like a confident result.

Synthetic fixtures only, per CLAUDE.md: every match.json and
missing_pgx_var.vcf here is hand-written into `tmp_path`. Never read `data/`
or `results/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pysam
import pytest

from gene_analyser import pgx
from gene_analyser.config import Settings

from .conftest import write_text_vcf

MISSING_VCF_HEADER = [
    "##fileformat=VCFv4.2",
    '##INFO=<ID=PX,Number=.,Type=String,Description="Gene">',
    '##INFO=<ID=POI,Number=0,Type=Flag,Description="Position of Interest but '
    'not part of an allele definition">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tMissing",
]


def write_match_json(
    tmp_path: Path, gene_calls: list[dict], *, name="sample.match.json"
) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"metadata": {}, "results": gene_calls}))
    return path


def write_missing_pgx_vcf(
    tmp_path: Path,
    rows: list[str],
    *,
    name: str = "sample.missing_pgx_var.vcf",
    bgzip: bool = False,
) -> Path:
    content = "\n".join(MISSING_VCF_HEADER + rows) + "\n"
    if bgzip:
        plain = tmp_path / (name + ".plain")
        plain.write_text(content)
        path = tmp_path / (name + ".gz")
        pysam.tabix_compress(str(plain), str(path), force=True)
        plain.unlink()
        return path
    path = tmp_path / name
    path.write_text(content)
    return path


def gene_call(
    gene: str,
    *,
    chromosome: str = "chr10",
    variants: list[dict] | None = None,
    missing_positions: list[dict] | None = None,
    variants_of_interest: list[dict] | None = None,
) -> dict:
    return {
        "gene": gene,
        "chromosome": chromosome,
        "variants": variants or [],
        "variantsOfInterest": variants_of_interest or [],
        "matchData": {"missingPositions": missing_positions or []},
    }


def variant(
    pos: int, rsid: str = ".", call: str | None = "C/T", chrom: str = "chr10"
) -> dict:
    return {"position": pos, "chromosome": chrom, "rsid": rsid, "vcfCall": call}


def missing_position(pos: int, rsid: str = ".", chrom: str = "chr10") -> dict:
    return {
        "chromosome": chrom,
        "position": pos,
        "rsid": rsid,
        "ref": "A",
        "alts": ["G"],
    }


class TestReadMatchCoverage:
    def test_counts_observed_and_missing_positions(self, tmp_path):
        path = write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100), variant(200)],
                    missing_positions=[missing_position(300)],
                )
            ],
        )
        coverage = pgx.read_match_coverage(path)
        observed, missing, labels = coverage["CYP2C19"]
        assert len(observed) == 2
        assert len(missing) == 1
        assert ("chr10", 300) in missing


class TestCompleteCoverage:
    def test_complete_gene_keeps_diplotype(self, tmp_path):
        report = tmp_path / "sample.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "CYP2C19",
                                "sourceDiplotypes": [
                                    {
                                        "label": "*1/*2",
                                        "phenotypes": ["Intermediate Metabolizer"],
                                    }
                                ],
                            }
                        ]
                    }
                }
            )
        )
        write_match_json(
            tmp_path,
            [gene_call("CYP2C19", variants=[variant(100), variant(200)])],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        cyp2c19 = by_gene["CYP2C19"]
        assert cyp2c19.diplotype == "*1/*2"
        assert cyp2c19.uncallable_reason is None
        assert cyp2c19.defining_positions_missing == 0
        assert cyp2c19.defining_positions_total == 2


class TestRefusal:
    def _report_with_diplotype(self, tmp_path, *, cpic_level_a=True):
        drug = {
            "name": "clopidogrel",
            "source": "CPIC",
            "guidelines": [
                {
                    "source": "CPIC",
                    "cpicLevel": "A",
                    "annotations": [
                        {"drugRecommendation": "Reduce the starting dose."}
                    ],
                }
            ],
            "relatedGenes": ["CYP2C19"],
        }
        payload = {
            "genes": {
                "CPIC": [
                    {
                        "gene": "CYP2C19",
                        "sourceDiplotypes": [
                            {"label": "*2/*2", "phenotypes": ["Poor Metabolizer"]}
                        ],
                        "relatedDrugs": [drug],
                    }
                ]
            },
            "drugs": {"CPIC Guideline Annotation": {"clopidogrel": drug}},
        }
        report = tmp_path / "sample.report.json"
        report.write_text(json.dumps(payload))
        return report

    def test_missing_position_refuses_gene(self, tmp_path):
        report = self._report_with_diplotype(tmp_path)
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100)],
                    missing_positions=[missing_position(200, rsid="rs28399504")],
                )
            ],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        cyp2c19 = by_gene["CYP2C19"]
        assert cyp2c19.diplotype is None
        assert cyp2c19.phenotype is None
        assert cyp2c19.uncallable_reason is not None
        assert "1 of the 2 positions" in cyp2c19.uncallable_reason
        assert "rs28399504" in cyp2c19.uncallable_reason
        assert cyp2c19.defining_positions_missing == 1
        assert cyp2c19.defining_positions_total == 2

    def test_refused_gene_clears_dosing_advice(self, tmp_path):
        """Regression guard: `_attach_drugs` already attached recommendations and
        Level A drugs during `parse_report`. The audit must strip them."""
        report = self._report_with_diplotype(tmp_path)
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100)],
                    missing_positions=[missing_position(200)],
                )
            ],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        cyp2c19 = by_gene["CYP2C19"]
        assert cyp2c19.recommendations == []
        assert cyp2c19.cpic_level_a_drugs == []

    def test_refused_gene_keeps_drugs(self, tmp_path):
        report = self._report_with_diplotype(tmp_path)
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100)],
                    missing_positions=[missing_position(200)],
                )
            ],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        assert "clopidogrel" in by_gene["CYP2C19"].drugs

    @pytest.mark.parametrize("call", [None, "./."])
    def test_no_call_variant_counts_as_unobserved(self, tmp_path, call):
        coverage_gene = gene_call(
            "CYP2C19",
            variants=[variant(100, call=call), variant(200)],
        )
        path = write_match_json(tmp_path, [coverage_gene])
        observed, missing, _ = pgx.read_match_coverage(path)["CYP2C19"]
        assert ("chr10", 100) in missing
        assert ("chr10", 200) in observed

    def test_variants_of_interest_and_poi_do_not_count(self, tmp_path):
        # variantsOfInterest is not read by read_match_coverage at all.
        path = write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100)],
                    variants_of_interest=[variant(999, call=None)],
                )
            ],
        )
        observed, missing, _ = pgx.read_match_coverage(path)["CYP2C19"]
        assert len(observed) == 1
        assert len(missing) == 0

        # A POI-flagged row in missing_pgx_var.vcf must not cause a refusal.
        vcf = write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t999\trs1\tA\tG\t.\tPASS\tPX=CYP2C19;POI\tGT\t0|0"],
        )
        by_gene = pgx.read_missing_pgx_positions(vcf)
        assert by_gene == {}

    def test_placeholder_genotype_never_read_as_reference(self, tmp_path):
        """A gene appearing only in missing_pgx_var.vcf must be refused, not
        confirmed reference from its placeholder `0|0`."""
        report = self._report_with_diplotype(tmp_path)
        write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t500\trs28399504\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0"],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        cyp2c19 = by_gene["CYP2C19"]
        assert cyp2c19.diplotype is None
        assert cyp2c19.uncallable_reason is not None

    def test_vcf_only_uses_at_least_wording(self, tmp_path):
        write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t500\trs1\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0"],
        )
        coverage = pgx.gene_coverage(tmp_path)
        cov = coverage["CYP2C19"]
        assert cov.has_denominator is False
        assert cov.total is None
        reason = pgx.coverage_refusal_reason(cov)
        assert "At least 1 of the positions" in reason

    def test_px_names_multiple_genes(self, tmp_path):
        write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t500\trs1\tA\tG\t.\tPASS\tPX=CYP2C9,CYP2C19\tGT\t0|0"],
        )
        coverage = pgx.gene_coverage(tmp_path)
        assert coverage["CYP2C9"].missing == 1
        assert coverage["CYP2C19"].missing == 1

    def test_union_of_both_sources_dedupes_shared_position(self, tmp_path):
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[variant(100)],
                    missing_positions=[missing_position(200)],
                )
            ],
        )
        write_missing_pgx_vcf(
            tmp_path,
            [
                # Same position as match.json's missing one -- counted once.
                "chr10\t200\t.\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0",
                # A second, VCF-only missing position.
                "chr10\t300\t.\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0",
            ],
        )
        coverage = pgx.gene_coverage(tmp_path)
        cov = coverage["CYP2C19"]
        assert cov.missing == 2
        assert cov.has_denominator is True

    def test_contig_naming_resolves_to_the_same_site(self, tmp_path):
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    chromosome="10",
                    variants=[variant(100, chrom="10")],
                    missing_positions=[missing_position(200, chrom="10")],
                )
            ],
        )
        write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t200\t.\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0"],
        )
        coverage = pgx.gene_coverage(tmp_path)
        assert coverage["CYP2C19"].missing == 1


class TestGeneAbsentFromCoverage:
    def test_left_unchanged_when_not_in_coverage_data(self, tmp_path):
        report = tmp_path / "sample.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "CYP2C19",
                                "sourceDiplotypes": [
                                    {
                                        "label": "*1/*2",
                                        "phenotypes": ["Intermediate Metabolizer"],
                                    }
                                ],
                            }
                        ]
                    }
                }
            )
        )
        # match.json exists but has no GeneCall for CYP2C19.
        write_match_json(tmp_path, [gene_call("SLCO1B1", variants=[variant(1)])])
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        cyp2c19 = by_gene["CYP2C19"]
        assert cyp2c19.diplotype == "*1/*2"
        assert cyp2c19.defining_positions_total is None
        assert cyp2c19.defining_positions_missing is None


class TestExistingRefusalsUntouched:
    def test_structurally_uncallable_gene_keeps_its_reason(self, tmp_path):
        report = tmp_path / "sample.report.json"
        report.write_text(json.dumps({"genes": {"CPIC": []}}))
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2D6",
                    variants=[],
                    missing_positions=[missing_position(1)],
                )
            ],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        assert "copy number" in by_gene["CYP2D6"].uncallable_reason.lower()

    def test_pharmcat_no_call_gene_keeps_its_reason(self, tmp_path):
        report = tmp_path / "sample.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "CYP2C19",
                                "sourceDiplotypes": [
                                    {
                                        "label": "Unknown/Unknown",
                                        "phenotypes": ["No Result"],
                                    }
                                ],
                            }
                        ]
                    }
                }
            )
        )
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "CYP2C19",
                    variants=[],
                    missing_positions=[missing_position(1)],
                )
            ],
        )
        findings = pgx.analyse(
            tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
        )
        by_gene = {f.gene: f for f in findings}
        assert "no call" in by_gene["CYP2C19"].uncallable_reason.lower()
        assert "positions defining its alleles" in by_gene["CYP2C19"].uncallable_reason


class TestTaggedCallsSurviveAudit:
    def test_tagged_calls_unaffected_by_incomplete_coverage(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            pgx,
            "run_pharmcat",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")),
        )
        report = tmp_path / "sample.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "MT-RNR1",
                                "sourceDiplotypes": [
                                    {
                                        "label": "Unknown/Unknown",
                                        "phenotypes": ["No Result"],
                                    }
                                ],
                            }
                        ]
                    }
                }
            )
        )
        # match.json reports missing positions for MT-RNR1 and HLA-B -- the
        # coverage audit alone would refuse both.
        write_match_json(
            tmp_path,
            [
                gene_call(
                    "MT-RNR1",
                    chromosome="chrM",
                    variants=[],
                    missing_positions=[missing_position(1, chrom="chrM")],
                ),
                gene_call(
                    "HLA-B",
                    chromosome="chr6",
                    variants=[],
                    missing_positions=[missing_position(2, chrom="chr6")],
                ),
            ],
        )
        vcf = write_text_vcf(
            tmp_path / "geno.vcf.gz",
            [
                {
                    "chrom": "MT",
                    "pos": 1555,
                    "id": "rs267606617",
                    "ref": "A",
                    "alt": "G",
                    "gt": "0/1",
                },
                {
                    "chrom": "6",
                    "pos": 31_464_003,
                    "id": "rs2395029",
                    "ref": "T",
                    "alt": "G",
                    "gt": "0/1",
                },
            ],
            contigs=("MT", "6"),
        )
        findings = pgx.analyse(vcf, "s", Settings(), report_json=report)
        by_gene = {f.gene: f for f in findings}
        assert by_gene["MT-RNR1"].tagged is True
        assert by_gene["MT-RNR1"].uncallable_reason is None
        assert "m.1555A>G detected" in by_gene["MT-RNR1"].phenotype
        assert by_gene["HLA-B*57:01"].tagged is True
        assert "HLA-B*57:01 tagged proxy" in by_gene["HLA-B*57:01"].phenotype


class TestNeitherFilePresent:
    def test_findings_unchanged_and_warning_logged(self, tmp_path, caplog):
        report = tmp_path / "sample.report.json"
        report.write_text(
            json.dumps(
                {
                    "genes": {
                        "CPIC": [
                            {
                                "gene": "CYP2C19",
                                "sourceDiplotypes": [
                                    {
                                        "label": "*1/*2",
                                        "phenotypes": ["Intermediate Metabolizer"],
                                    }
                                ],
                            }
                        ]
                    }
                }
            )
        )
        with caplog.at_level(logging.WARNING, logger="gene_analyser.pgx"):
            findings = pgx.analyse(
                tmp_path / "unused.vcf.gz", "s", Settings(), report_json=report
            )
        by_gene = {f.gene: f for f in findings}
        assert by_gene["CYP2C19"].diplotype == "*1/*2"
        assert by_gene["CYP2C19"].defining_positions_total is None
        assert "not audited" in caplog.text


class TestMalformedCoverageData:
    def test_invalid_json_does_not_raise(self, tmp_path):
        path = tmp_path / "sample.match.json"
        path.write_text("{not valid json")
        assert pgx.read_match_coverage(path) == {}

    def test_results_as_string_does_not_raise(self, tmp_path):
        path = tmp_path / "sample.match.json"
        path.write_text(json.dumps({"results": "oops"}))
        assert pgx.read_match_coverage(path) == {}

    def test_gene_call_missing_match_data_does_not_raise(self, tmp_path):
        path = write_match_json(tmp_path, [{"gene": "CYP2C19", "variants": []}])
        coverage = pgx.read_match_coverage(path)
        observed, missing, _ = coverage["CYP2C19"]
        assert observed == set()
        assert missing == set()


class TestBgzippedMissingVcf:
    def test_bgzipped_file_is_read(self, tmp_path):
        vcf = write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t500\trs1\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0"],
            name="sample.missing_pgx_var.vcf",
            bgzip=True,
        )
        assert vcf.name.endswith(".gz")
        by_gene = pgx.read_missing_pgx_positions(vcf)
        assert ("chr10", 500) in by_gene["CYP2C19"]

    def test_find_missing_pgx_vcf_locates_bgzipped_file(self, tmp_path):
        write_missing_pgx_vcf(
            tmp_path,
            ["chr10\t500\trs1\tA\tG\t.\tPASS\tPX=CYP2C19\tGT\t0|0"],
            bgzip=True,
        )
        found = pgx.find_missing_pgx_vcf(tmp_path)
        assert found is not None
        assert found.name.endswith(".gz")

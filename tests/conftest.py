"""Shared fixtures: minimal on-disk VCFs built with pysam.

Real bgzipped, tabix-indexed VCFs are used rather than mocks so the tests
exercise the same pysam code paths as production, including contig naming and
INFO field typing.
"""

from __future__ import annotations

from pathlib import Path

import pysam
import pytest


def write_vcf(
    path: Path,
    records: list[dict],
    *,
    sample: str | None = "SAMPLE",
    contigs: tuple[str, ...] = ("1", "2"),
    info_lines: tuple[str, ...] = (),
) -> Path:
    """Write a bgzipped, tabix-indexed VCF.

    Each record dict takes: chrom, pos, ref, alt, and optionally id, gt, info,
    filter (a FILTER value, e.g. "PASS" or "AC0"; declared in the header and
    left unset on records that omit it -- gnomAD-shaped fixtures use this to
    exercise the PASS/non-PASS distinction the build script's decision rule
    depends on).

    Cannot express a record with no alternate allele — pysam's `new_record`
    rejects fewer than two alleles. Use `write_text_vcf` for those.
    """
    header = pysam.VariantHeader()
    header.add_line("##fileformat=VCFv4.2")
    for contig in contigs:
        header.contigs.add(contig, length=250_000_000)
    for line in info_lines:
        header.add_line(line)
    filter_values = {rec["filter"] for rec in records if "filter" in rec}
    for value in sorted(filter_values):
        # htslib pre-declares "PASS" on every header; re-adding it raises.
        if value not in header.filters:
            header.filters.add(value, None, None, f"{value} filter")
    if sample:
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        header.add_sample(sample)

    with pysam.VariantFile(str(path), "wz", header=header) as out:
        for rec in records:
            alt = rec["alt"]
            alleles = (
                (rec["ref"], *alt)
                if isinstance(alt, (list, tuple))
                else (rec["ref"], alt)
            )
            new = out.new_record(
                contig=rec["chrom"],
                start=rec["pos"] - 1,
                stop=rec["pos"] - 1 + len(rec["ref"]),
                alleles=alleles,
                id=rec.get("id"),
            )
            for key, value in rec.get("info", {}).items():
                new.info[key] = value
            if "filter" in rec:
                new.filter.add(rec["filter"])
            if sample and "gt" in rec:
                new.samples[sample]["GT"] = rec["gt"]
            out.write(new)

    pysam.tabix_index(str(path), preset="vcf", force=True)
    return path


def write_text_vcf(
    path: Path,
    records: list[dict],
    *,
    sample: str = "SAMPLE",
    contigs: tuple[str, ...] = ("1",),
) -> Path:
    """Write a bgzipped, tabix-indexed VCF via its text representation.

    Exists because `ingest` writes an assayed homozygous-reference call as a
    literal `.` in the ALT column, and pysam's record builder cannot construct
    that — it requires at least two alleles. Emitting the text directly is also
    the more faithful test: it is the on-disk shape the pipeline actually reads,
    and mis-reading it as "no data" was issue #11.

    Each record dict takes: chrom, pos, ref, alt (use "." for none), gt.
    """
    lines = ["##fileformat=VCFv4.2"]
    lines += [f"##contig=<ID={c},length=250000000>" for c in contigs]
    lines.append('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
    lines.append(
        "#"
        + "\t".join(
            [
                "CHROM",
                "POS",
                "ID",
                "REF",
                "ALT",
                "QUAL",
                "FILTER",
                "INFO",
                "FORMAT",
                sample,
            ]
        )
    )
    for rec in records:
        lines.append(
            "\t".join(
                [
                    rec["chrom"],
                    str(rec["pos"]),
                    rec.get("id", "."),
                    rec["ref"],
                    rec.get("alt", "."),
                    ".",
                    ".",
                    ".",
                    "GT",
                    rec.get("gt", "0/0"),
                ]
            )
        )

    plain = path.with_suffix("")
    plain.write_text("\n".join(lines) + "\n")
    pysam.tabix_compress(str(plain), str(path), force=True)
    plain.unlink()
    pysam.tabix_index(str(path), preset="vcf", force=True)
    return path


def write_af_table(
    path: Path,
    rows: list[dict],
    *,
    source: str | None = "gnomAD v4.1 exomes (test)",
    extra_header: tuple[str, ...] = (),
    version: int = 2,
) -> Path:
    """Write a bgzipped, tabix-indexed gnomAD AF table.

    See `specs/bd522de1_gnomad-frequency-lookup_v2.md`, "Table format".
    `chrom` is stored canonicalised (bare `1`, `X`, `MT`), matching what
    `scripts/build_gnomad_af.py` writes.

    Each row dict takes: chrom, pos, ref, alt, af, an, and optionally
    nhomalt (omitted or None writes '.'), plus optionally `groups`
    (`dict[str, tuple[float, int]]`) or a raw `af_groups` string for
    column 8. `version=1` writes the original seven-column shape and
    rejects any groups.
    """
    if version == 1 and any(row.get("groups") or row.get("af_groups") for row in rows):
        raise ValueError("v1 tables cannot carry groups")
    lines = [f"##gnomad_af_table_version={version}"]
    if source is not None:
        lines.append(f"##source={source}")
    lines.extend(extra_header)
    if version == 1:
        lines.append("#chrom\tpos\tref\talt\taf\tan\tnhomalt")
    else:
        lines.append("#chrom\tpos\tref\talt\taf\tan\tnhomalt\taf_groups")
    for row in rows:
        nhomalt = row.get("nhomalt")
        fields = [
            row["chrom"],
            str(row["pos"]),
            row["ref"],
            row["alt"],
            str(row["af"]),
            str(row["an"]),
            "." if nhomalt is None else str(nhomalt),
        ]
        if version != 1:
            if "af_groups" in row:
                group_field = row["af_groups"]
            else:
                groups = row.get("groups") or {}
                group_field = (
                    "|".join(
                        f"{name}:{af}:{an}" for name, (af, an) in sorted(groups.items())
                    )
                    if groups
                    else "."
                )
            fields.append(group_field)
        lines.append("\t".join(fields))

    plain = path.with_suffix("")
    plain.write_text("\n".join(lines) + "\n")
    pysam.tabix_compress(str(plain), str(path), force=True)
    plain.unlink()
    pysam.tabix_index(
        str(path),
        seq_col=0,
        start_col=1,
        end_col=1,
        meta_char="#",
        force=True,
    )
    return path


GNOMAD_MT_INFO_LINES = (
    '##INFO=<ID=AF_hom,Number=A,Type=Float,Description="Homoplasmic allele frequency">',
    '##INFO=<ID=AC_hom,Number=A,Type=Integer,Description="Homoplasmic allele count">',
    '##INFO=<ID=AN,Number=1,Type=Integer,Description="Samples with a call at this position">',
)


def write_gnomad_mt_vcf(
    path: Path,
    rows: list[dict],
    *,
    contig: str = "chrM",
) -> Path:
    """Write a bgzipped, tabix-indexed gnomAD mitochondrial sites VCF.

    Each row dict takes: pos, ref, alt, af_hom, ac_hom, an. `alt` may be a
    string (one allele) or a sequence of alts for a multi-allelic row; in
    that case `af_hom` and `ac_hom` are sequences of the same length.
    """
    records = []
    for row in rows:
        alt = row["alt"]
        af_hom = row["af_hom"]
        ac_hom = row["ac_hom"]
        if not isinstance(alt, (list, tuple)):
            af_hom = (
                (af_hom,) if not isinstance(af_hom, (list, tuple)) else tuple(af_hom)
            )
            ac_hom = (
                (ac_hom,) if not isinstance(ac_hom, (list, tuple)) else tuple(ac_hom)
            )
        else:
            af_hom = tuple(af_hom)
            ac_hom = tuple(ac_hom)
        records.append(
            {
                "chrom": contig,
                "pos": row["pos"],
                "ref": row["ref"],
                "alt": alt,
                "info": {
                    "AF_hom": af_hom,
                    "AC_hom": ac_hom,
                    "AN": row["an"],
                },
            }
        )
    return write_vcf(
        path,
        records,
        sample=None,
        contigs=(contig,),
        info_lines=GNOMAD_MT_INFO_LINES,
    )


CLINVAR_INFO_LINES = (
    '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="Clinical significance">',
    '##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="Review status">',
    '##INFO=<ID=CLNDN,Number=.,Type=String,Description="Disease name">',
    '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="Gene">',
    '##INFO=<ID=RS,Number=.,Type=String,Description="dbSNP ID">',
    '##INFO=<ID=AF_EXAC,Number=1,Type=Float,Description="ExAC allele frequency">',
    '##INFO=<ID=AF_TGP,Number=1,Type=Float,Description="1000 Genomes allele frequency">',
    '##INFO=<ID=AF_ESP,Number=1,Type=Float,Description="ESP allele frequency">',
)

# gnomAD exomes/genomes-shaped INFO declarations, for building synthetic
# gnomAD fixtures in tests/test_build_gnomad_af.py.
GNOMAD_INFO_LINES = (
    '##INFO=<ID=AF,Number=A,Type=Float,Description="Alternate allele frequency">',
    '##INFO=<ID=AN,Number=1,Type=Integer,Description="Total number of alleles">',
    '##INFO=<ID=AF_grpmax,Number=A,Type=Float,Description="Max AF across ancestry groups">',
    '##INFO=<ID=nhomalt,Number=A,Type=Integer,Description="Observed homozygotes">',
)

# Per-group AF/AN for the five continental groups the AF table records
# (issue #289). Concatenate onto GNOMAD_INFO_LINES when a fixture writes
# those INFO keys; pysam raises on undeclared ones.
GNOMAD_GROUP_INFO_LINES = tuple(
    line
    for group in ("afr", "amr", "eas", "nfe", "sas")
    for line in (
        f'##INFO=<ID=AF_{group},Number=A,Type=Float,Description="AF in {group}">',
        f'##INFO=<ID=AN_{group},Number=1,Type=Integer,Description="AN in {group}">',
    )
)

# The gnomAD *joint* file renames every one of the above with a `_joint`
# suffix (issue #4's "version naming trap") -- used to test that
# scripts/build_gnomad_af.py reads field names by `--source`, never assumes.
GNOMAD_JOINT_INFO_LINES = (
    '##INFO=<ID=AF_joint,Number=A,Type=Float,Description="Alternate allele frequency">',
    '##INFO=<ID=AN_joint,Number=1,Type=Integer,Description="Total number of alleles">',
    '##INFO=<ID=AF_grpmax_joint,Number=A,Type=Float,Description="Max AF across ancestry groups">',
    '##INFO=<ID=nhomalt_joint,Number=A,Type=Integer,Description="Observed homozygotes">',
)

IMPUTED_INFO_LINES = (
    '##INFO=<ID=DR2,Number=A,Type=Float,Description="Dosage r-squared">',
    '##INFO=<ID=IMP,Number=0,Type=Flag,Description="Imputed marker">',
)


@pytest.fixture
def clinvar_vcf(tmp_path: Path) -> Path:
    """A ClinVar-shaped VCF spanning review levels and significance classes."""
    return write_vcf(
        tmp_path / "clinvar.vcf.gz",
        [
            # 3-star pathogenic — should always be reported when carried.
            {
                "chrom": "1",
                "pos": 1000,
                "ref": "A",
                "alt": "G",
                "id": "12345",
                "info": {
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                    "CLNDN": "Hereditary_breast_ovarian_cancer_syndrome",
                    "GENEINFO": "BRCA1:672",
                    "RS": "80357906",
                },
            },
            # 2-star likely pathogenic.
            {
                "chrom": "1",
                "pos": 2000,
                "ref": "C",
                "alt": "T",
                "id": "22222",
                "info": {
                    "CLNSIG": "Likely_pathogenic",
                    "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                    "CLNDN": "Cystic_fibrosis",
                    "GENEINFO": "CFTR:1080",
                },
            },
            # 0-star pathogenic — below the default star threshold.
            {
                "chrom": "1",
                "pos": 3000,
                "ref": "G",
                "alt": "A",
                "id": "33333",
                "info": {
                    "CLNSIG": "Pathogenic",
                    "CLNREVSTAT": "no_assertion_criteria_provided",
                    "CLNDN": "not_provided",
                    "GENEINFO": "XYZ:999",
                },
            },
            # Benign — must never be reported.
            {
                "chrom": "1",
                "pos": 4000,
                "ref": "T",
                "alt": "C",
                "id": "44444",
                "info": {
                    "CLNSIG": "Benign",
                    "CLNREVSTAT": "reviewed_by_expert_panel",
                    "CLNDN": "Some_condition",
                    "GENEINFO": "ABC:111",
                },
            },
            # Uncertain significance — excluded by design.
            {
                "chrom": "1",
                "pos": 5000,
                "ref": "A",
                "alt": "T",
                "id": "55555",
                "info": {
                    "CLNSIG": "Uncertain_significance",
                    "CLNREVSTAT": "criteria_provided,_multiple_submitters,_no_conflicts",
                    "CLNDN": "Some_condition",
                    "GENEINFO": "DEF:222",
                },
            },
        ],
        sample=None,
        info_lines=CLINVAR_INFO_LINES,
    )


# --- Chunk 20 report-quality fixture ---------------------------------------
#
# A different rich_result() from tests/rich_fixture.py. That one is the
# section-parity spine; this one is the report-quality bar. Import this
# one as `from .conftest import rich_result` and never both names into
# the same module.

from datetime import UTC, datetime  # noqa: E402

from gene_analyser.models import (  # noqa: E402
    AnalysisResult,
    AncestryResult,
    CarrierCoverage,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Provenance,
    PRSFinding,
    SourceKind,
)
from gene_analyser.results import mt_noisy_artifact_reason  # noqa: E402


def _off_list_genes(*wanted: str) -> tuple[str, ...]:
    """Return `wanted` after checking none sit on a curated list."""
    from gene_analyser.actionability import carrier_genes, load_acmg_sf
    from gene_analyser.recommend import QUIET_CARRIER_GENES

    blocked = (
        set(load_acmg_sf().gene_set) | set(carrier_genes()) | set(QUIET_CARRIER_GENES)
    )
    for gene in wanted:
        if gene in blocked:
            raise AssertionError(
                f"{gene} is on a curated list; pick a different synthetic gene"
            )
    return wanted


def _passing_prs(
    pgs_id: str, trait: str, percentile: float | None, **overrides
) -> PRSFinding:
    data = dict(
        pgs_id=pgs_id,
        trait=trait,
        score=1.0,
        percentile=percentile,
        weight_mass_coverage=0.95,
        effective_coverage=0.95,
        variants_total=200,
        variants_matched=190,
        match_rate=0.95,
        coverage_tier="reliable",
        ancestry_used="EUR",
        ancestry_match="matched",
    )
    data.update(overrides)
    return PRSFinding(**data)


def _clinical(**overrides) -> ClinicalFinding:
    data = dict(
        chrom="22",
        pos=22_000_000,
        ref="A",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        clinical_significance="Pathogenic",
        review_status="criteria_provided,_multiple_submitters,_no_conflicts",
        review_stars=2,
        origin=GenotypeOrigin.MEASURED,
    )
    data.update(overrides)
    return ClinicalFinding(**data)


def rich_result(*, source_kind: SourceKind = SourceKind.ARRAY) -> AnalysisResult:
    """Synthetic AnalysisResult that exercises the report-quality bar.

    Built from the models only — no files, no network. Deterministic
    `analysed_at`. `source_kind` also flips provenance.source / chip /
    imputation so the WGS variant is coherent.
    """
    from gene_analyser.actionability import carrier_genes
    from gene_analyser.config import (
        DEFAULT_MT_PRIVATE_MUTATION_FLOOR,
        DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR,
    )

    off_a, off_b = _off_list_genes("AAA1", "BBB2")
    carrier = next(iter(sorted(carrier_genes())))
    # Prefer CFTR when present — it is the chunk-17 wording example.
    if "CFTR" in carrier_genes():
        carrier = "CFTR"

    is_wgs = source_kind is SourceKind.WGS
    haplogroups = HaplogroupResult(
        mt_haplogroup="H2a2a1",
        mt_quality="0.40",
        mt_sites_used=12,
        mt_tool="Haplogrep",
        mt_tool_version="3.3.2",
        mt_tree="phylotree-rcrs@17.2",
        mt_private_mutations=DEFAULT_MT_PRIVATE_MUTATION_FLOOR + 8,
        mt_private_nonsynonymous=DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR + 2,
        mt_qc_status="noisy",
        y_haplogroup=None,
        y_reason="no Y calls",
        y_sites_used=0,
        y_tool="yhaplo",
    )
    mt_reason = mt_noisy_artifact_reason(haplogroups)
    assert mt_reason is not None

    clinical = [
        _clinical(
            rsid="rs2460001",
            pos=22_000_001,
            gene=off_b,
            population_af=2e-2,
            population_af_source="ClinVar AF_EXAC",
        ),
        _clinical(
            rsid="rs2460002",
            pos=22_000_002,
            gene=off_a,
            population_af=1e-5,
            population_af_source="gnomAD v4.1 exomes",
        ),
        _clinical(
            rsid="rs2460003",
            pos=22_000_003,
            gene=carrier,
            conditions=["Cystic fibrosis"],
            inheritance="AR",
            inheritance_source="ClinGen gene-disease validity (Definitive)",
        ),
        _clinical(
            chrom="MT",
            pos=9999,
            ref="G",
            alt="A",
            rsid="rs2460099",
            genotype="1",
            zygosity="homoplasmic",
            gene="MT-SYNTH",
            conditions=["A mitochondrial condition"],
            inheritance="MT",
            artifact_reason=mt_reason,
        ),
    ]
    for i in range(5):
        clinical.append(
            _clinical(
                rsid=f"rs246010{i + 1}",
                pos=22_010_000 + i,
                gene=f"SYNTHH{i + 1}",
                genotype="1/1",
                zygosity="homozygous_alt",
                conditions=[f"Artefact condition {i + 1}"],
                artifact_reason=(
                    "Homozygous call for a variant too rare to have homozygotes."
                ),
            )
        )

    prs = [
        _passing_prs("PGS246001", "Female breast cancer", 95.0),
        _passing_prs("PGS246002", "Height", None),
        _passing_prs("PGS246010", "Type 2 diabetes", 96.0),
        _passing_prs("PGS246011", "Type 2 diabetes", 70.0),
        _passing_prs(
            "PGS246012",
            "Type 2 diabetes",
            50.0,
            ancestry_match="mismatched",
            dev_ancestry="East Asian",
        ),
        _passing_prs("PGS246020", "Breast cancer", 92.0),
        _passing_prs("PGS246030", "Cystatin C based eGFR", 91.0),
        _passing_prs(
            "PGS246040",
            "White matter tract FA",
            93.0,
            category=Category.RESEARCH_ONLY,
        ),
    ]

    pgx_findings = [
        PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            drugs=["clopidogrel"],
            cpic_level_a_drugs=["clopidogrel"],
        ),
        PgxFinding(
            gene="VKORC1",
            diplotype="-1639G>A C/T",
            drugs=["warfarin"],
            cpic_level_a_drugs=["warfarin"],
        ),
        PgxFinding(
            gene="HLA-B*57:01",
            tagged=True,
            tag_negative=True,
            drugs=["abacavir"],
        ),
        PgxFinding(
            gene="MT-RNR1",
            tagged=True,
            drugs=["gentamicin"],
        ),
        PgxFinding(
            gene="CYP2D6",
            uncallable_reason=(
                "CYP2D6 activity depends on structural variation this input "
                "cannot assay."
            ),
            drugs=["codeine", "tramadol"],
            defining_positions_total=10,
            defining_positions_missing=10,
        ),
        PgxFinding(
            gene="SLCO1B1",
            uncallable_reason=(
                "2 of the 2 positions that define SLCO1B1's star alleles were "
                "not observed in this input."
            ),
            drugs=["simvastatin"],
            defining_positions_total=2,
            defining_positions_missing=2,
        ),
        PgxFinding(
            gene="TPMT",
            uncallable_reason=(
                "PharmCAT returned no call for TPMT from this input. The "
                "positions defining its alleles were not all present."
            ),
            drugs=["azathioprine"],
            defining_positions_total=5,
            defining_positions_missing=5,
        ),
    ]

    panel = [
        PanelFinding(
            id="rs-ref-usual",
            name="Usual Result Variant",
            rsid="rs2461001",
            gene="GENE1",
            category=Category.NUTRITION,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype. About the same as most people.",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
            headline="A story headline",
            story="Study observed a finding in a large cohort.",
            function="Encodes a metabolic enzyme.",
        ),
        PanelFinding(
            id="rs-noteworthy",
            name="Noteworthy Story Variant",
            rsid="rs2461002",
            gene="GENE2",
            category=Category.NUTRITION,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Paper 2021",
            headline="Noteworthy headline",
            story="Study observed a larger effect in homozygotes.",
            noteworthy_genotypes=["1/1"],
        ),
        PanelFinding(
            id="rs-named-gap",
            name="Named Untested Variant",
            rsid="rs2461003",
            gene="GENE3",
            category=Category.NUTRITION,
            tier="supported",
            interpretation="Not measured on this input.",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2022",
            named=True,
        ),
    ]

    provenance = Provenance(
        sample_id="quality-gate",
        source="vcf" if is_wgs else "AncestryDNA",
        source_files=(["quality-gate.vcf.gz"] if is_wgs else ["quality-gate.txt"]),
        source_kind=source_kind,
        build_original=38 if is_wgs else 37,
        build_detected=not is_wgs,
        snp_count=4_000_000 if is_wgs else 650_000,
        chip=None if is_wgs else "GSA v3",
        inferred_sex="Male",
        analysed_at=datetime(2026, 9, 1, 12, 0, tzinfo=UTC),
    )

    imputation = None
    if not is_wgs:
        imputation = ImputationQC(
            panel="1000g",
            min_dr2=0.8,
            chromosomes=[
                ChromosomeImputationQC(
                    chrom="1",
                    sites_input=50_000,
                    sites_conformed=49_000,
                    sites_dropped_conform=1_000,
                    sites_imputed=3_000_000,
                    sites_retained=1_200_000,
                    mean_dr2=0.94,
                ),
            ],
        )

    return AnalysisResult(
        provenance=provenance,
        imputation=imputation,
        ancestry=AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.98,
            probabilities={"EUR": 0.98, "SAS": 0.01},
            mixture={"EUR": 0.95, "SAS": 0.05},
            coverage=0.85,
            n_variants_used=4_000,
            panel_superpopulations={"1000g": "EUR"},
        ),
        haplogroups=haplogroups,
        profile=None,
        prs=prs,
        clinical=clinical,
        pgx=pgx_findings,
        carrier_coverage=[
            CarrierCoverage(
                gene=carrier,
                condition="Cystic fibrosis",
                inheritance="Autosomal recessive",
                callable=True,
                note="Coverage across common pathogenic variants.",
                assayed=4,
                imputed=1,
                not_covered=8,
                sites_total=13,
                findings=1,
            ),
        ],
        panel=panel,
    )

"""Stage 1 — ingest consumer DNA exports and normalize them to GRCh38 VCF.

Array exports go through `snps`, which recognizes 13+ direct-to-consumer
formats and handles the vendor-specific quirks (encodings, header variants,
internal ID schemes) that make hand-rolled 23andMe parsers unreliable.

A GRCh38 VCF (WGS or otherwise) is copied through instead. `snps.to_vcf`
rebuilds REF from FASTA and drops sites it does not treat as chip SNPs, which
is the wrong thing to do to a file that is already a measured genotype VCF.

This stage produces two artifacts, and a third when several vendor
exports are merged:

  - `genotyped.grch38.vcf.gz` — only directly measured calls.
  - `provenance.json` — what the file was and how much to trust it.
  - `<sample>.merged.txt` — the merged genotypes in the array's native
    build, written only when more than one vendor export was ingested.
    The array scorer reads this file so extra assayed sites count.

The measured-only VCF stays available downstream because pharmacogenomic
star-allele calling and single-variant clinical interpretation should prefer
observed genotypes over imputed ones.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import URLError

from snps import SNPs

from . import atomicio
from .config import Settings, require_binary
from .models import Provenance, SourceKind

logger = logging.getLogger(__name__)

# The marker `scripts/make_demo_sample.py` writes at the start of the demo
# export's first line. It is the same string the pre-commit hook keys its
# `examples/demo-sample.txt` exemption on, and `tests/test_demo_sample.py`
# asserts all three copies agree -- the generator is stdlib-only by design and
# cannot import this module, so drift is prevented by a test rather than by
# sharing the constant.
SYNTHETIC_MARKER = "# SYNTHETIC-DEMO-NOT-REAL-DATA"

# Matched against the whole filename: Path.suffix is only ".gz" for *.vcf.gz.
# Kept here rather than imported from prs so ingest does not load just-prs.
VCF_NAME = re.compile(r"\.(vcf|bcf)(\.b?gz)?$", re.IGNORECASE)

# Primary-assembly lengths. GRCh38 chr1 is 248,956,422; GRCh37 is 249,250,621.
GRCH38_CHR1_LENGTH = 248_956_422
GRCH37_CHR1_LENGTH = 249_250_621

CANONICAL_CHROMS = tuple(str(i) for i in range(1, 23)) + ("X", "Y", "MT")
_MT_NAMES = frozenset({"M", "MT"})


def is_vcf_path(path: Path) -> bool:
    """True when the filename is a VCF/BCF, including gzipped forms."""
    return bool(VCF_NAME.search(path.name))


def _canonical_chrom(chrom: str) -> str:
    """'chrX' -> 'X', 'chrM' -> 'MT'. Same rule as clinvar.canonical_chrom."""
    bare = chrom.removeprefix("chr").upper()
    return "MT" if bare in _MT_NAMES else bare


class IngestError(RuntimeError):
    """The input file could not be parsed as a supported DNA export."""


def detect_vcf_build(path: Path) -> int | None:
    """Return 37 or 38 from contig 1 length or a ##reference line, else None."""
    import pysam

    with pysam.VariantFile(str(path)) as vf:
        for name in ("1", "chr1"):
            if name in vf.header.contigs:
                length = vf.header.contigs[name].length
                if length == GRCH38_CHR1_LENGTH:
                    return 38
                if length == GRCH37_CHR1_LENGTH:
                    return 37
        for rec in vf.header.records:
            if rec.key != "reference":
                continue
            value = str(rec.value)
            if "GRCh38" in value or "hg38" in value:
                return 38
            if "GRCh37" in value or "hg19" in value:
                return 37
    return None


def _vcf_target_regions(path: Path) -> str:
    """Canonical chrom names that actually exist in this VCF, comma-separated.

    `bcftools view -t` streams and skips missing targets, but listing only
    the contigs that are present keeps the command line short and avoids a
    warning-storm from thousands of decoys we do not want.
    """
    import pysam

    with pysam.VariantFile(str(path)) as vf:
        available = set(vf.header.contigs)
    wanted: list[str] = []
    for chrom in (*CANONICAL_CHROMS, "M"):
        if chrom in available:
            wanted.append(chrom)
        prefixed = f"chr{chrom}"
        if prefixed in available:
            wanted.append(prefixed)
    if not wanted:
        raise IngestError(
            f"{path.name} has no chromosomes 1-22, X, Y or MT/M. "
            "A VCF ingest needs at least one of those contigs."
        )
    return ",".join(wanted)


def _chrom_rename_map() -> str:
    """bcftools --rename-chrs map: strip chr, M/chrM -> MT."""
    lines = ["M\tMT", "chrM\tMT", "chrMT\tMT"]
    for chrom in (*tuple(str(i) for i in range(1, 23)), "X", "Y"):
        lines.append(f"chr{chrom}\t{chrom}")
    return "\n".join(lines) + "\n"


def _mt_het_count(vcf_path: Path) -> int:
    """Heterozygous calls on MT. Haploid MT should have none."""
    import pysam

    n = 0
    with pysam.VariantFile(str(vcf_path)) as vf:
        if not vf.header.samples:
            return 0
        sample = vf.header.samples[0]
        for contig in ("MT", "M", "chrM", "chrMT"):
            if contig not in vf.header.contigs:
                continue
            for rec in vf.fetch(contig):
                gt = rec.samples[sample].get("GT")
                if gt is None or any(a is None for a in gt):
                    continue
                if len(gt) >= 2 and gt[0] != gt[1]:
                    n += 1
    return n


def detect_vcf_source_kind(path: Path) -> SourceKind:
    """WGS/exome only when the header says so. Otherwise plain VCF.

    Counting records to guess "this looks like a genome" is exactly the kind
    of inference that would tell a reader their exome is a genome. An
    unlabelled VCF is reported as a VCF, and the operator can override.
    """
    import pysam

    with pysam.VariantFile(str(path)) as vf:
        header = str(vf.header).lower()
    if re.search(r"\bwgs\b|whole[- _]genome", header):
        return SourceKind.WGS
    if re.search(r"\bexome\b|\bwes\b|target(ed)? capture", header):
        return SourceKind.EXOME
    return SourceKind.VCF


def ingest_vcf(
    path: Path,
    sample_id: str,
    settings: Settings,
    *,
    source_kind: SourceKind | None = None,
) -> tuple[Path, Provenance]:
    """Copy a GRCh38 VCF into the sample dir, keeping PASS/unfiltered canonical chroms.

    Does not go through `snps`. A WGS VCF already has REF/ALT; rebuilding it
    as if it were a chip export would drop most sites. Non-PASS records are
    dropped so a GATK LowQual call is not treated as a measured genotype.
    Duplicate-position collapsing is skipped: two ALTs at one POS are a
    multiallelic site, not two probes.
    """
    import pysam

    build = detect_vcf_build(path)
    if build == 37:
        raise IngestError(
            f"{path.name} is GRCh37. VCF ingest only accepts GRCh38; remapping "
            "a whole-genome VCF through the Ensembl REST API is not supported. "
            "Lift the file to GRCh38 and re-run."
        )
    if build != 38:
        raise IngestError(
            f"{path.name} is not a recognizable GRCh38 VCF (chromosome 1 length "
            f"should be {GRCH38_CHR1_LENGTH:,}). Refusing to ingest it as GRCh38."
        )

    bcftools = require_binary(
        settings.bcftools_bin,
        "Install bcftools (it is in the gene-analyser image) to ingest a VCF.",
    )
    out_dir = settings.sample_dir(sample_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = _vcf_target_regions(path)
    map_path = out_dir / "chrom-rename.txt"
    map_path.write_text(_chrom_rename_map(), encoding="utf-8")
    partial = out_dir / "genotyped.grch38.partial.vcf.gz"

    view_cmd = [
        bcftools,
        "view",
        "-f",
        "PASS,.",
        "-t",
        regions,
        "-Ou",
        str(path),
    ]
    annot_cmd = [
        bcftools,
        "annotate",
        "--rename-chrs",
        str(map_path),
        "-Oz",
        "-o",
        str(partial),
    ]
    logger.info(
        "Ingesting GRCh38 VCF %s directly (PASS/unfiltered, chromosomes 1-22/X/Y/MT)",
        path.name,
    )
    p_view = subprocess.Popen(
        view_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert p_view.stdout is not None
    p_annot = subprocess.Popen(
        annot_cmd, stdin=p_view.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    p_view.stdout.close()
    _, annot_err = p_annot.communicate()
    view_err = p_view.stderr.read() if p_view.stderr is not None else b""
    view_rc = p_view.wait()
    map_path.unlink(missing_ok=True)
    if view_rc != 0 or p_annot.returncode != 0:
        partial.unlink(missing_ok=True)
        err = (annot_err or view_err).decode("utf-8", errors="replace")[-1500:]
        raise IngestError(
            f"bcftools failed while ingesting {path.name} (view={view_rc}, "
            f"annotate={p_annot.returncode}): {err}"
        )

    pysam.tabix_index(str(partial), preset="vcf", force=True)
    final = out_dir / "genotyped.grch38.vcf.gz"
    final.unlink(missing_ok=True)
    tbi = Path(str(final) + ".tbi")
    tbi.unlink(missing_ok=True)
    partial.replace(final)
    partial_tbi = Path(str(partial) + ".tbi")
    if partial_tbi.exists():
        partial_tbi.replace(tbi)

    kept = count_vcf_records(final)
    if kept == 0:
        raise IngestError(
            f"{path.name} produced an empty GRCh38 VCF after keeping "
            "PASS/unfiltered records on chromosomes 1-22, X, Y and MT."
        )

    kind = source_kind if source_kind is not None else detect_vcf_source_kind(path)
    provenance = Provenance(
        sample_id=sample_id,
        source="vcf",
        source_files=[path.name],
        source_kind=kind,
        build_original=38,
        build_detected=True,
        build_final=38,
        snp_count=kept,
        synthetic=is_synthetic_export([path]),
        heterozygous_mt_count=_mt_het_count(final),
        just_prs_version=_installed_version("just-prs"),
    )
    atomicio.write_model(out_dir / "provenance.json", provenance)
    logger.info(
        "Ingest complete: %d variants from VCF -> %s",
        provenance.snp_count,
        final,
    )
    if provenance.heterozygous_mt_count > 0:
        logger.warning(
            "%d heterozygous mitochondrial calls detected. The mitochondrial genome "
            "is haploid, so these indicate genotyping noise or contamination.",
            provenance.heterozygous_mt_count,
        )
    return final, provenance


def _read_snps(path: Path, output_dir: Path | None = None) -> SNPs:
    # `output_dir` is where `snps` puts the temp file that `to_vcf(atomic=True)`
    # renames into place. It defaults to ./output, so when the destination is on
    # another filesystem the rename fails with `OSError: [Errno 18] Invalid
    # cross-device link` — after every chromosome has already been written.
    # That is the normal case here, not an edge case: the container's overlay
    # filesystem and a bind-mounted results directory are always different
    # devices, and so are a separate drive or a network share.
    #
    # Pointing snps at the destination directory keeps the write atomic, which
    # `atomic=False` would give up: a half-written VCF that looks complete is a
    # worse failure than a loud one.
    s = SNPs(str(path), output_dir=str(output_dir)) if output_dir else SNPs(str(path))
    if not s.valid:
        raise IngestError(
            f"{path} was not recognized as a supported raw DNA export. "
            "Supported: 23andMe, AncestryDNA, MyHeritage, FamilyTreeDNA, LivingDNA, "
            "tellmeGen, Genes for Good, CircleDNA, DNA.Land, and generic CSV/TSV/VCF."
        )
    return s


def _assembly_name(build: int | None) -> str | None:
    """Map a snps build number to the PGS Catalog assembly string."""
    if build is None:
        return None
    return {36: "NCBI36", 37: "GRCh37", 38: "GRCh38"}.get(int(build))


def write_merged_export(snps_obj: SNPs, filename: str) -> Path:
    """Write merged genotypes as a raw-array-shaped TSV.

    `snps.to_tsv` is atomic and writes its temp file in the object's
    `output_dir`, which `_read_snps` already points at the sample dir.
    Keep it that way: a bind-mounted results directory is a different
    device from the container overlay, and a cross-device rename fails
    after every chromosome has already been written.
    """
    written = snps_obj.to_tsv(filename)
    if not written:
        raise IngestError(
            "snps.to_tsv() produced no output for the merged export."
        )
    return Path(written)


def load_genotypes(
    paths: list[Path],
    *,
    target_build: int = 38,
    output_dir: Path | None = None,
    merged_export: str | None = None,
) -> tuple[SNPs, tuple[Path, str] | None]:
    """Load one or more raw exports, merge them, and remap to `target_build`.

    Merging multiple vendor files is the cheapest way to raise variant coverage:
    different chips assay overlapping but non-identical SNP sets, so two files
    typically yield meaningfully more sites than either alone.

    When `merged_export` is set and more than one file was given, the merged
    genotypes are written to that filename *before* the remap, so the array
    scorer reads them in the same coordinate space it already uses for a
    single file. The second return value is `(path, assembly)` for that
    write, or None when nothing was written. The assembly is the build the
    file was written in, not the remapped target.
    """
    if not paths:
        raise IngestError("No input files supplied.")

    primary = _read_snps(paths[0], output_dir)
    logger.info(
        "Loaded %s: source=%s build=%s (detected=%s) snps=%d",
        paths[0].name,
        primary.source,
        primary.build,
        primary.build_detected,
        primary.snp_count,
    )

    written: tuple[Path, str] | None = None
    if len(paths) > 1:
        others = [_read_snps(p, output_dir) for p in paths[1:]]
        results = primary.merge(others)
        for path, result in zip(paths[1:], results, strict=False):
            logger.info(
                "Merged %s: +%d new snps, %d discrepant positions, %d discrepant genotypes",
                path.name,
                result.get("merged_snps", 0) if isinstance(result, dict) else 0,
                len(primary.discrepant_merge_positions),
                len(primary.discrepant_merge_genotypes),
            )
        if merged_export:
            path = write_merged_export(primary, merged_export)
            assembly = _assembly_name(primary.build)
            if assembly is None:
                raise IngestError(
                    f"Merged export was written in unrecognized build {primary.build}."
                )
            written = (path, assembly)
            logger.info(
                "Wrote merged export: %d sites -> %s",
                primary.snp_count,
                path,
            )

    # Consumer arrays ship GRCh37; ClinVar and PharmCAT both expect GRCh38, so
    # remapping is mandatory rather than optional.
    if primary.build != target_build:
        logger.info("Remapping build %s -> %s", primary.build, target_build)
        try:
            _, not_remapped = primary.remap(target_build)
        except URLError as exc:
            raise IngestError(
                f"Could not remap build {primary.build} -> {target_build}: the "
                f"Ensembl REST API is unreachable ({exc.reason}). Assembly mapping "
                "data is downloaded on first use and cached under the snps resources "
                "directory; this stage needs network access to Ensembl on a cold cache."
            ) from exc
        if not_remapped:
            logger.warning(
                "%d chromosomes could not be remapped to build %d: %s. Variants on "
                "these chromosomes are dropped from downstream analysis.",
                len(not_remapped),
                target_build,
                not_remapped,
            )

    primary.sort()
    return primary, written


def _optional(getter, default=None, *, what: str):
    """Read a `snps` attribute that may require downloadable reference data.

    Chip detection, cluster assignment and low-quality filtering all depend on
    reference files `snps` fetches on demand. When that data is unreachable the
    library raises rather than returning empty, so every such read is guarded:
    provenance metadata is nice to have and must never fail an ingest.
    """
    try:
        return getter()
    except Exception as exc:  # noqa: BLE001 - any failure degrades to the default
        logger.debug("%s unavailable: %s: %s", what, type(exc).__name__, exc)
        return default


def is_synthetic_export(paths: list[Path]) -> bool:
    """True when every input file starts with the synthetic-demo marker.

    *Every*, not *any*: a run mixing the demo export with a real one is not a
    demo, and labelling the output synthetic would put a "this is not a real
    genome" banner on a report that partly is one. The safe default when the
    inputs disagree is to say nothing, so an unreadable or absent file counts
    as not-synthetic and the flag stays off.

    Reads the first line only. This runs before `snps` parses anything, so it
    must not assume the file is valid, and it must not load a 600,000-row
    export into memory to answer a question about its first 30 bytes.
    """
    if not paths:
        return False
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                first = fh.readline()
        except OSError as exc:
            logger.debug("Could not read %s for the synthetic marker: %s", path, exc)
            return False
        if not first.startswith(SYNTHETIC_MARKER):
            return False
    return True


def build_provenance(sample_id: str, snps_obj: SNPs, paths: list[Path]) -> Provenance:
    """Capture input characteristics, including the QC signals worth surfacing."""

    def _low_quality() -> int:
        snps_obj.identify_low_quality_snps()
        return int(len(snps_obj.low_quality))

    return Provenance(
        sample_id=sample_id,
        source=snps_obj.source or "unknown",
        source_files=[p.name for p in paths],
        source_kind=SourceKind.ARRAY,
        build_original=snps_obj.build_original or None,
        build_detected=bool(snps_obj.build_detected),
        build_final=int(snps_obj.build),
        snp_count=int(snps_obj.snp_count),
        chip=_optional(lambda: snps_obj.chip, what="chip detection") or None,
        chip_version=_optional(lambda: snps_obj.chip_version, what="chip version")
        or None,
        inferred_sex=snps_obj.sex or None,
        synthetic=is_synthetic_export(paths),
        heterozygous_mt_count=_optional(
            lambda: int(len(snps_obj.heterozygous_MT)), 0, what="MT heterozygosity"
        )
        or 0,
        low_quality_count=_optional(_low_quality, 0, what="low-quality SNP QC") or 0,
        just_prs_version=_installed_version("just-prs"),
    )


def deduplicate_positions(src: Path) -> int:
    """Drop records sharing a CHROM/POS with an earlier one. Returns the count.

    Consumer arrays carry several probes at some positions — 614 of them in a
    677,391-variant AncestryDNA export — and `snps` deduplicates by rsID, which
    does not catch two distinct rsIDs assaying one site. The resulting VCF is
    still sorted, so it indexes cleanly and nothing here complains, but a
    duplicated site is counted twice by anything that walks the file: ClinVar
    annotation reports the variant twice, and a scoring variant matched at a
    duplicated position contributes its weight twice.

    The first record wins. Where duplicates disagree there is no principled way
    to choose from array data alone, so the count is recorded in provenance and
    surfaced rather than resolved silently.

    Streams line by line rather than loading the file, and rewrites in place via
    a sibling temp file so an interrupted pass cannot leave a truncated VCF.

    Give this plain text. It will read a compressed file, but it writes with
    `gzip`, and rewriting a bgzf file that way yields valid gzip that tabix
    cannot index.
    """
    opener = gzip.open if src.suffix == ".gz" else open
    tmp = src.with_suffix(src.suffix + ".dedup")
    seen: tuple[str, str] | None = None
    removed = 0

    with opener(src, "rt") as fh, opener(tmp, "wt") as out:  # type: ignore[operator]
        for line in fh:
            if line.startswith("#"):
                out.write(line)
                continue
            chrom, pos, _ = line.split("\t", 2)
            if (chrom, pos) == seen:
                removed += 1
                continue
            seen = (chrom, pos)
            out.write(line)

    tmp.replace(src)
    if removed:
        logger.info(
            "Removed %d duplicate-position record(s); the first call at each site "
            "was kept.",
            removed,
        )
    return removed


def _bgzip(src: Path, dest: Path) -> Path:
    """Recompress a plain VCF as bgzf and index it.

    pysam is used rather than shelling out to bgzip/tabix so ingest has no
    external binary dependency.
    """
    import pysam

    pysam.tabix_compress(str(src), str(dest), force=True)
    pysam.tabix_index(str(dest), preset="vcf", force=True)
    return dest


def ingest(
    paths: list[Path],
    sample_id: str,
    settings: Settings,
    *,
    chrom_prefix: str = "",
    source_kind: SourceKind | None = None,
) -> tuple[Path, Provenance]:
    """Run the ingest stage, returning the GRCh38 VCF path and provenance.

    `chrom_prefix` controls CHROM naming: ClinVar's GRCh38 VCF uses bare names
    ("1"), while 1000 Genomes GRCh38 panels use "chr1". Emitting bare names here
    and prefixing only where a panel needs it keeps one canonical artifact.

    `source_kind` is honoured only on the VCF path. A vendor array export is
    always recorded as ARRAY — a flag must not mislabel a chip file.
    """
    if not paths:
        raise IngestError("No input files supplied.")
    vcf_flags = [is_vcf_path(p) for p in paths]
    if any(vcf_flags) and not all(vcf_flags):
        raise IngestError(
            "Cannot mix a VCF with a vendor array export in one ingest. "
            "Run them separately or convert to one format."
        )
    if all(vcf_flags):
        if len(paths) != 1:
            raise IngestError(
                "VCF ingest takes one file. Merge VCFs first if you have several."
            )
        return ingest_vcf(
            paths[0], sample_id, settings, source_kind=source_kind
        )

    out_dir = settings.sample_dir(sample_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    merged_name = f"{sample_id}.merged.txt"
    merged_path = out_dir / merged_name
    if len(paths) == 1:
        # A single-file re-ingest must not leave last week's merge behind
        # for `score` to find.
        merged_path.unlink(missing_ok=True)
        snps_obj, merged_info = load_genotypes(
            paths, target_build=38, output_dir=out_dir
        )
    else:
        snps_obj, merged_info = load_genotypes(
            paths, target_build=38, output_dir=out_dir, merged_export=merged_name
        )
    provenance = build_provenance(sample_id, snps_obj, paths)
    if merged_info is not None:
        provenance.merged_export = merged_name
        provenance.merged_export_build = merged_info[1]

    # `to_vcf` needs the GRCh38 reference to determine REF alleles; `snps` fetches
    # and caches it on first use, so this call may download on a cold cache.
    #
    # `qc_filter` populates FILTER from chip-cluster analysis, which needs its own
    # reference download. Attempt it, but fall back to an unfiltered VCF rather
    # than failing the stage — the QC columns are informational.
    tmp_vcf = out_dir / "genotyped.grch38.vcf"
    written = _optional(
        lambda: snps_obj.to_vcf(str(tmp_vcf), chrom_prefix=chrom_prefix, qc_filter=True),
        what="VCF export with QC filter",
    )
    if not written:
        written = snps_obj.to_vcf(str(tmp_vcf), chrom_prefix=chrom_prefix)
    if not written:
        raise IngestError(
            "snps.to_vcf() produced no output. It needs the GRCh38 reference "
            "sequences to determine REF alleles; if they cannot be downloaded, "
            "no VCF can be written. Check network access to Ensembl."
        )

    # Deduplicate as plain text, then always bgzip. `snps` may hand back either
    # a plain or an already-compressed file; decompressing first keeps one path
    # through the rest of this function. It also avoids a trap: rewriting a
    # bgzf file with `gzip` produces valid gzip that tabix cannot index, so a
    # dedup pass applied directly to snps' compressed output would silently
    # destroy the index.
    produced = Path(written)
    plain = produced
    if produced.suffix == ".gz":
        plain = produced.with_suffix("")
        with gzip.open(produced, "rt") as src, plain.open("w") as dst:
            shutil.copyfileobj(src, dst)
        produced.unlink(missing_ok=True)

    provenance.duplicate_positions_removed = deduplicate_positions(plain)

    final = _bgzip(plain, out_dir / "genotyped.grch38.vcf.gz")
    plain.unlink(missing_ok=True)

    atomicio.write_model(out_dir / "provenance.json", provenance)

    logger.info(
        "Ingest complete: %d SNPs -> %s (source=%s chip=%s)",
        provenance.snp_count,
        final,
        provenance.source,
        provenance.chip,
    )
    if provenance.heterozygous_mt_count > 0:
        logger.warning(
            "%d heterozygous mitochondrial calls detected. The mitochondrial genome "
            "is haploid, so these indicate genotyping noise or contamination.",
            provenance.heterozygous_mt_count,
        )
    return final, provenance


def count_vcf_records(vcf_gz: Path) -> int:
    """Count data lines in a (b)gzipped VCF without loading it into memory."""
    opener = gzip.open if vcf_gz.suffix == ".gz" else open
    n = 0
    with opener(vcf_gz, "rt") as fh:  # type: ignore[operator]
        for line in fh:
            if not line.startswith("#"):
                n += 1
    return n


def detect_assembly(path: Path) -> str:
    """Return the genome assembly of a raw export: 'NCBI36', 'GRCh37' or 'GRCh38'.

    Needed because the array scoring path consumes the raw vendor file rather
    than the normalized GRCh38 VCF, so it cannot assume an assembly. Most
    consumer exports are GRCh37, but not all — LivingDNA and some MyHeritage
    exports ship GRCh38, and old 23andMe v2/v3 data is NCBI36. Scoring a file
    against the wrong assembly compares coordinates that do not correspond,
    which silently collapses variant matching rather than raising.
    """
    return _read_snps(path).assembly


def load_provenance(sample_id: str, settings: Settings) -> Provenance:
    path = settings.sample_dir(sample_id) / "provenance.json"
    if not path.exists():
        raise IngestError(f"No provenance at {path}; run the ingest stage first.")
    return Provenance.model_validate(json.loads(path.read_text(encoding="utf-8")))


def update_provenance(
    sample_id: str, settings: Settings, **fields: object
) -> Provenance | None:
    """Merge known fields into an existing provenance.json, or None if absent.

    Used by later stages to record versions (PharmCAT, ClinVar file date)
    without rewriting ingest's other fields. Missing provenance is not an
    error: annotate/pharmaco can still run on a directory that was not
    ingested through this pipeline.
    """
    fields = {key: value for key, value in fields.items() if value is not None}
    if not fields:
        return None
    path = settings.sample_dir(sample_id) / "provenance.json"
    if not path.exists():
        return None
    try:
        provenance = Provenance.model_validate(
            json.loads(path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError) as exc:
        logger.warning("Could not update provenance at %s (%s)", path, exc)
        return None
    updated = provenance.model_copy(update=fields)
    atomicio.write_model(path, updated)
    return updated


def _installed_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None

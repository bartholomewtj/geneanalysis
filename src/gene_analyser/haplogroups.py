"""Maternal (mtDNA) and paternal (Y) haplogroup calling.

Maternal lineage is called with Haplogrep 3 (https://github.com/genepi/haplogrep3)
from mitochondrial records in the ingested GRCh38 VCF.
Paternal lineage is called with yhaplo (https://github.com/23andMe/yhaplo) from
the raw vendor export, only when inferred sex is male and the export is GRCh37.

Why the two sides read different files:
- yhaplo's ISOGG variant table (isogg.2016.01.04.txt) has a single coordinate
  column in GRCh37 coordinates and has no build option. Feeding it GRCh38
  coordinates would mismatch variant positions and yield a shallow-but-confident
  wrong call.
- Mitochondrial DNA has no such assembly difference: GRCh38 chrM and GRCh37 MT
  are both the revised Cambridge Reference Sequence (rCRS, NC_012920.1). The
  ingested GRCh38 VCF records are therefore already in rCRS coordinates.

Lineage labels describe ancestry only. They convey no health finding and are
presented for curiosity. The one exception is the sample-level QC derived from
Haplogrep's private-mutation counts (issue #229): a maternal call whose reads
carry many unexplained changes against the called haplogroup is the platform,
not the person, so `results.load_result` sets that sample's measured MT
clinical calls aside as probable artifacts. Consumer arrays assay sparse MT and
Y positions, so haplogroup assignments represent broad branches rather than
deep, sequenced resolutions.

Both tools are optional and degrade independently with stated reasons.
This stage makes no network calls at runtime. Intermediates under
results/<sample>/haplogroups/ are derived personal data.
"""

from __future__ import annotations

import csv
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config import (
    DEFAULT_MT_PRIVATE_MUTATION_FLOOR,
    DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR,
    MissingToolError,
    Settings,
    require_binary,
    require_file,
)
from .models import HaplogroupResult, Provenance

logger = logging.getLogger(__name__)


class HaplogroupError(RuntimeError):
    """An error occurred during haplogroup extraction, execution, or parsing."""


MT_CONTIGS = ("MT", "chrM", "M", "chrMT")
Y_CONTIGS = ("Y", "chrY", "24")
RCRS_LENGTH = 16_569

Y_REASONS = {
    "not_male": "The inferred sex for this sample is not male, so there is no Y chromosome to type.",
    "sex_unknown": "Sex could not be inferred from this export, so a Y call was not attempted.",
    "no_export": "The raw vendor export is no longer on disk, and the Y caller needs it (see 'assembly' below).",
    "assembly": "yhaplo's SNP positions are GRCh37 only and this export is not GRCh37, so a Y call would be read against the wrong coordinates.",
    "no_y_calls": "This export contains no usable Y-chromosome genotypes.",
    "tool_missing": "yhaplo is not installed. Install it with `uv sync --extra yhaplo`.",
    "tool_failed": "yhaplo ran but returned no usable call.",
    "uninformative": "Too few Y sites on this chip carried an informative allele to place the sample below the root of the tree.",
}

MIN_MT_SITES = 10

MT_REASONS = {
    "no_mt_calls": "This export contains no usable mitochondrial genotypes.",
    "uninformative": "Too few mitochondrial sites on this chip to place the sample below a broad branch of the tree.",
    "tool_missing": "Haplogrep 3 is not installed. Fetch it with `scripts/fetch_reference_data.py --what haplogrep`.",
    "tool_failed": "Haplogrep 3 ran but returned no usable call.",
}


@dataclass(frozen=True)
class MtCall:
    sample_id: str
    haplogroup: str
    quality: str
    rank: str
    # Sample-level QC from Haplogrep's extended report (issue #229). None counts
    # mean the columns were absent (older output); never read as zero.
    mt_found_polys: int | None = None
    mt_private_mutations: int | None = None
    mt_private_nonsynonymous: int | None = None
    mt_qc_status: Literal["ok", "noisy", "not_run"] = "not_run"


def extract_mt_vcf(vcf_path: Path, dest: Path, sample_id: str = "SAMPLE") -> int:
    """Extract mitochondrial contigs from a GRCh38 VCF into an uncompressed VCF for Haplogrep 3.

    Filters to MT/chrM, pos <= 16569 (rCRS length), skipping hets and symbolic ALTs.
    Returns the count of emitted sites. If 0 sites, deletes dest if created and returns 0.
    """
    import pysam

    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with dest.open("w", encoding="utf-8") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.write("##contig=<ID=MT,length=16569>\n")
        out.write("##reference=rCRS\n")
        out.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out.write(
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_id}\n"
        )

        try:
            with pysam.VariantFile(str(vcf_path)) as vcf:
                # Find which contig name is present in the header
                mt_contig = None
                for c in MT_CONTIGS:
                    if c in vcf.header.contigs:
                        mt_contig = c
                        break

                if mt_contig is not None:
                    sample_present = sample_id in vcf.header.samples
                    for rec in vcf.fetch(mt_contig):
                        if rec.pos < 1 or rec.pos > RCRS_LENGTH:
                            continue
                        ref = (rec.ref or "").upper()
                        if len(ref) != 1 or ref not in "ACGT":
                            continue
                        # An assayed hom-ref site is ALT='.' in the ingested VCF.
                        # It is an observation Haplogrep should see under --chip,
                        # so keep it as ALT='.' with haploid GT=0.
                        if not rec.alts:
                            alt = "."
                        else:
                            alt = rec.alts[0].upper()
                            if alt != "." and (
                                alt.startswith("<")
                                or len(alt) != 1
                                or alt not in "ACGT"
                            ):
                                continue

                        # Extract sample genotype
                        gt = (
                            rec.samples[sample_id].get("GT")
                            if sample_present
                            else (
                                next(iter(rec.samples.values())).get("GT")
                                if len(rec.samples) > 0
                                else None
                            )
                        )

                        # mtDNA is haploid: derive one allele from the call.
                        # No-call or het -> skip (noise/contamination, not a guess).
                        haploid = _haploid_allele(gt)
                        if haploid is None or haploid > 1:
                            continue
                        if haploid == 1 and alt == ".":
                            continue  # alt call with no ALT allele: malformed

                        var_id = rec.id or "."
                        out.write(
                            f"MT\t{rec.pos}\t{var_id}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t{haploid}\n"
                        )
                        count += 1
        except (ValueError, OSError) as exc:
            logger.warning("Could not read VCF %s for mtDNA: %s", vcf_path, exc)

    if count == 0 and dest.exists():
        try:
            dest.unlink()
        except OSError:
            pass

    return count


def _haploid_allele(gt) -> int | None:
    """Collapse a GT tuple to one allele index, or None for no-call/het."""
    if gt is None or len(gt) == 0:
        return None
    if any(allele is None for allele in gt):
        return None
    if len(set(gt)) != 1:
        return None
    return int(gt[0])


def run_haplogrep(
    mt_vcf: Path,
    out_path: Path,
    settings: Settings,
    *,
    timeout_seconds: int = 900,
) -> Path:
    """Run Haplogrep 3 classify on a mitochondrial VCF."""
    java = require_binary(
        settings.java_bin,
        "Install a JRE (e.g. `apt install default-jre-headless`).",
    )
    jar = require_file(
        settings.haplogrep_jar,
        "Haplogrep 3 jar",
        "Run `uv run scripts/fetch_reference_data.py --what haplogrep`.",
    )
    cmd = [
        java,
        f"-Xmx{settings.haplogrep_memory_gb}G",
        "-jar",
        str(jar),
        "classify",
        "--tree",
        settings.haplogrep_tree,
        "--in",
        str(mt_vcf),
        "--out",
        str(out_path),
        "--chip",
        "--extend-report",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=jar.parent,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise HaplogroupError(
            f"Haplogrep 3 timed out after {timeout_seconds}s."
        ) from exc

    if proc.returncode != 0:
        raise HaplogroupError(
            f"Haplogrep 3 failed (exit {proc.returncode}). The tree may not be "
            "installed: run `scripts/fetch_reference_data.py --what haplogrep`.\n"
            f"stderr:\n{proc.stderr[-2000:]}"
        )
    return out_path


def _count_mutations(cell: str) -> int:
    """Count whitespace-delimited mutation entries in a quoted Haplogrep cell.

    Haplogrep writes e.g. `"263G 750G 1438G"`; an empty cell is zero. Only the
    count is used — mutation identities are never interpreted here.
    """
    return len(cell.split())


def parse_haplogrep(
    path: Path,
    *,
    mt_private_mutation_floor: int = DEFAULT_MT_PRIVATE_MUTATION_FLOOR,
    mt_private_nonsynonymous_floor: int = DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR,
) -> MtCall:
    """Parse Haplogrep 3 classify output table.

    When the extended report columns (`Found_Polys`, `Remaining_Polys`,
    `AAC_In_Remainings`) are present, the private-mutation counts are returned
    and `mt_qc_status` is "noisy" when either floor is strictly exceeded —
    a true genome carries roughly zero to three private mutations, so more is
    platform noise (issue #229). Legacy four-column output parses unchanged:
    counts stay unavailable and status is "not_run".
    """
    if not path.exists():
        raise HaplogroupError(f"Haplogrep output {path} does not exist.")

    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
        if not first_line:
            raise HaplogroupError(f"Haplogrep output {path.name} is empty.")

        delimiter = "\t" if "\t" in first_line else ","
        handle.seek(0)
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration:
            raise HaplogroupError(
                f"Haplogrep output {path.name} has no header."
            ) from None

        header_map = {col.strip().strip('"').lower(): i for i, col in enumerate(header)}
        required = ["sampleid", "haplogroup", "rank", "quality"]
        for col_name in required:
            if col_name not in header_map:
                raise HaplogroupError(
                    f"Haplogrep output {path.name} header missing {col_name!r}: {header}"
                )

        row = None
        for candidate_row in reader:
            if candidate_row and any(c.strip() for c in candidate_row):
                row = candidate_row
                break

        if row is None:
            raise HaplogroupError(
                f"Haplogrep output {path.name} contains no data rows."
            )

        sample_id = row[header_map["sampleid"]].strip().strip('"')
        haplogroup = row[header_map["haplogroup"]].strip().strip('"')
        rank = row[header_map["rank"]].strip().strip('"')
        quality = row[header_map["quality"]].strip().strip('"')

        if not haplogroup:
            raise HaplogroupError(f"Haplogrep output {path.name} has empty haplogroup.")

        extended = ("found_polys", "remaining_polys", "aac_in_remainings")
        if all(col in header_map for col in extended):
            mt_found_polys = _count_mutations(row[header_map["found_polys"]].strip())
            mt_private_mutations = _count_mutations(
                row[header_map["remaining_polys"]].strip()
            )
            mt_private_nonsynonymous = _count_mutations(
                row[header_map["aac_in_remainings"]].strip()
            )
            noisy = (
                mt_private_mutations > mt_private_mutation_floor
                or mt_private_nonsynonymous > mt_private_nonsynonymous_floor
            )
            mt_qc_status: Literal["ok", "noisy", "not_run"] = "noisy" if noisy else "ok"
        else:
            mt_found_polys = None
            mt_private_mutations = None
            mt_private_nonsynonymous = None
            mt_qc_status = "not_run"

        return MtCall(
            sample_id=sample_id,
            haplogroup=haplogroup,
            quality=quality,
            rank=rank,
            mt_found_polys=mt_found_polys,
            mt_private_mutations=mt_private_mutations,
            mt_private_nonsynonymous=mt_private_nonsynonymous,
            mt_qc_status=mt_qc_status,
        )


def write_y_genos(export: Path, dest: Path, *, sample_id: str) -> int:
    """Write yhaplo sample-major .genos.txt format from a raw vendor export.

    Row 0: ID <TAB> pos1 <TAB> pos2 ...
    Row 1: sample_id <TAB> allele1 <TAB> allele2 ...
    """
    import pandas as pd
    import snps

    s = snps.SNPs(str(export))
    df = s.snps
    if df is None or df.empty:
        return 0

    y_mask = df["chrom"].astype(str).isin(Y_CONTIGS)
    y_df = df[y_mask]
    if y_df.empty:
        return 0

    y_df = y_df.sort_values(by="pos").drop_duplicates(subset=["pos"], keep="first")
    if y_df.empty:
        return 0

    positions: list[str] = []
    alleles: list[str] = []
    for _, row in y_df.iterrows():
        pos = int(row["pos"])
        gt_raw = row.get("genotype")
        gt = str(gt_raw or "").strip()
        # The Y is haploid. "AA"/"A" -> A; anything else (no-call, het,
        # indel code, non-ACGT) -> "." — yhaplo's own missing value. Keep the
        # column so the site count reflects what the chip assayed.
        if pd.isna(gt_raw) or gt in ("", "--", "nan", "None", ".", "NC", "NN", "00"):
            call = "."
        elif len(gt) == 1 and gt in "ACGT":
            call = gt
        elif len(gt) == 2 and gt[0] == gt[1] and gt[0] in "ACGT":
            call = gt[0]
        else:
            call = "."
        positions.append(str(pos))
        alleles.append(call)

    if not positions or all(a == "." for a in alleles):
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as out:
        out.write("ID\t" + "\t".join(positions) + "\n")
        out.write(f"{sample_id}\t" + "\t".join(alleles) + "\n")
    return len(positions)


def run_yhaplo(
    genos: Path,
    out_dir: Path,
    settings: Settings,
    *,
    timeout_seconds: int = 900,
) -> Path:
    """Run yhaplo binary on a .genos.txt input."""
    binary = require_binary(
        settings.yhaplo_bin,
        "Install the optional dependency: `uv sync --extra yhaplo`.",
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "-i", str(genos), "-o", str(out_dir)]
    logger.info("Running yhaplo: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise HaplogroupError(f"yhaplo timed out after {timeout_seconds}s.") from exc
    if proc.returncode != 0:
        raise HaplogroupError(
            f"yhaplo failed with returncode {proc.returncode}: {proc.stderr[:500]}"
        )
    return out_dir


def parse_yhaplo(out_dir: Path) -> str | None:
    """Parse yhaplo output directory for the representative-SNP short-form call."""
    candidates = [
        p
        for p in sorted(out_dir.glob("haplogroups.*.txt"))
        if not p.name.startswith("haplogroups.real_time.")
    ]
    if not candidates:
        return None

    path = candidates[0]
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if not parts:
                continue
            # Four columns: ID, observed-SNP short, representative-SNP short, long form
            if len(parts) >= 3:
                call = parts[2].strip()
                if call in ("", ".", "None", "A"):
                    return None
                return call
            if len(parts) >= 2:
                call = parts[1].strip()
                if call in ("", ".", "None", "A"):
                    return None
                return call
    return None


def _sex_class(inferred_sex: str | None) -> str | None:
    """Map provenance `inferred_sex` to "male" / "female" / None (unknown).

    `ingest` stores the `snps` library's value ("Male", "Female" or ""); the
    XY/XX spellings are accepted for hand-written provenance.
    """
    if not inferred_sex:
        return None
    value = inferred_sex.strip().lower()
    if value in ("male", "m", "xy"):
        return "male"
    if value in ("female", "f", "xx"):
        return "female"
    return None


def analyse(
    vcf_path: Path,
    sample_id: str,
    settings: Settings,
    *,
    provenance: Provenance,
    array_path: Path | None = None,
    work_dir: Path,
) -> HaplogroupResult:
    """Call mtDNA and Y haplogroups, degrading with stated reasons if unavailable."""
    work_dir.mkdir(parents=True, exist_ok=True)

    mt_installed = (
        settings.haplogrep_jar is not None
        and settings.haplogrep_jar.exists()
        and shutil.which(settings.java_bin) is not None
    )
    y_installed = shutil.which(settings.yhaplo_bin) is not None
    if not mt_installed and not y_installed:
        raise MissingToolError(
            "Neither Haplogrep 3 nor yhaplo is available. Fetch Haplogrep 3 with "
            "`scripts/fetch_reference_data.py --what haplogrep` and install yhaplo "
            "with `uv sync --extra yhaplo`."
        )

    mt_vcf = work_dir / "mt.vcf"
    haplogrep_out = work_dir / "haplogrep.txt"
    y_genos = work_dir / "y.genos.txt"
    yhaplo_out = work_dir / "yhaplo"

    # 1. Mitochondrial call (Haplogrep 3)
    mt_haplogroup: str | None = None
    mt_quality: str | None = None
    mt_rank: str | None = None
    mt_reason: str | None = None
    mt_tool_version: str | None = None
    mt_found_polys: int | None = None
    mt_private_mutations: int | None = None
    mt_private_nonsynonymous: int | None = None
    mt_qc_status: Literal["ok", "noisy", "not_run"] = "not_run"

    if not mt_installed:
        mt_reason = MT_REASONS["tool_missing"]
        mt_sites_used = 0
    else:
        mt_sites_used = extract_mt_vcf(vcf_path, mt_vcf, sample_id=sample_id)
        if mt_sites_used == 0:
            mt_reason = MT_REASONS["no_mt_calls"]
        elif mt_sites_used < MIN_MT_SITES:
            mt_reason = MT_REASONS["uninformative"]
        else:
            try:
                run_haplogrep(mt_vcf, haplogrep_out, settings)
                mt_call = parse_haplogrep(
                    haplogrep_out,
                    mt_private_mutation_floor=settings.mt_private_mutation_floor,
                    mt_private_nonsynonymous_floor=settings.mt_private_nonsynonymous_floor,
                )
                mt_haplogroup = mt_call.haplogroup
                mt_quality = mt_call.quality
                mt_rank = mt_call.rank
                mt_found_polys = mt_call.mt_found_polys
                mt_private_mutations = mt_call.mt_private_mutations
                mt_private_nonsynonymous = mt_call.mt_private_nonsynonymous
                mt_qc_status = mt_call.mt_qc_status
            except MissingToolError:
                mt_reason = MT_REASONS["tool_missing"]
            except HaplogroupError as exc:
                logger.warning("Haplogrep 3 failed: %s", exc)
                mt_reason = MT_REASONS["tool_failed"]

    if settings.haplogrep_jar is not None:
        version_file = settings.haplogrep_jar.parent / "VERSION"
        if version_file.exists():
            try:
                mt_tool_version = version_file.read_text(encoding="utf-8").strip()
            except OSError:
                mt_tool_version = None

    # 2. Y chromosome call (yhaplo)
    y_haplogroup: str | None = None
    y_reason: str | None = None
    y_sites_used: int = 0
    y_tool_version: str | None = None

    # Gate order, first match wins: sex first — yhaplo is never run for a
    # sample that is not inferred male, even if the export carries Y-like rows.
    sex = _sex_class(provenance.inferred_sex)
    if sex is None:
        y_reason = Y_REASONS["sex_unknown"]
    elif sex != "male":
        y_reason = Y_REASONS["not_male"]
    elif array_path is None or not array_path.exists():
        y_reason = Y_REASONS["no_export"]
    elif provenance.build_original != 37:
        y_reason = Y_REASONS["assembly"]
    else:
        y_sites_used = write_y_genos(array_path, y_genos, sample_id=sample_id)
        if y_sites_used == 0:
            y_reason = Y_REASONS["no_y_calls"]
        else:
            try:
                run_yhaplo(y_genos, yhaplo_out, settings)
                y_call = parse_yhaplo(yhaplo_out)
                if y_call is None:
                    y_reason = Y_REASONS["uninformative"]
                else:
                    y_haplogroup = y_call
            except MissingToolError:
                y_reason = Y_REASONS["tool_missing"]
            except HaplogroupError as exc:
                logger.warning("yhaplo failed: %s", exc)
                y_reason = Y_REASONS["tool_failed"]

    try:
        resolved_yhaplo = shutil.which(settings.yhaplo_bin)
        if resolved_yhaplo:
            proc = subprocess.run(
                [resolved_yhaplo, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                y_tool_version = proc.stdout.strip().split()[-1]
    except Exception:
        y_tool_version = None

    return HaplogroupResult(
        mt_haplogroup=mt_haplogroup,
        mt_quality=mt_quality,
        mt_rank=mt_rank,
        mt_reason=mt_reason,
        mt_sites_used=mt_sites_used,
        mt_tool="Haplogrep",
        mt_tool_version=mt_tool_version,
        mt_tree=settings.haplogrep_tree,
        mt_found_polys=mt_found_polys,
        mt_private_mutations=mt_private_mutations,
        mt_private_nonsynonymous=mt_private_nonsynonymous,
        mt_qc_status=mt_qc_status,
        y_haplogroup=y_haplogroup,
        y_reason=y_reason,
        y_sites_used=y_sites_used,
        y_tool="yhaplo",
        y_tool_version=y_tool_version,
    )

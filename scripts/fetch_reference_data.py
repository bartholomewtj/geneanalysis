#!/usr/bin/env python3
"""One-time download of the reference data the pipeline needs.

Run this once per machine before the first analysis. The downloads are large
(tens of gigabytes for the imputation panel) and are cached under the data
directory, so subsequent analyses need no network access.

    uv run scripts/fetch_reference_data.py --what clinvar
    uv run scripts/fetch_reference_data.py --what clingen
    uv run scripts/fetch_reference_data.py --what gnomad-mt
    uv run scripts/fetch_reference_data.py --what ancestry
    uv run scripts/fetch_reference_data.py --what panel --chromosomes 1,2,3
    uv run scripts/fetch_reference_data.py --what all

Each dataset is fetched independently so a failure in one does not lose the
others, and existing files are skipped unless --force is passed.

Every compressed download is checked before it is kept. To check what is already
on disk — anything fetched before that check existed was never verified:

    uv run scripts/fetch_reference_data.py --verify

It decompresses each file to validate it, so allow several minutes for a full
panel, and re-fetch anything it names with --force.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gene_analyser.config import AUTOSOMES, settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("fetch")


class DownloadCorrupt(Exception):
    """A file transferred completely but did not survive its integrity check."""


# ClinGen's gene-disease validity summary: one row per curated gene-disease
# pair, with the mode of inheritance (MOI) and the classification level.
# Small (~1 MB), free, versioned, rebuilt server-side on request.
CLINGEN_URL = "https://search.clinicalgenome.org/kb/gene-validity/download"

CLINVAR_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/clinvar.vcf.gz"
CLINVAR_INDEX_URL = CLINVAR_URL + ".tbi"

# gnomAD v3.1 mitochondrial sites: homoplasmic and heteroplasmic frequencies
# across 56,434 genomes, GRCh38/rCRS, contig `chrM`. ~5 MB, one file.
GNOMAD_MT_URL = (
    "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1/"
    "vcf/genomes/gnomad.genomes.v3.1.sites.chrM.vcf.bgz"
)
GNOMAD_MT_INDEX_URL = GNOMAD_MT_URL + ".tbi"

# 1000 Genomes phase 3, called against GRCh38 by the NYGC. This is the panel to
# use for GRCh38 work: the older phase-3 release is GRCh37 and lifting it over
# introduces exactly the coordinate errors the conformance step then has to
# discard.
PANEL_BASE = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV"
)
PANEL_TEMPLATE = (
    PANEL_BASE
    + "/1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)

# PLINK-format genetic maps in GRCh38 coordinates, used by Beagle to model
# recombination rates. Without them Beagle assumes a constant rate, which
# measurably degrades accuracy.
GENETIC_MAP_URL = (
    "https://bochet.gcc.biostat.washington.edu/beagle/genetic_maps/plink.GRCh38.map.zip"
)

BEAGLE_JAR_URL = "https://faculty.washington.edu/browning/beagle/beagle.27Feb25.75f.jar"
BREF3_JAR_URL = "https://faculty.washington.edu/browning/beagle/bref3.27Feb25.75f.jar"


def gzip_is_intact(path: Path) -> bool:
    """Decompress a gzip/BGZF file end to end, checking every block's CRC.

    A completed transfer is not the same as an intact file. Two of the 22 panel
    VCFs arrived corrupt while matching the server's Content-Length byte for
    byte, so size proves nothing; only the CRC32 that gzip stores in each block
    catches damage in a file that looks whole. That is also why this needs no
    published checksum, which matters because the 1000 Genomes server does not
    publish any.

    Reading is chunked because these files decompress to tens of gigabytes.
    """
    decompressed = 0
    try:
        with gzip.open(path, "rb") as fh:
            while chunk := fh.read(8 * 1024 * 1024):
                decompressed += len(chunk)
    except (OSError, EOFError, zlib.error) as exc:
        # gzip raises BadGzipFile (an OSError) for a bad header and zlib.error
        # for a bad deflate stream; a truncated final block raises EOFError.
        logger.error("%s failed its integrity check: %s", path.name, exc)
        return False

    # An empty file decompresses to nothing without raising, so the loop above
    # cannot tell it from a valid one. No reference file this fetches is empty,
    # and a zero-byte artifact left at a cache path is exactly the failure that
    # gets skipped as "already present" on every later run.
    if decompressed == 0:
        logger.error("%s is empty", path.name)
        return False
    return True


def download(url: str, dest: Path, *, force: bool = False) -> Path:
    """Download a URL to a path, skipping when it already exists."""
    if dest.exists() and not force:
        logger.info(
            "%s already present (%s MB), skipping",
            dest.name,
            dest.stat().st_size // 1_000_000,
        )
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    # Verify before the rename, so a corrupt file never reaches the path that
    # later runs treat as cached. Getting this wrong is expensive rather than
    # noisy: a bad panel file surfaces hours into an imputation, or not at all.
    if dest.suffix == ".gz" and not gzip_is_intact(tmp):
        tmp.unlink(missing_ok=True)
        raise DownloadCorrupt(f"{dest.name} downloaded but failed its integrity check")

    # Rename only after a complete transfer so an interrupted download is never
    # mistaken for a cached file on the next run.
    tmp.rename(dest)
    return dest


def verify_cached(chromosomes: tuple[str, ...]) -> int:
    """Check the compressed reference files already on disk, returning the bad count.

    Downloads made before this check existed were never verified, and a corrupt
    one is indistinguishable from a good one until something reads it. Run this
    once against an existing data directory rather than assuming.
    """
    # Note: ClinGen gene-disease validity is a plain CSV, not a compressed file, so verify_cached does not check it.
    targets = [settings.clinvar_vcf] + [settings.panel_vcf(c) for c in chromosomes]
    missing = failed = 0

    for path in targets:
        if not path.exists():
            missing += 1
            continue
        if gzip_is_intact(path):
            logger.info("%s OK", path.name)
        else:
            failed += 1

    logger.info(
        "%d checked, %d failed, %d not present",
        len(targets) - missing,
        failed,
        missing,
    )
    if failed:
        logger.error(
            "Re-fetch the failures with --force, e.g. "
            "--what panel --chromosomes 7,13 --force"
        )
    return failed


def fetch_clinvar(force: bool) -> None:
    target = settings.clinvar_vcf
    download(CLINVAR_URL, target, force=force)
    download(CLINVAR_INDEX_URL, target.with_suffix(target.suffix + ".tbi"), force=force)
    logger.info("ClinVar ready at %s", target)


def fetch_gnomad_mt(force: bool) -> None:
    """Download the gnomAD v3.1 mitochondrial sites VCF and its tabix index.

    Stored as `.vcf.gz` rather than the upstream `.bgz` name on purpose:
    `download()` only runs `gzip_is_intact` when `dest.suffix == ".gz"`, so
    keeping the `.bgz` name would silently skip the integrity check. BGZF is
    gzip, so the check works on the same bytes.
    """
    target = settings.gnomad_mt_vcf
    download(GNOMAD_MT_URL, target, force=force)
    download(
        GNOMAD_MT_INDEX_URL, target.with_suffix(target.suffix + ".tbi"), force=force
    )
    logger.info("gnomAD mitochondrial sites VCF ready at %s", target)


def fetch_clingen(force: bool) -> None:
    target = settings.clingen_table
    download(CLINGEN_URL, target, force=force)
    try:
        if not target.exists() or target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            raise DownloadCorrupt(f"{target.name} is empty")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        header_idx = -1
        for idx, line in enumerate(lines[:20]):
            upper = line.upper()
            if "GENE SYMBOL" in upper and "MOI" in upper:
                header_idx = idx
                break
        if header_idx == -1:
            target.unlink(missing_ok=True)
            raise DownloadCorrupt(f"{target.name} missing GENE SYMBOL and MOI header")
        data_rows = [
            line
            for line in lines[header_idx + 1 :]
            if line.strip() and not line.startswith("+")
        ]
        if not data_rows:
            target.unlink(missing_ok=True)
            raise DownloadCorrupt(f"{target.name} has no data rows after header")
        logger.info(
            "ClinGen gene-disease validity ready at %s (%d rows)",
            target,
            len(data_rows),
        )
    except DownloadCorrupt:
        raise
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise DownloadCorrupt(f"{target.name} validation failed: {exc}") from exc


def fetch_jars(force: bool) -> None:
    jar_dir = settings.data_dir / "jars"
    beagle = download(BEAGLE_JAR_URL, jar_dir / "beagle.jar", force=force)
    bref3 = download(BREF3_JAR_URL, jar_dir / "bref3.jar", force=force)
    logger.info(
        "Set GENE_ANALYSER_BEAGLE_JAR=%s and GENE_ANALYSER_BREF3_JAR=%s", beagle, bref3
    )


HAPLOGREP_VERSION = "3.3.2"
HAPLOGREP_URL = (
    "https://github.com/genepi/haplogrep3/releases/download/"
    f"v{HAPLOGREP_VERSION}/haplogrep3-{HAPLOGREP_VERSION}-linux.tar.gz"
)
HAPLOGREP_TREE = "phylotree-rcrs@17.2"


def haplogrep_dir() -> Path:
    return settings.data_dir / "jars" / "haplogrep3"


def fetch_haplogrep(force: bool) -> None:
    """Download Haplogrep 3 and install its phylotree once.

    The tree is a plugin, not a jar resource: without this install step
    `classify` would have to reach raw.githubusercontent.com at run time, and
    the stage must never touch the network. See the spec for the evidence.
    """
    import tarfile

    target_dir = haplogrep_dir()
    tar_gz = target_dir / f"haplogrep3-{HAPLOGREP_VERSION}-linux.tar.gz"
    download(HAPLOGREP_URL, tar_gz, force=force)

    jar = target_dir / "haplogrep3.jar"
    if not jar.exists() or force:
        logger.info("Extracting %s -> %s", tar_gz.name, target_dir)
        try:
            with tarfile.open(tar_gz) as tf:
                tf.extractall(target_dir, filter="data")
        except TypeError:
            with tarfile.open(tar_gz) as tf:
                tf.extractall(target_dir)

    version_file = target_dir / "VERSION"
    version_file.write_text(HAPLOGREP_VERSION, encoding="utf-8")

    trees_dir = target_dir / "trees"
    trees_installed = trees_dir.exists() and any(trees_dir.iterdir())
    if not trees_installed or force:
        java_resolved = shutil.which(settings.java_bin)
        if java_resolved is None:
            logger.warning(
                "java not found on PATH; skipping tree installation. Run the install-tree "
                "command inside the container:\n"
                '  docker run --rm -v "${PWD}/data:/app/data" --entrypoint java gene-analyser:local '
                f"-jar /app/data/jars/haplogrep3/haplogrep3.jar install-tree {HAPLOGREP_TREE}"
            )
        else:
            logger.info("Installing phylotree %s for Haplogrep 3", HAPLOGREP_TREE)
            proc = subprocess.run(
                [java_resolved, "-jar", str(jar), "install-tree", HAPLOGREP_TREE],
                cwd=target_dir,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                logger.warning(
                    "Haplogrep 3 install-tree failed (exit %d): %s",
                    proc.returncode,
                    proc.stderr[:1000],
                )

    logger.info("Set GENE_ANALYSER_HAPLOGREP_JAR=%s", jar)


def fetch_genetic_maps(force: bool) -> None:
    import zipfile

    archive = settings.maps_dir / "plink.GRCh38.map.zip"
    download(GENETIC_MAP_URL, archive, force=force)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(settings.maps_dir)
    logger.info("Genetic maps extracted to %s", settings.maps_dir)


# The ancestry models are published per (panel, build). Everything this pipeline
# produces is GRCh38 by construction, and a model on another build would be
# projected against the wrong coordinates rather than failing loudly.
ANCESTRY_BUILD = "GRCh38"


def fetch_ancestry_models(force: bool) -> None:
    """Download the ancestry-PCA models: the scoring panel's, plus any fused with it.

    Small (a few parquet files each) and fetched from HuggingFace by just-prs
    itself, so this is nothing like the imputation panel. Until the extra models
    are here, `prs.infer_ancestry` silently makes the single-panel call it always
    did; once they are, the same call is fused across panels (issue #6).
    """
    from just_prs.ancestry import artifact_paths
    from just_prs.hf import pull_ancestry_model

    model_dir = settings.data_dir / "just-prs" / "ancestry"
    model_dir.mkdir(parents=True, exist_ok=True)

    # dict rather than set: the primary panel must be fetched first, and a panel
    # named twice must not be fetched twice.
    panels = dict.fromkeys(
        (settings.reference_panel, *settings.ancestry_consensus_panels)
    )
    for panel in panels:
        if (
            artifact_paths(model_dir, panel, ANCESTRY_BUILD)["sites"].exists()
            and not force
        ):
            logger.info("Ancestry model %s already present, skipping", panel)
            continue
        try:
            got = pull_ancestry_model(model_dir, panel, ANCESTRY_BUILD)
        except Exception as exc:  # noqa: BLE001 - one panel must not stop the rest
            logger.error("Ancestry model %s download failed: %s", panel, exc)
            continue
        if got is None:
            # Not an error: only some panels are published, and a missing extra
            # panel costs the consensus, not the ancestry call.
            logger.warning(
                "Ancestry model %s is not published for %s; ancestry will use the "
                "panels that are.",
                panel,
                ANCESTRY_BUILD,
            )
        else:
            logger.info("Ancestry model %s ready under %s", panel, model_dir)


def fetch_panel(chromosomes: tuple[str, ...], force: bool, convert: bool) -> None:
    """Download panel VCFs and optionally convert them to Beagle's bref3 format.

    bref3 is a compressed representation Beagle reads far faster than VCF; the
    conversion is a one-time cost that pays for itself on the first genome.
    """
    settings.panel_dir.mkdir(parents=True, exist_ok=True)

    for chrom in chromosomes:
        vcf = settings.panel_vcf(chrom)
        try:
            download(PANEL_TEMPLATE.format(chrom=chrom), vcf, force=force)
            download(
                PANEL_TEMPLATE.format(chrom=chrom) + ".tbi",
                vcf.with_suffix(vcf.suffix + ".tbi"),
                force=force,
            )
        except Exception as exc:  # noqa: BLE001 - one chromosome must not stop the rest
            logger.error("chr%s panel download failed: %s", chrom, exc)
            continue

        if convert:
            convert_to_bref3(chrom, force=force)


def convert_to_bref3(chrom: str, *, force: bool) -> Path | None:
    """Convert a panel VCF to bref3 using Browning's bref3 jar."""
    bref3_out = settings.panel_bref3(chrom)
    # Size, not just existence. A killed conversion used to leave an empty file
    # at the real path, which every later run skipped as done -- the chromosome
    # then failed inside Beagle, hours into an imputation, with nothing pointing
    # back to the conversion that never happened.
    if bref3_out.exists() and bref3_out.stat().st_size > 0 and not force:
        logger.info("chr%s bref3 already present, skipping", chrom)
        return bref3_out

    jar = settings.bref3_jar or (settings.data_dir / "jars" / "bref3.jar")
    if not Path(jar).exists():
        logger.warning(
            "bref3.jar not found at %s; skipping conversion. Beagle can read the "
            "VCF panel directly, just more slowly.",
            jar,
        )
        return None

    vcf = settings.panel_vcf(chrom)
    logger.info("Converting chr%s to bref3", chrom)

    # Both files are staged on local disk for the duration, because bref3 reads
    # the gzipped VCF in small chunks and the panel normally lives on a bind
    # mount. Measured inside the container: 512-byte reads run at 3.1 MB/s
    # against the mount and 471 MB/s against local disk. Read directly, chr1
    # produced 2 MB of output per minute and would have taken about eight hours
    # while using a tenth of a core -- the process was waiting, not working. The
    # bulk copy that avoids it moves at ~100 MB/s, so it costs under a minute.
    #
    # Staging needs room for one chromosome at a time -- about 3.5 GB at chr1,
    # released before the next one starts. Set TMPDIR if /tmp is small or is a
    # RAM-backed tmpfs, as it is on some Linux hosts.
    with tempfile.TemporaryDirectory(prefix=f"bref3-chr{chrom}-") as tmp:
        staged_vcf = Path(tmp) / vcf.name
        staged_out = Path(tmp) / bref3_out.name
        shutil.copyfile(vcf, staged_vcf)

        with staged_out.open("wb") as out:
            proc = subprocess.run(
                [settings.java_bin, "-jar", str(jar), str(staged_vcf)],
                stdout=out,
                stderr=subprocess.PIPE,
            )
        if proc.returncode != 0:
            # The head of the output, not the tail. A Java stack trace names the
            # exception on its first line and spends the rest on frames, so
            # tailing it showed "...CountedCompleter.exec" and hid the
            # ZipException that said the panel file was corrupt.
            logger.error(
                "bref3 conversion failed for chr%s: %s",
                chrom,
                proc.stderr.decode()[:1500],
            )
            return None

        # Land it under a partial name first. A half-written .bref3 at the real
        # path would be skipped as "already present" on the next run, and Beagle
        # would fail on it much later with nothing pointing back here.
        partial = bref3_out.with_name(bref3_out.name + ".partial")
        shutil.move(str(staged_out), str(partial))
        # Renaming onto an existing file raises PermissionError on a Windows
        # bind mount, so clear the old one first. Only --force reaches here with
        # a destination in place; the partial name still covers the interrupted
        # run, which is what this guards.
        bref3_out.unlink(missing_ok=True)
        partial.replace(bref3_out)

    return bref3_out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--what",
        choices=[
            "all",
            "clinvar",
            "clingen",
            "gnomad-mt",
            "panel",
            "maps",
            "jars",
            "ancestry",
            "haplogrep",
        ],
        default="all",
    )
    parser.add_argument(
        "--chromosomes", default="all", help="Comma-separated, or 'all'."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing files."
    )
    parser.add_argument(
        "--no-bref3", action="store_true", help="Skip bref3 conversion of the panel."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check the reference files already on disk instead of fetching anything.",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    chroms = (
        AUTOSOMES
        if args.chromosomes == "all"
        else tuple(c.strip() for c in args.chromosomes.split(","))
    )

    if args.verify:
        return 1 if verify_cached(chroms) else 0

    steps = {
        "jars": lambda: fetch_jars(args.force),
        "haplogrep": lambda: fetch_haplogrep(args.force),
        "clinvar": lambda: fetch_clinvar(args.force),
        "clingen": lambda: fetch_clingen(args.force),
        "gnomad-mt": lambda: fetch_gnomad_mt(args.force),
        "maps": lambda: fetch_genetic_maps(args.force),
        "ancestry": lambda: fetch_ancestry_models(args.force),
        "panel": lambda: fetch_panel(chroms, args.force, not args.no_bref3),
    }
    selected = steps if args.what == "all" else {args.what: steps[args.what]}

    failures = 0
    for name, step in selected.items():
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - report and continue to the next dataset
            logger.error("%s failed: %s: %s", name, type(exc).__name__, exc)
            failures += 1

    if failures:
        logger.error("%d dataset(s) failed. Rerun to retry just those.", failures)
        return 1
    logger.info("Reference data ready under %s", settings.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

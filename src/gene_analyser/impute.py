"""Stage 2 — phase and impute the array against a reference panel using Beagle 5.4.

Beagle is chosen over the SHAPEIT+IMPUTE2 pairing that older tools use because it
phases and imputes in a single pass, which removes an entire intermediate format
and its opportunities for mis-specification. It was also among the top performers
in SelfDecode's own published imputation benchmark.

Work proceeds one chromosome at a time. That keeps peak memory bounded by the
largest chromosome rather than the whole genome, and it makes a failure
recoverable: completed chromosomes are cached and skipped on a rerun.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import pysam
from pydantic import ValidationError

from . import atomicio, prs
from .config import AUTOSOMES, Settings, require_binary, require_file
from .conform import (
    ConformStats,
    apply_resolution,
    check_stats,
    is_palindromic,
    resolve_alleles,
    resolve_homref,
)
from .models import FILTER_RULE_ID, ChromosomeImputationQC, ImputationQC
from .results import source_fingerprint
from .vcfio import info_float, info_get

logger = logging.getLogger(__name__)


class ImputationError(RuntimeError):
    pass


def _panel_contig(panel_vcf: Path, chrom: str) -> str:
    """Return the panel's name for a chromosome ('1' vs 'chr1').

    Panels disagree on this and a mismatch yields zero overlap, which otherwise
    looks identical to genuinely absent data.
    """
    with pysam.VariantFile(str(panel_vcf)) as vf:
        contigs = set(vf.header.contigs)
    for candidate in (chrom, f"chr{chrom}"):
        if candidate in contigs:
            return candidate
    raise ImputationError(
        f"Panel {panel_vcf.name} has no contig for chromosome {chrom}. "
        f"Available contigs: {sorted(contigs)[:5]}..."
    )


def conform_chromosome(
    sample_vcf: Path,
    panel_vcf: Path,
    chrom: str,
    out_vcf: Path,
) -> ConformStats:
    """Write the sample's sites for one chromosome in the panel's allele representation.

    Only biallelic SNVs present in the panel survive. Sites are emitted with the
    panel's REF/ALT and the genotype recoded to match, so Beagle sees a fully
    consistent input.
    """
    stats = ConformStats(chrom=chrom)
    panel_chrom = _panel_contig(panel_vcf, chrom)

    with (
        pysam.VariantFile(str(sample_vcf)) as sample,
        pysam.VariantFile(str(panel_vcf)) as panel,
    ):
        sample_name = sample.header.samples[0]

        header = pysam.VariantHeader()
        header.add_line("##fileformat=VCFv4.2")
        header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
        for contig in panel.header.contigs.values():
            header.contigs.add(contig.name, length=contig.length)
        header.add_sample(sample_name)

        # Match the sample's own contig naming when querying it.
        sample_contigs = set(sample.header.contigs)
        sample_chrom = chrom if chrom in sample_contigs else f"chr{chrom}"
        if sample_chrom not in sample_contigs:
            logger.warning("Sample has no contig for chromosome %s; skipping", chrom)
            with pysam.VariantFile(str(out_vcf), "wz", header=header):
                pass
            return stats

        with pysam.VariantFile(str(out_vcf), "wz", header=header) as out:
            for rec in sample.fetch(sample_chrom):
                stats.total += 1

                if rec.ref is None or len(rec.ref) != 1:
                    stats.dropped_multiallelic += 1
                    continue

                # `ALT='.'` is an assayed homozygous-reference call, not a
                # missing one. Folding it into the multiallelic reject discarded
                # 52% of a real 677K array before Beagle ever saw it.
                homref = rec.alts is None
                if not homref and (len(rec.alts) != 1 or len(rec.alts[0]) != 1):
                    stats.dropped_multiallelic += 1
                    continue

                gt = rec.samples[sample_name].get("GT")
                if gt is None or any(a is None for a in gt):
                    stats.dropped_no_call += 1
                    continue
                gt_str = "/".join(str(a) for a in gt)

                # With no ALT the only representable genotype is 0/0; anything
                # else is a malformed record rather than a call to recode.
                if homref and gt_str != "0/0":
                    stats.dropped_no_call += 1
                    continue

                panel_rec = _find_panel_site(panel, panel_chrom, rec.pos)
                if panel_rec is None:
                    stats.dropped_not_in_panel += 1
                    continue

                if homref:
                    resolution = resolve_homref(rec.ref, panel_rec[0], panel_rec[1])
                    # One observed base cannot separate 0/0 from 1/1 at a
                    # palindromic panel site, so the panel's alleles decide
                    # ambiguity here rather than the sample's.
                    ambiguous = is_palindromic(panel_rec[0], panel_rec[1])
                else:
                    resolution = resolve_alleles(
                        rec.ref, rec.alts[0], panel_rec[0], panel_rec[1]
                    )
                    ambiguous = is_palindromic(rec.ref, rec.alts[0])

                if resolution is None:
                    if ambiguous:
                        stats.dropped_palindromic += 1
                    else:
                        stats.dropped_allele_mismatch += 1
                    continue

                setattr(stats, resolution, getattr(stats, resolution) + 1)
                ref, alt, new_gt = apply_resolution(
                    gt_str, resolution, panel_rec[0], panel_rec[1]
                )

                new = out.new_record(
                    contig=panel_chrom,
                    start=rec.pos - 1,
                    stop=rec.pos,
                    alleles=(ref, alt),
                    id=rec.id,
                )
                new.samples[sample_name]["GT"] = tuple(
                    int(a) if a != "." else None
                    for a in new_gt.replace("|", "/").split("/")
                )
                out.write(new)

    pysam.tabix_index(str(out_vcf), preset="vcf", force=True)

    for warning in check_stats(stats):
        logger.warning("%s", warning)
    # Every drop reason is printed, so kept + dropped reconciles against total.
    # Omitting multiallelic and no-call hid 5,034 of 5,289 dropped chr21 sites
    # and made a hom-ref bug look like an assembly problem.
    logger.info(
        "chr%s conformed: %d/%d kept (match=%d swap=%d flip=%d flip+swap=%d) "
        "dropped: not-in-panel=%d mismatch=%d palindromic=%d ineligible=%d "
        "no-call=%d",
        chrom,
        stats.kept,
        stats.total,
        stats.match,
        stats.swap,
        stats.flip,
        stats.flip_swap,
        stats.dropped_not_in_panel,
        stats.dropped_allele_mismatch,
        stats.dropped_palindromic,
        stats.dropped_multiallelic,
        stats.dropped_no_call,
    )
    return stats


def _find_panel_site(
    panel: pysam.VariantFile, chrom: str, pos: int
) -> tuple[str, str] | None:
    """Return the panel's (REF, ALT) at a position, or None.

    Only biallelic SNV panel records are eligible; a position carrying several
    panel records is skipped rather than arbitrarily resolved.
    """
    candidates = [
        (rec.ref, rec.alts[0])
        for rec in panel.fetch(chrom, pos - 1, pos)
        if rec.pos == pos
        and rec.ref
        and rec.alts
        and len(rec.alts) == 1
        and len(rec.ref) == 1
        and len(rec.alts[0]) == 1
    ]
    return candidates[0] if len(candidates) == 1 else None


def _conformed_contig(conformed_vcf: Path, chrom: str) -> str:
    """Name this chromosome the way the conformed VCF names it.

    `conform_chromosome` copies the panel's contigs into the output header, so a
    sample carrying '21' becomes 'chr21' when the panel uses that convention.
    The genetic map has to follow the output, not the input.
    """
    with pysam.VariantFile(str(conformed_vcf)) as vf:
        contigs = set(vf.header.contigs)
    return f"chr{chrom}" if f"chr{chrom}" in contigs else chrom


def _run_beagle(
    conformed_vcf: Path, chrom: str, out_prefix: Path, settings: Settings
) -> Path:
    """Invoke Beagle for one chromosome, returning the imputed VCF path."""
    java = require_binary(
        settings.java_bin, "Install a JRE (e.g. `apt install default-jre`)."
    )
    beagle = require_file(
        settings.beagle_jar,
        "beagle.jar",
        "Download Beagle 5.4 from https://faculty.washington.edu/browning/beagle/ "
        "and set GENE_ANALYSER_BEAGLE_JAR to its path.",
    )
    ref = require_file(
        settings.panel_bref3(chrom),
        f"Reference panel for chromosome {chrom}",
        "Run `scripts/fetch_reference_data.py` to download and convert the panel.",
    )

    cmd = [
        java,
        f"-Xmx{settings.beagle_memory_gb}g",
        "-jar",
        str(beagle),
        f"gt={conformed_vcf}",
        f"ref={ref}",
        f"out={out_prefix}",
        f"nthreads={settings.impute_threads}",
        # Emit posterior probabilities so downstream stages can distinguish a
        # confident imputed call from a coin flip.
        "ap=true",
        "gp=true",
    ]
    # The map must use the same contig naming as the file Beagle reads, and the
    # conformed VCF inherits the panel's naming rather than the sample's.
    genetic_map = settings.genetic_map(_conformed_contig(conformed_vcf, chrom))
    if genetic_map.exists():
        cmd.append(f"map={genetic_map}")
    else:
        logger.warning(
            "No genetic map for chr%s at %s; Beagle will assume a constant "
            "recombination rate, which reduces accuracy.",
            chrom,
            genetic_map,
        )

    logger.info("Running Beagle on chr%s", chrom)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ImputationError(
            f"Beagle failed on chromosome {chrom} (exit {proc.returncode}).\n"
            f"stderr:\n{proc.stderr[-3000:]}"
        )

    # Append, never with_suffix. Beagle treats `out=` as a prefix and writes
    # `<prefix>.vcf.gz`, but the prefix here ends in ".imputed", which
    # with_suffix reads as an extension and replaces -- so it looked for
    # chr21.vcf.gz while Beagle wrote chr21.imputed.vcf.gz, and every run failed
    # after the imputation had already succeeded.
    imputed = out_prefix.with_name(out_prefix.name + ".vcf.gz")
    if not imputed.exists():
        raise ImputationError(
            f"Beagle reported success but produced no output at {imputed}."
        )
    pysam.tabix_index(str(imputed), preset="vcf", force=True)
    return imputed


def _is_symbolic(rec) -> bool:
    """True when any ALT is a symbolic allele or a breakend rather than bases.

    `<DEL>`/`<INS>`/`<CN0>` are angle-bracketed; breakends carry `[` or `]`.
    Both describe a rearrangement rather than a sequence, so neither can be
    matched against a scoring file or a variant database by allele.
    """
    return any(
        alt is None or alt.startswith("<") or "[" in alt or "]" in alt
        for alt in (rec.alts or ())
    )


@dataclass
class FilterStats:
    """What `filter_by_dr2` saw, so kept + dropped reconciles from one log line."""

    total: int = 0
    kept_measured: int = 0
    kept_imputed: int = 0
    kept_ancestry_exempt: int = 0
    dropped_low_dr2: int = 0
    dropped_no_dr2: int = 0
    dropped_symbolic: int = 0
    dr2_sum: float = 0.0

    @property
    def kept(self) -> int:
        return self.kept_measured + self.kept_imputed + self.kept_ancestry_exempt

    @property
    def mean_dr2(self) -> float | None:
        """Mean DR2 over kept *imputed* sites only.

        Averaging measured sites in would report the quality of observations
        that were never in question and hide the quality of the inferences,
        which is the only thing DR2 grades. Ancestry-exempt sites (issue #60)
        are excluded for the same reason: they are kept *despite* a DR2 nobody
        trusts for general use, so averaging them in would report the
        imputation as worse than it was at the sites that passed on merit.
        """
        return (self.dr2_sum / self.kept_imputed) if self.kept_imputed else None


def filter_by_dr2(
    imputed_vcf: Path,
    out_vcf: Path,
    min_dr2: float,
    *,
    ancestry_positions: frozenset[int] = frozenset(),
) -> FilterStats:
    """Keep only sites whose imputation was confident enough to use.

    Beagle's DR2 estimates the squared correlation between the imputed dosage and
    the true genotype. Unfiltered output includes millions of essentially random
    calls at rare sites; retaining them would inflate the headline variant count
    while degrading every score computed from it.

    Beagle 5.4 writes DR2 on *every* output marker, including the ones it was
    given rather than inferred, so "has no DR2" is not a usable test for "was
    measured". Gating on it that way deleted directly measured observations
    whose DR2 happened to fall under the floor -- issue #46, where the imputed
    VCF ended up holding *less* of the person's own data than the measured VCF
    it was built from. The gate here is instead `IMP`, Beagle's own statement
    that a marker was imputed rather than observed: anything unflagged is kept
    regardless of DR2, and the floor applies only to IMP-flagged records.

    Structural variants are dropped. The 1000G panel is the SNV+INDEL+SV
    release, so Beagle imputes deletions and insertions written as symbolic
    alleles (`<DEL>`, `<INS>`) carrying an `END` INFO field — but its output
    header declares only AF, DR2 and IMP. htslib therefore reads `END` as a
    string, and pysam raises `TypeError` on writing the record, which killed the
    whole stage after Beagle had already succeeded. Declaring `END` would fix
    the crash and keep records nothing downstream can use: a symbolic allele has
    no ACGT sequence, so it can never match a PGS scoring file or a ClinVar
    allele, and the same alleles already had to be stripped before PharmCAT.

    `ancestry_positions` exempts specific positions from the DR2 floor (issue
    #60): the floor is right for scoring and clinical calls, but it also drops
    most of the positions the just-prs ancestry model reads, making its
    coverage gate arithmetically unreachable. An IMP-flagged record at one of
    these positions is kept regardless of DR2 and counted separately in
    `FilterStats.kept_ancestry_exempt`; a symbolic allele or a measured record
    is decided before this check ever runs, so neither is affected.

    Returns a `FilterStats`.
    """
    stats = FilterStats()

    # `out_vcf` (chrN.filtered.vcf.gz) is the resume marker: `impute()` skips
    # any chromosome whose filtered file exists. Writing it in place meant an
    # interrupted run left a truncated file that later runs accepted as
    # complete (issue #39), so it lands under a partial name and is renamed
    # only after indexing succeeds. The index renames first: a stray .tbi
    # without its VCF is inert, the reverse is not.
    partial = out_vcf.with_name(out_vcf.name.replace(".vcf.gz", ".partial.vcf.gz"))
    with pysam.VariantFile(str(imputed_vcf)) as vin:
        with pysam.VariantFile(str(partial), "wz", header=vin.header) as vout:
            for rec in vin:
                stats.total += 1
                if _is_symbolic(rec):
                    stats.dropped_symbolic += 1
                    continue

                # Beagle 5.4 writes DR2 on *every* output marker, measured ones
                # included, so a missing DR2 does not mean "this site was
                # genotyped". IMP is Beagle's own statement that a marker was
                # imputed, and it is the only trustworthy signal here. Gating
                # on DR2 instead deleted directly measured observations whose
                # DR2 happened to fall under the floor, which is issue #46:
                # the imputed VCF held less of the person's data than the
                # measured VCF it was built from.
                if not info_get(rec, "IMP", False):
                    stats.kept_measured += 1
                    vout.write(rec)
                    continue

                dr2 = info_float(rec, "DR2")
                if dr2 is None or dr2 < min_dr2:
                    # Issue #60. The floor is right for scoring and wrong for
                    # ancestry: it drops most of the model's sites, so the
                    # coverage gate could never open however much was imputed.
                    # These are common variants chosen for population
                    # structure, and the model needs a dosage at a known site
                    # rather than rare-variant accuracy -- an unobserved site
                    # is mean-imputed toward the reference centroid, which is
                    # worse than a low-DR2 call at the same position.
                    if rec.pos in ancestry_positions:
                        stats.kept_ancestry_exempt += 1
                        vout.write(rec)
                        continue
                    if dr2 is None:
                        # An IMP site with no DR2 is an unquantifiable
                        # inference, so off-model it is dropped rather than
                        # trusted.
                        stats.dropped_no_dr2 += 1
                    else:
                        stats.dropped_low_dr2 += 1
                    continue

                stats.kept_imputed += 1
                stats.dr2_sum += dr2
                vout.write(rec)

    pysam.tabix_index(str(partial), preset="vcf", force=True)
    partial.with_name(partial.name + ".tbi").rename(
        out_vcf.with_name(out_vcf.name + ".tbi")
    )
    partial.rename(out_vcf)
    # Every drop reason reaches the log, so kept + dropped stays reconcilable
    # from the summary alone. A silent count here is what made the last
    # imputation bug read as an assembly problem.
    logger.info(
        "%s: %d records -> %d kept (%d measured, %d imputed, %d ancestry-exempt) "
        "dropped: low-DR2=%d no-DR2=%d symbolic=%d",
        imputed_vcf.name,
        stats.total,
        stats.kept,
        stats.kept_measured,
        stats.kept_imputed,
        stats.kept_ancestry_exempt,
        stats.dropped_low_dr2,
        stats.dropped_no_dr2,
        stats.dropped_symbolic,
    )
    return stats


_FILTERED_RE = re.compile(r"^chr(?P<chrom>[0-9A-Za-z]+)\.filtered\.vcf\.gz$")


def _cached_chromosomes(work: Path) -> dict[str, Path]:
    """Every chromosome with a completed filtered VCF in the work directory.

    The `.partial.vcf.gz` files `filter_by_dr2` writes mid-run do not match, so
    an interrupted chromosome is not picked up as complete.
    """
    found: dict[str, Path] = {}
    for path in sorted(work.glob("chr*.filtered*.vcf.gz")):
        match = _FILTERED_RE.match(path.name)
        if match:
            found[match.group("chrom")] = path
    return found


_AUTOSOME_ORDER = {chrom: i for i, chrom in enumerate(AUTOSOMES)}


def _chrom_sort_key(chrom: str) -> tuple[int, str]:
    """Genomic order for the merge, with anything non-autosomal after."""
    return (_AUTOSOME_ORDER.get(chrom, len(AUTOSOMES)), chrom)


def _cache_is_stale(cached: ChromosomeImputationQC | None, fingerprint: str) -> bool:
    """True only when the cache is *known* to come from a different input.

    An absent sidecar, or one written before fingerprinting existed, is
    unverifiable rather than wrong: treating it as stale would re-impute a whole
    genome on the first run after this change and would undo issue #47's rule
    that a sidecar-less cache degrades instead of failing. `--force` remains the
    way to rebuild something you do not trust.
    """
    return (
        cached is not None
        and cached.source_fingerprint is not None
        and cached.source_fingerprint != fingerprint
    )


def _cached_chrom_qc(
    chrom: str, filtered: Path, cached: ChromosomeImputationQC | None
) -> ChromosomeImputationQC:
    """QC for a chromosome taken from cache: the sidecar if it exists, else unknowns.

    A cache written before sidecars existed, or a run that died between the
    filtered VCF and its sidecar, can only recover the retained count.
    Everything else must say "unknown" rather than report zero (issue #47).
    """
    if cached is not None:
        return cached.model_copy(update={"chrom": chrom, "from_cache": True})
    logger.warning(
        "chr%s reused from cache with no recorded counters; QC for this "
        "chromosome will report unknown rather than zero. Rerun with --force "
        "to recompute it.",
        chrom,
    )
    return ChromosomeImputationQC(
        chrom=chrom,
        from_cache=True,
        sites_input=None,
        sites_conformed=None,
        sites_dropped_conform=None,
        sites_imputed=None,
        dropped_low_dr2=None,
        dropped_no_dr2=None,
        dropped_symbolic=None,
        sites_ancestry_exempt=None,
        sites_retained=_count_records(filtered),
    )


def impute(
    genotyped_vcf: Path,
    sample_id: str,
    settings: Settings,
    *,
    chromosomes: tuple[str, ...] = AUTOSOMES,
    force: bool = False,
) -> tuple[Path, ImputationQC]:
    """Impute the requested chromosomes and merge them with any already cached.

    The merged output is genome-wide by construction: every completed
    `chrN.filtered.vcf.gz` in the work directory goes into it, so re-running
    with `--chromosomes 21` refreshes chr21 without narrowing
    `imputed.grch38.vcf.gz` to it (issue #63).

    The cache is keyed on the genotyped VCF's content (issue #62), not on file
    existence: every cached chromosome is stamped with a fingerprint of the
    genotyped VCF that produced it, and a re-`ingest` that changes that file
    (merging a second vendor export, say) invalidates any chromosome whose
    recorded fingerprint no longer matches. A chromosome with no recorded
    fingerprint -- cached from before this existed -- is unverifiable rather
    than known-stale, so it is still reused, with a warning.

    Ancestry-model positions are exempt from the DR2 floor (issue #60): the
    floor is right for scoring and wrong for the ancestry model's coverage
    gate, which it made arithmetically unreachable. A chromosome cached from
    before this change keeps the old, unexempted filtering until it is
    rebuilt with `--force`; caches are not auto-invalidated by this change
    (though clinical consumers treat an unstamped chromosome as stale).
    """
    work = settings.sample_dir(sample_id) / "imputation"
    work.mkdir(parents=True, exist_ok=True)

    fingerprint = source_fingerprint(genotyped_vcf)
    source_consistent = True
    stale_carried: list[str] = []

    qc = ImputationQC(panel=settings.reference_panel, min_dr2=settings.min_dr2)
    contributions: dict[str, tuple[Path, ChromosomeImputationQC]] = {}
    no_output: dict[str, ChromosomeImputationQC] = {}
    # Loaded lazily, just before the first chromosome that actually needs
    # filtering (issue #60): a fully cached resume never pays for the model
    # load, and a missing/unloadable model means "no exemptions", never
    # "abort imputation".
    ancestry_positions: dict[str, frozenset[int]] | None = None

    for chrom in chromosomes:
        filtered = work / f"chr{chrom}.filtered.vcf.gz"
        chrom_qc = ChromosomeImputationQC(chrom=chrom)
        started = time.monotonic()

        if filtered.exists() and not force:
            cached = _read_qc_sidecar(_qc_sidecar(work, chrom))
            if _cache_is_stale(cached, fingerprint):
                # Issue #62. Reusing this would merge output built from a
                # superseded genotyped VCF into a file labelled as this one's.
                logger.warning(
                    "chr%s cached output was built from a different genotyped "
                    "VCF; re-imputing it.",
                    chrom,
                )
            else:
                if cached is not None and cached.source_fingerprint is None:
                    logger.warning(
                        "chr%s reused from cache with no recorded source; it "
                        "may have been imputed from a different genotyped VCF. "
                        "Rerun with --force to rebuild it.",
                        chrom,
                    )
                chrom_qc = _cached_chrom_qc(chrom, filtered, cached)
                logger.info("chr%s already imputed; reusing recorded counters", chrom)
                contributions[chrom] = (filtered, chrom_qc)
                continue

        panel_vcf = require_file(
            settings.panel_vcf(chrom),
            f"Panel VCF for chromosome {chrom}",
            "Run `scripts/fetch_reference_data.py` first.",
        )

        conformed = work / f"chr{chrom}.conformed.vcf.gz"
        cstats = conform_chromosome(genotyped_vcf, panel_vcf, chrom, conformed)
        chrom_qc.sites_input = cstats.total
        chrom_qc.sites_conformed = cstats.kept
        chrom_qc.sites_dropped_conform = cstats.dropped

        if cstats.kept == 0:
            logger.warning("chr%s: nothing conformed to the panel; skipping", chrom)
            chrom_qc.wall_seconds = round(time.monotonic() - started, 1)
            no_output[chrom] = chrom_qc
            continue

        imputed = _run_beagle(conformed, chrom, work / f"chr{chrom}.imputed", settings)
        if ancestry_positions is None:
            ancestry_positions = prs.ancestry_model_positions(settings) or {}
        fstats = filter_by_dr2(
            imputed,
            filtered,
            settings.min_dr2,
            ancestry_positions=ancestry_positions.get(chrom, frozenset()),
        )
        chrom_qc.sites_imputed = fstats.total
        chrom_qc.sites_retained = fstats.kept
        chrom_qc.dropped_low_dr2 = fstats.dropped_low_dr2
        chrom_qc.dropped_no_dr2 = fstats.dropped_no_dr2
        chrom_qc.dropped_symbolic = fstats.dropped_symbolic
        chrom_qc.sites_ancestry_exempt = fstats.kept_ancestry_exempt
        chrom_qc.mean_dr2 = fstats.mean_dr2
        chrom_qc.wall_seconds = round(time.monotonic() - started, 1)

        logger.info(
            "chr%s: %d imputed -> %d retained at DR2>=%.2f (mean DR2 %.3f, "
            "ancestry-exempt=%d) dropped: low-DR2=%d no-DR2=%d symbolic=%d in %.0fs",
            chrom,
            fstats.total,
            fstats.kept,
            settings.min_dr2,
            fstats.mean_dr2 or 0.0,
            fstats.kept_ancestry_exempt,
            fstats.dropped_low_dr2,
            fstats.dropped_no_dr2,
            fstats.dropped_symbolic,
            chrom_qc.wall_seconds,
        )
        chrom_qc.source_fingerprint = fingerprint
        chrom_qc.filter_rule = FILTER_RULE_ID
        # The filtered VCF is the resume marker, so the sidecar is written
        # after it lands. A crash in between leaves a cached chromosome with
        # no sidecar, which is exactly the "unrecorded" case above.
        _write_qc_sidecar(_qc_sidecar(work, chrom), chrom_qc)
        contributions[chrom] = (filtered, chrom_qc)

    # Issue #63. A subset run (`--chromosomes 21`) must not replace a
    # genome-wide `imputed.grch38.vcf.gz` with a one-chromosome file: every
    # downstream consumer (cli._ancestry_source, annotate, load_result) reads
    # that path and has no way to tell it is now partial, so ancestry would be
    # inferred from one chromosome and the report would present it as a whole
    # genome.
    # The merge is therefore every completed filtered VCF in the work
    # directory, not just the chromosomes this run was asked for.
    carried = []
    for chrom, filtered in _cached_chromosomes(work).items():
        if chrom in contributions:
            continue
        cached = _read_qc_sidecar(_qc_sidecar(work, chrom))
        if _cache_is_stale(cached, fingerprint):
            source_consistent = False
            stale_carried.append(chrom)
        contributions[chrom] = (filtered, _cached_chrom_qc(chrom, filtered, cached))
        no_output.pop(chrom, None)
        carried.append(chrom)
    if carried:
        logger.info(
            "Merging %d cached chromosome(s) outside this run's request so the "
            "genome-wide artifact is not narrowed: %s",
            len(carried),
            ", ".join(sorted(carried, key=_chrom_sort_key)),
        )
    if stale_carried:
        # Merging these anyway keeps the artifact genome-wide (#63); dropping
        # them would narrow it to this run's chromosomes, which is the bug #63
        # exists to prevent. The merge is instead marked inconsistent so
        # cli._ancestry_source refuses to treat it as matching the input.
        logger.warning(
            "%d cached chromosome(s) were built from a different genotyped VCF "
            "and are merged as-is: %s. imputed.grch38.vcf.gz is therefore "
            "mixed-source and will not be preferred for ancestry inference. "
            "Re-run `impute` for all chromosomes to rebuild it.",
            len(stale_carried),
            ", ".join(sorted(stale_carried, key=_chrom_sort_key)),
        )

    if not contributions:
        raise ImputationError(
            "No chromosome produced imputed output. Check that the reference panel "
            "matches the sample assembly (GRCh38)."
        )

    ordered = sorted(contributions, key=_chrom_sort_key)
    qc.chromosomes = [contributions[c][1] for c in ordered] + [
        no_output[c] for c in sorted(no_output, key=_chrom_sort_key)
    ]

    merged = settings.sample_dir(sample_id) / "imputed.grch38.vcf.gz"
    _concat([contributions[c][0] for c in ordered], merged)

    qc.source_fingerprint = fingerprint
    qc.source_consistent = source_consistent

    qc_path = settings.sample_dir(sample_id) / "imputation_qc.json"
    atomicio.write_model(qc_path, qc)

    logger.info(
        "Imputation complete: %d sites retained (%.1fx the input array density) -> %s",
        qc.total_retained,
        qc.density_gain or 0.0,
        merged,
    )
    return merged, qc


def _concat(parts: list[Path], out: Path) -> Path:
    """Concatenate per-chromosome VCFs, which are disjoint and already sorted.

    Each part declares only its own contig, so every record's contig index is
    0 within its part. The output header must carry every part's contig and
    each record must be translated to it before writing; untranslated, index 0
    resolves against the first part's header and all 22 chromosomes come out
    labelled chr1 — a file tabix only rejects when the positions happen to go
    backwards.
    """
    with pysam.VariantFile(str(parts[0])) as first:
        header = first.header.copy()
    for part in parts[1:]:
        with pysam.VariantFile(str(part)) as vin:
            for contig in vin.header.contigs.values():
                if contig.name not in header.contigs:
                    header.contigs.add(contig.name, length=contig.length)

    # Land under a partial name and rename only after indexing succeeds, so an
    # interrupted merge cannot leave a plausible-looking file at the path
    # `score` prefers (the #39 bug class). The index renames first: a stray
    # .tbi without its VCF is inert, the reverse is not.
    partial = out.with_name(out.name.replace(".vcf.gz", ".partial.vcf.gz"))
    with pysam.VariantFile(str(partial), "wz", header=header) as vout:
        for part in parts:
            with pysam.VariantFile(str(part)) as vin:
                for rec in vin:
                    rec.translate(vout.header)
                    vout.write(rec)
    pysam.tabix_index(str(partial), preset="vcf", force=True)
    partial.with_name(partial.name + ".tbi").rename(out.with_name(out.name + ".tbi"))
    partial.rename(out)
    return out


def _count_records(vcf: Path) -> int:
    with pysam.VariantFile(str(vcf)) as vf:
        return sum(1 for _ in vf)


def _qc_sidecar(work: Path, chrom: str) -> Path:
    """Where a chromosome's recorded counters live, beside its filtered VCF."""
    return work / f"chr{chrom}.qc.json"


def _write_qc_sidecar(path: Path, qc: ChromosomeImputationQC) -> None:
    """Land the counters under a partial name, rename once written.

    Same reasoning as the filtered VCF (#39): a half-written sidecar at the
    real path would be read back as truth on the next resume.
    """
    atomicio.write_model(path, qc)


def _read_qc_sidecar(path: Path) -> ChromosomeImputationQC | None:
    """Return recorded counters, or None if absent or unreadable.

    A corrupt sidecar degrades to "unknown" rather than killing a resume that
    has hours of imputation behind it.
    """
    if not path.exists():
        return None
    try:
        return ChromosomeImputationQC.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError, ValidationError, json.JSONDecodeError):
        return None

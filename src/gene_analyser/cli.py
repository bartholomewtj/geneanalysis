"""Command-line interface.

Each pipeline stage is a separate command, and every stage writes its output to
a predictable path under the sample directory. Imputation takes hours, so stages
are resumable: rerunning skips work whose artifacts already exist unless
`--force` is passed.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Annotated, NoReturn
from urllib.error import URLError

import typer

from . import atomicio
from . import haplogroups as haplogroups_stage
from . import ingest as ingest_stage
from . import lookup as lookup_stage
from . import pgx as pgx_stage
from . import prs as prs_stage
from . import relatives as relatives_stage
from . import report as report_stage
from . import results as results_stage
from .config import AUTOSOMES, MissingToolError, Settings, settings
from .models import AnalysisResult, GenotypeOrigin, SourceKind

app = typer.Typer(
    help="Analyse consumer DNA data: imputation, polygenic scores, "
    "clinical variants and pharmacogenomics.",
    no_args_is_help=True,
    add_completion=False,
)

logger = logging.getLogger(__name__)

# Maximum scores computed per trait query. Shared by `score --limit`,
# `run --limit` and analyse.ps1's `[int]$Limit`, which must agree --
# tests/test_scripts.py asserts the PowerShell default against this constant.
# `--covered` does not use this default: a cap of 6 would silently keep six
# traits and miss the point of walking the catalogue (issue #134).
DEFAULT_SCORE_LIMIT = 6

LOOPBACK_HOST = "127.0.0.1"
ALL_INTERFACES_HOST = "0.0.0.0"
# Runner contract (issue #140): scripts/run.ps1 publishes 127.0.0.1:<port>
# and sets this so uvicorn binds 0.0.0.0 *inside the container*. That is
# not --lan: the host mapping stays loopback, and no token is required.
# Honour only the exact value "1" -- a stray empty or "true" must not open
# all interfaces. Not a Settings field: .env must not become a LAN switch.
DOCKER_PUBLISH_ENV = "GENE_ANALYSER_DOCKER_PUBLISH"


def _serve_bind(lan: bool) -> tuple[str, str]:
    """(bind_host, url_host) for `serve`.

    --lan binds all interfaces and is wifi. The docker-publish env binds
    all interfaces inside a container whose runner already published
    loopback on the host -- fail-closed if the env is absent, so a raw
    `docker run -p 8001:8001` does not become LAN without a token.
    """
    if lan:
        return ALL_INTERFACES_HOST, ALL_INTERFACES_HOST
    if os.environ.get(DOCKER_PUBLISH_ENV) == "1":
        return ALL_INTERFACES_HOST, LOOPBACK_HOST
    return LOOPBACK_HOST, LOOPBACK_HOST


def _score_limit(*, covered: bool, limit: int | None) -> int | None:
    """Per-trait default is 6; `--covered` is uncapped unless `--limit` is set."""
    if limit is not None:
        return limit
    return None if covered else DEFAULT_SCORE_LIMIT


SampleOption = Annotated[str, typer.Option("--sample", "-s", help="Sample identifier.")]

ProfileOption = Annotated[
    Path | None,
    typer.Option(
        "--profile",
        help="Path to profile.json (age, sex at birth, current medications). "
        "Defaults to results/<sample>/profile.json. On Windows the pipeline "
        "runs in a container that only mounts data/, results/, resources/, "
        "src/ and scripts/, so a path outside those is not visible to it.",
    ),
]
RelativeOption = Annotated[
    list[str] | None,
    typer.Option(
        "--relative",
        help="Sample id of an already-analysed relative to cross-check "
        "against. Repeatable; pair each one with a --relation in the same "
        "order. Read-only: nothing is written into that sample's folder.",
    ),
]
RelationOption = Annotated[
    list[str] | None,
    typer.Option(
        "--relation",
        help="mother | father | sibling | child, one per --relative, in the "
        "same order.",
    ),
]


def _configure_logging(verbose: bool) -> None:
    """Set up logging, and pin our own level so a library cannot undo it.

    The second line is the load-bearing one. `basicConfig` only sets the *root*
    logger's level, and `gene_analyser.*` loggers have no level of their own, so
    they inherit whatever root happens to be set to at the moment a record is
    emitted. That is not stable: `polars_bio`, imported transitively by just-prs
    on the scoring path, runs `root_logger.setLevel(logging.WARN)` at import
    time (`polars_bio/logging.py`). Since every just-prs import in `prs.py` is
    deliberately lazy, that import happens *during* `score`, long after this
    function ran -- so `score` silently lost every INFO line while `impute`,
    which never imports just-prs, kept logging normally (issue #5).

    Setting the level on the package logger fixes it because propagation does
    not re-check ancestor logger levels: the record only has to clear its own
    logger's level, and then root's handlers emit it whatever root's level says.

    What this deliberately does not do is fight for root. Re-asserting root's
    level here cannot work -- the stomp happens later -- and chasing it with a
    post-import fixup would be whack-a-mole against every dependency. The cost
    is that third-party INFO logs stay suppressed even under --verbose, which
    was already true and is not what --verbose is for.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)-8s %(name)s: %(message)s",
    )
    logging.getLogger(__name__.split(".")[0]).setLevel(level)


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    data_dir: Annotated[
        Path | None, typer.Option(help="Reference data directory.")
    ] = None,
    results_dir: Annotated[Path | None, typer.Option(help="Output directory.")] = None,
) -> None:
    _configure_logging(verbose)
    if data_dir:
        settings.data_dir = data_dir
    if results_dir:
        settings.results_dir = results_dir


def _fail(exc: Exception) -> NoReturn:
    typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


# Errors a stage can raise that represent "this step cannot run here" rather than
# a bug — a missing reference panel, no Docker for PharmCAT, an unreachable
# catalogue. `run` degrades past these so the report still contains whatever did
# succeed.
#
# Deliberately NOT a bare `OSError`: that subsumes disk-full errors, general I/O
# failures and pysam's truncated-bgzf reads, so a genuinely corrupt artifact
# would degrade to a yellow "stage skipped" line and `run` would go on to render
# a complete-looking report over partial data (#65). `FileNotFoundError` and
# `URLError` are named explicitly instead: both are OSError subclasses, but both
# are "cannot run here" — a missing upstream artifact or an unreachable
# catalogue — not data corruption. Any other OSError must propagate and abort
# `run` before `report` is called.
STAGE_ERRORS = (
    MissingToolError,
    ingest_stage.IngestError,
    prs_stage.ScoringError,
    pgx_stage.PgxError,
    # An uninstalled optional tool (Haplogrep 3 / yhaplo) is "cannot run here", not a bug.
    haplogroups_stage.HaplogroupError,
    FileNotFoundError,
    URLError,
)


def _ancestry_source(sample: str) -> Path | None:
    """Pick the densest *current* VCF for ancestry inference, or None.

    Density is the right preference here: what the ancestry gate measures is
    coverage of the ancestry model's sites, and imputation is the only thing
    that lifts a consumer array over it -- the DR2 floor drops most model
    sites from a measured file, and the #60 exemption keeps them only in the
    imputed one (#60, #83). This is now the whole payoff of imputation for
    polygenic scores: scoring itself always reads the raw export (see
    `_scoring_source`), so what imputation buys is a percentile that can be
    ancestry-matched at all.

    The #62 staleness rules still decide: an imputed VCF built from superseded
    genotypes is treated as no imputed output at all, falling back to the
    measured VCF rather than inferring from data that no longer corresponds to
    this sample. Ancestry resolves to a population label rather than to
    coordinates, so it has no use for GenotypeOrigin and only the path is
    returned. None means nothing has been ingested yet.
    """
    out = settings.sample_dir(sample)
    imputed = out / "imputed.grch38.vcf.gz"
    genotyped = out / "genotyped.grch38.vcf.gz"

    if imputed.exists():
        reason = results_stage.stale_imputed_reason(out)
        if reason is None:
            return imputed
        logger.warning(
            "Ignoring %s and inferring ancestry from the measured genotypes "
            "instead: %s. Re-run `impute` to rebuild it.",
            imputed.name,
            reason,
        )

    if genotyped.exists():
        return genotyped

    return None


def _load_source_kind(sample: str) -> SourceKind:
    """Provenance source kind for PRS coverage, or VCF if it cannot be read.

    Missing or unreadable provenance is the conservative reading: do not
    credit absent scoring loci as reference observations.
    """
    try:
        return ingest_stage.load_provenance(sample, settings).source_kind
    except (ingest_stage.IngestError, ValueError) as exc:
        logger.warning(
            "Could not read provenance for %s (%s); treating the input as an "
            "unlabelled VCF for PRS coverage.",
            sample,
            exc,
        )
        return SourceKind.VCF


def _vcf_scoring_notice(kind: SourceKind) -> tuple[str, bool]:
    """User-facing note for a sequenced/VCF scoring path.

    Returns (message, is_warning). A whole-genome file is informed, not
    scared: both floors apply normally. Anything else cannot confirm that
    an absent locus is a reference call, so the measured-fraction floor
    will withhold most scores -- that is the reason, not missing diagnostics.
    """
    if kind is SourceKind.WGS:
        return (
            "Scoring a whole-genome VCF: absent scoring loci are read as "
            "reference calls under variant-only semantics, so both coverage "
            "floors apply normally.",
            False,
        )
    return (
        "Scoring a VCF whose absent loci cannot be confirmed as reference "
        "calls, so the measured-fraction floor will withhold most scores. "
        "That is the reason, not missing coverage diagnostics.",
        True,
    )


def _scoring_source(sample: str) -> tuple[Path, GenotypeOrigin]:
    """Pick the VCF for batch scoring, with its origin.

    This no longer prefers the imputed VCF. Preferring the imputed one only
    spent time parsing the denser file: a sequenced genome is scored from
    the measured VCF, and just-prs 0.7.7's `compute_prs_batch` already
    emits `weight_mass_coverage` and the fill / assumption counts both
    floors grade on. What still withholds most non-WGS VCFs is
    `measured_fraction` treating absent loci as untyped (#28, #292).

    This branch exists for genuine WGS/VCF input, where there is no raw vendor
    export to hand the array scorer. A vendor export must never reach it:
    `run` routes those to `score --array` unconditionally, because array data
    fed to `score_vcf`/`compute_prs_batch` gets neither LD-proxy recovery nor
    the array reading of absent loci.

    The origin is returned alongside the path rather than re-derived from the
    filename, so a renamed artifact cannot silently mislabel findings as
    measured and inflate their confidence in the report.
    """
    out = settings.sample_dir(sample)
    genotyped = out / "genotyped.grch38.vcf.gz"
    if genotyped.exists():
        return genotyped, GenotypeOrigin.MEASURED
    imputed = out / "imputed.grch38.vcf.gz"
    if imputed.exists():
        return imputed, GenotypeOrigin.IMPUTED

    raise FileNotFoundError(
        f"No genotypes found for sample {sample!r} under {out}. Run `ingest` first."
    )


def _merged_export_exists(sample: str) -> bool:
    """True when ingest wrote a merged export that is still on disk."""
    try:
        provenance = ingest_stage.load_provenance(sample, settings)
    except ingest_stage.IngestError:
        return False
    if not provenance.merged_export:
        return False
    return (settings.sample_dir(sample) / provenance.merged_export).exists()


def _merged_array_source(sample: str, array: Path) -> tuple[Path, str] | None:
    """Return (path, build) for the ingest-written merged export, if usable.

    Missing provenance, a missing file, the same path as `--array`, or a
    build the PGS Catalog does not publish all fall through to scoring
    `array` alone rather than failing the run.
    """
    try:
        provenance = ingest_stage.load_provenance(sample, settings)
    except ingest_stage.IngestError:
        return None
    name = provenance.merged_export
    if not name:
        return None
    merged = settings.sample_dir(sample) / name
    if not merged.exists():
        return None
    try:
        if merged.resolve() == array.resolve():
            return None
    except OSError:
        return None
    build = provenance.merged_export_build
    if not build:
        try:
            build = ingest_stage.detect_assembly(merged)
        except ingest_stage.IngestError:
            logger.warning(
                "Could not detect the assembly of merged export %s; scoring %s alone.",
                merged.name,
                array.name,
            )
            return None
    if build not in ("GRCh37", "GRCh38"):
        logger.warning(
            "Merged export %s is %s, which the PGS Catalog does not publish "
            "scoring files for; scoring %s alone.",
            merged.name,
            build,
            array.name,
        )
        return None
    return merged, build


@app.command()
def ingest(
    files: Annotated[list[Path], typer.Argument(help="Raw DNA export file(s).")],
    sample: SampleOption = "sample",
    source_kind: Annotated[
        SourceKind | None,
        typer.Option(
            help="Override what the input is: wgs, exome, vcf. "
            "Ignored for a vendor array export."
        ),
    ] = None,
) -> None:
    """Parse raw DNA export(s), merge them, and normalize to a GRCh38 VCF."""
    try:
        vcf, provenance = ingest_stage.ingest(
            list(files), sample, settings, source_kind=source_kind
        )
    except (ingest_stage.IngestError, MissingToolError) as exc:
        _fail(exc)
    typer.echo(f"{provenance.snp_count:,} variants from {provenance.source} -> {vcf}")


@app.command()
def impute(
    sample: SampleOption = "sample",
    chromosomes: Annotated[
        str, typer.Option(help="Comma-separated chromosomes, or 'all'.")
    ] = "all",
    force: Annotated[bool, typer.Option(help="Recompute cached chromosomes.")] = False,
) -> None:
    """Phase and impute against the reference panel (slow; hours per genome)."""
    from . import impute as impute_stage

    genotyped = settings.sample_dir(sample) / "genotyped.grch38.vcf.gz"
    if not genotyped.exists():
        _fail(FileNotFoundError(f"{genotyped} not found. Run `ingest` first."))

    chroms = (
        AUTOSOMES
        if chromosomes == "all"
        else tuple(c.strip() for c in chromosomes.split(","))
    )
    try:
        vcf, qc = impute_stage.impute(
            genotyped, sample, settings, chromosomes=chroms, force=force
        )
    except (impute_stage.ImputationError, MissingToolError) as exc:
        _fail(exc)
    # density_gain is None when total_input is 0. With QC sidecars a resumed
    # chromosome normally still carries its recorded sites_input; the gain is
    # only unknowable when the cache predates the sidecars (or a sidecar was
    # lost), in which case sites_input is None and contributes 0 to the total.
    gain = f" ({qc.density_gain:.0f}x input density)" if qc.density_gain else ""
    typer.echo(f"{qc.total_retained:,} variants retained{gain} -> {vcf}")
    if not qc.source_consistent:
        typer.secho(
            "Warning: some chromosomes were carried over from a different "
            "genotyped VCF, so this file will not be used for scoring. Re-run "
            "`impute` without --chromosomes to rebuild it.",
            fg=typer.colors.YELLOW,
            err=True,
        )


@app.command()
def score(
    sample: SampleOption = "sample",
    pgs: Annotated[
        str | None, typer.Option(help="Comma-separated PGS Catalog IDs.")
    ] = None,
    trait: Annotated[
        str | None, typer.Option(help="Trait to search the catalogue for.")
    ] = None,
    covered: Annotated[
        bool,
        typer.Option(
            "--covered",
            help="Score the best array-coverable model for every PGS Catalog "
            "trait, then rank by extremity. Exclusive with --pgs and --trait.",
        ),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(
            help="Maximum scores to compute. Default 6 per trait; no cap with --covered."
        ),
    ] = None,
    array: Annotated[
        Path | None,
        typer.Option(help="Score directly from a raw array file instead of a VCF."),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            help="Discard previously computed scores instead of merging with them."
        ),
    ] = False,
) -> None:
    """Compute polygenic scores with ancestry-matched percentiles.

    Results merge into any existing `prs.json` unless `--replace` is passed, so
    several traits can be built up across runs into one report. A trait query
    takes minutes and only one can be given per invocation, so overwriting would
    mean a multi-trait report could never be assembled. Merging by PGS ID also
    makes re-running a trait idempotent rather than duplicating its scores.
    A rerun that produces no coverage diagnostics does not displace an entry
    that has them; it is discarded with a warning, and `--replace` is the way to
    overwrite it anyway (issue #55). `--covered` walks the catalogue instead of
    naming traits (issue #134).

    After a multi-file ingest, provenance names a merged export in the sample
    dir. This command scores that file so extra assayed sites count, then
    falls back to `--array` for any score the merge covers worse. Both
    coverage floors still apply. A missing merged file, or one whose build
    the PGS Catalog does not publish, scores `--array` alone.
    """
    if covered and (pgs or trait):
        _fail(ValueError("--covered cannot be combined with --pgs or --trait."))
    # Infer before selection so covered/trait choices can prefer development ancestry.
    ancestry_source = _ancestry_source(sample)
    if ancestry_source is not None:
        ancestry = prs_stage.infer_ancestry(ancestry_source, settings)
    else:
        logger.warning(
            "No ingested VCF for %r, so ancestry cannot be inferred: percentiles "
            "will be unmatched and models cannot be preferred by training ancestry. Run `ingest` to enable both.",
            sample,
        )
        ancestry = None
    superpopulation = (
        ancestry.superpopulation
        if ancestry and ancestry.superpopulation != "UNKNOWN"
        else None
    )
    try:
        ids = prs_stage.select_scores(
            settings,
            pgs_ids=[p.strip() for p in pgs.split(",")] if pgs else None,
            trait_query=trait,
            covered=covered,
            limit=_score_limit(covered=covered, limit=limit),
            # On the array path, catalogue order is dominated by genome-wide
            # models that the coverage gate will withhold, so `limit` would be
            # spent computing scores the report cannot show. `--covered` applies
            # the same floor itself, so this is redundant there and harmless.
            array_ready_only=array is not None,
            superpopulation=superpopulation,
        )
    except prs_stage.ScoringError as exc:
        _fail(exc)

    if not ids:
        _fail(ValueError("No scores selected."))

    if array is not None:
        # Raw array files are scored through the array path specifically because
        # it applies LD-proxy substitution and MAF filling, which recover a large
        # share of the scoring variants a 650K chip does not carry. Feeding the
        # sparse VCF to the batch scorer instead would lose that recovery.
        #
        # The assembly is detected rather than assumed: this path reads the raw
        # vendor file, which has not been through ingest's remap to GRCh38.
        try:
            build = ingest_stage.detect_assembly(array)
        except ingest_stage.IngestError as exc:
            _fail(exc)
        if build not in ("GRCh37", "GRCh38"):
            _fail(
                ValueError(
                    f"{array.name} is {build}, which the PGS Catalog does not "
                    "publish scoring files for. Run the imputed path instead — "
                    "`ingest` remaps to GRCh38 — or convert the file first."
                )
            )
        logger.info("Scoring %s as %s", array.name, build)
        paired = _merged_array_source(sample, array)
        if paired is not None:
            merged, merged_build = paired
            logger.info("Scoring merged export %s as %s", merged.name, merged_build)
            findings = prs_stage.score_array_pair(
                merged,
                array,
                ids,
                settings,
                merged_build=merged_build,
                primary_build=build,
                merged_format="23andme",
            )
        else:
            findings = prs_stage.score_array(array, ids, settings, genome_build=build)

        # Scoring reads the raw export, for the LD-proxy and MAF-fill recovery
        # that only the array scorer applies. Ancestry cannot: just-prs infers it
        # from a VCF. Use the densest current one -- the imputed VCF when a
        # non-stale one exists (#28: the sparse genotyped VCF was hardcoded
        # here, so the coverage gate refused even after a successful impute) --
        # and accept unmatched percentiles when nothing has been ingested,
        # rather than defaulting to a European reference.
    else:
        try:
            source, origin = _scoring_source(sample)
        except FileNotFoundError as exc:
            _fail(exc)
        source_kind = _load_source_kind(sample)
        notice, scare = _vcf_scoring_notice(source_kind)
        if scare:
            logger.warning(notice)
        else:
            logger.info(notice)
        findings = prs_stage.score_vcf(
            source, ids, settings, origin=origin, source_kind=source_kind
        )
    # Both scorers percentile against a theoretical distribution because neither
    # takes an ancestry argument. The inference above is what makes a matched
    # percentile possible, and until #86 it was written to ancestry.json and
    # otherwise thrown away.
    findings = prs_stage.label_dev_ancestry(findings, superpopulation, settings)
    findings = prs_stage.apply_ancestry_percentiles(findings, ancestry, settings)

    computed = len(findings)
    if covered:
        findings = prs_stage.keep_disagreeing_pairs(findings, settings)

    out = settings.sample_dir(sample)
    out.mkdir(parents=True, exist_ok=True)

    # Every requested score failed. Writing that out is the damaging half: under
    # `--replace` an empty list overwrites a good prs.json, and exiting 0 tells a
    # detached container, a script or an ADW phase that scoring succeeded. That
    # is how a real run lost 16 scores -- a mangled `--pgs` argument produced one
    # unresolvable ID, every score "failed", and the empty result was written
    # over the previous run's results with exit code 0.
    #
    # Distinct from #66, which was an interrupted write leaving truncated JSON.
    # This write completed; it just had nothing in it. Fail before touching disk
    # so the previous scores survive, and let `run` degrade past it via
    # STAGE_ERRORS as it does for any other scoring failure.
    if computed == 0:
        _fail(
            prs_stage.ScoringError(
                f"No scores computed from {len(ids)} requested "
                f"({', '.join(ids[:5])}{', ...' if len(ids) > 5 else ''}); "
                f"leaving {out / 'prs.json'} unchanged."
            )
        )

    prs_path = out / "prs.json"
    if replace:
        if prs_path.exists():
            logger.warning("--replace: discarding every score already in %s.", prs_path)
    else:
        findings = _merge_prs(prs_path, findings)

    atomicio.write_models(prs_path, findings)
    if ancestry:
        atomicio.write_model(out / "ancestry.json", ancestry)

    typer.echo(
        f"Computed {computed} of {len(ids)} requested scores; "
        f"{len(findings)} total -> {prs_path}"
    )


def _merge_prs(path: Path, fresh: list) -> list:
    """Combine newly computed scores with those already on disk.

    Keyed on PGS ID so re-running a trait refreshes its scores rather than
    duplicating them. That is idempotent only *within* one scoring path
    (issue #55): the VCF batch scorer reports no weight-mass coverage and no
    fill counts, so a VCF-path rerun of an ID that was scored from the array
    used to overwrite a gradeable entry with an ungradeable one — the report
    then withheld the new score and the old one no longer existed, so the
    finding vanished with no record of what was lost. A rerun that carries no
    coverage diagnostics therefore does not displace an entry that has them;
    it is discarded and the discard is logged. `--replace` is the way to
    overwrite anyway, and never reaches this function.

    Every other outcome is logged too, so a swap is never silent.

    A corrupt or hand-edited file is reported and discarded rather than
    aborting: losing a previous run's scores is recoverable by re-running
    them, whereas failing here would throw away the run that just finished,
    which may have taken an hour.
    """
    from .models import PRSFinding

    existing: list = []
    if path.exists():
        try:
            existing = [
                PRSFinding.model_validate(item)
                for item in json.loads(path.read_text(encoding="utf-8"))
            ]
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning(
                "Could not read existing scores at %s (%s); replacing them.", path, exc
            )

    merged = {f.pgs_id: f for f in existing}
    for f in fresh:
        prior = merged.get(f.pgs_id)
        if prior is not None:
            if prior.has_coverage_diagnostics and not f.has_coverage_diagnostics:
                logger.warning(
                    "Discarding the new %s score: it carries no coverage "
                    "diagnostics, and the existing entry does (weight-mass "
                    "coverage %.3f), so replacing it would lose a score the "
                    "report can grade. Pass --replace to overwrite anyway.",
                    f.pgs_id,
                    prior.weight_mass_coverage,
                )
                continue
            logger.info("Replacing the existing %s score with the new one.", f.pgs_id)
        merged[f.pgs_id] = f
    return list(merged.values())


@app.command()
def annotate(
    sample: SampleOption = "sample",
    min_stars: Annotated[
        int | None, typer.Option(help="Minimum ClinVar review stars.")
    ] = None,
    clinvar_limited: Annotated[
        bool | None,
        typer.Option(
            "--clinvar-limited/--no-clinvar-limited",
            help="Also list 1-star ClinVar records in a limited block.",
        ),
    ] = None,
) -> None:
    """Report pathogenic ClinVar variants the sample carries."""
    from . import carrier as carrier_stage
    from . import clinvar as clinvar_stage

    out = settings.sample_dir(sample)
    limited = settings.clinvar_limited if clinvar_limited is None else clinvar_limited
    findings = []

    inferred_sex = None
    source_kind = SourceKind.ARRAY
    try:
        provenance = ingest_stage.load_provenance(sample, settings)
        inferred_sex = provenance.inferred_sex
        source_kind = provenance.source_kind
    except (ingest_stage.IngestError, ValueError) as exc:
        # ValueError also catches pydantic's ValidationError, so a corrupt
        # provenance.json degrades the same way a missing one does.
        logger.warning(
            "No provenance for %s (%s); X calls will be treated as diploid "
            "unless the VCF says otherwise.",
            sample,
            exc,
        )

    genotyped = out / "genotyped.grch38.vcf.gz"
    if genotyped.exists():
        try:
            findings += clinvar_stage.annotate(
                genotyped,
                settings,
                origin=GenotypeOrigin.MEASURED,
                min_stars=min_stars,
                limited=limited,
                inferred_sex=inferred_sex,
            )
        except MissingToolError as exc:
            _fail(exc)

    imputed = out / "imputed.grch38.vcf.gz"
    imputed_usable = None
    if imputed.exists():
        reason = results_stage.stale_imputed_reason(out, clinical=True)
        if reason is not None:
            logger.warning(
                "Skipping ClinVar annotation of %s: %s", imputed.name, reason
            )
        else:
            imputed_usable = imputed
            measured_positions = (
                clinvar_stage.assayed_positions(genotyped)
                if genotyped.exists()
                else set()
            )
            try:
                findings += [
                    f
                    for f in clinvar_stage.annotate(
                        imputed,
                        settings,
                        origin=GenotypeOrigin.IMPUTED,
                        min_stars=min_stars,
                        limited=limited,
                        inferred_sex=inferred_sex,
                    )
                    if (clinvar_stage.canonical_chrom(f.chrom), f.pos)
                    not in measured_positions
                ]
            except MissingToolError as exc:
                _fail(exc)

    if not genotyped.exists() and not imputed.exists():
        _fail(
            FileNotFoundError(
                f"No VCF found for sample {sample!r}. Run `ingest` first."
            )
        )

    atomicio.write_models(out / "clinical.json", findings)
    coverage = carrier_stage.count_coverage(
        clinvar_vcf=settings.clinvar_vcf,
        min_stars=min_stars
        if min_stars is not None
        else settings.clinvar_min_review_stars,
        min_dr2=settings.min_dr2,
        genotyped=genotyped if genotyped.exists() else None,
        imputed=imputed_usable,
        findings=[f for f in findings if f.evidence_tier != "limited"],
        source_kind=source_kind,
    )
    atomicio.write_models(out / "carrier_coverage.json", coverage)
    ingest_stage.update_provenance(
        sample,
        settings,
        clinvar_file_date=clinvar_stage.vcf_file_date(settings.clinvar_vcf),
        clinvar_limited=limited,
    )
    typer.echo(
        f"{len(findings)} clinically annotated variants -> {out / 'clinical.json'}"
    )
    typer.echo(
        f"carrier coverage for {len(coverage)} gene(s) -> {out / 'carrier_coverage.json'}"
    )


@app.command("prepare-pgx")
def prepare_pgx(sample: SampleOption = "sample") -> None:
    """Write a PharmCAT-ready VCF for a sample.

    Exists so PharmCAT can be run on the host, which is the only way on Windows:
    `pharmaco` shells out to `docker run`, which cannot work from inside the
    container. Without this preparation PharmCAT's preprocessor aborts on the
    ingested VCF.
    """
    out = settings.sample_dir(sample)
    source = out / "genotyped.grch38.vcf.gz"
    if not source.exists():
        _fail(FileNotFoundError(f"{source} not found. Run `ingest` first."))

    prepared, dropped = pgx_stage.prepare_input(source, out / "pgx_ready.vcf.gz")
    typer.echo(f"{dropped:,} unusable record(s) dropped -> {prepared}")


# Re-exported so existing callers (`cli._pgx_source`, `cli._stale_pgx_reason`,
# `cli.load_result`) keep working after the move into results.py (#33).
_pgx_source = results_stage.pgx_source
_stale_pgx_reason = results_stage.stale_pgx_reason


@app.command()
def pharmaco(
    sample: SampleOption = "sample",
    report_json: Annotated[
        Path | None,
        typer.Option(
            help="Parse an existing PharmCAT report instead of running PharmCAT. "
            "Needed when this runs inside a container, where `docker run` is "
            "unavailable."
        ),
    ] = None,
) -> None:
    """Call pharmacogenomic diplotypes and drug implications with PharmCAT."""
    out = settings.sample_dir(sample)
    source = _pgx_source(out)
    if source is None:
        _fail(
            FileNotFoundError(
                f"No VCF found for sample {sample!r}. Run `ingest` first."
            )
        )

    try:
        pgx_kind = ingest_stage.load_provenance(sample, settings).source_kind
    except (ingest_stage.IngestError, ValueError):
        pgx_kind = SourceKind.ARRAY

    try:
        findings = pgx_stage.analyse(
            source,
            sample,
            settings,
            origin=GenotypeOrigin.MEASURED,
            report_json=report_json,
            source_kind=pgx_kind,
        )
    except (pgx_stage.PgxError, MissingToolError) as exc:
        _fail(exc)

    atomicio.write_models(out / "pgx.json", findings)
    ingest_stage.update_provenance(
        sample,
        settings,
        pharmcat_version=pgx_stage.resolve_version(
            settings.pharmcat_image, report_json
        ),
    )
    typer.echo(f"{len(findings)} pharmacogenomic genes -> {out / 'pgx.json'}")


@app.command()
def panel(sample: SampleOption = "sample") -> None:
    """Score the curated variant catalogue against the sample's genotypes."""
    from . import panel as panel_stage

    out = settings.sample_dir(sample)
    source = out / "genotyped.grch38.vcf.gz"
    if not source.exists():
        _fail(FileNotFoundError(f"{source} not found. Run `ingest` first."))

    inferred_sex = None
    source_kind = SourceKind.ARRAY
    try:
        provenance = ingest_stage.load_provenance(sample, settings)
        inferred_sex = provenance.inferred_sex
        source_kind = provenance.source_kind
    except (ingest_stage.IngestError, ValueError) as exc:
        logger.warning("Could not read provenance for sex: %s", exc)

    imputed_vcf = None
    imputed = out / "imputed.grch38.vcf.gz"
    if imputed.exists():
        # Catalogue imputation uses the same clinical staleness guard as annotate.
        reason = results_stage.stale_imputed_reason(out, clinical=True)
        if reason is not None:
            logger.warning("Skipping catalogue scoring of %s: %s", imputed.name, reason)
        else:
            imputed_vcf = imputed

    findings = panel_stage.score(
        source,
        imputed_vcf=imputed_vcf,
        inferred_sex=inferred_sex,
        settings=settings,
        source_kind=source_kind,
    )
    atomicio.write_models(out / "panel.json", findings)
    typer.echo(f"{len(findings)} catalogue entries -> {out / 'panel.json'}")


@app.command()
def haplogroups(
    sample: SampleOption = "sample",
    array: Annotated[
        Path | None,
        typer.Option(
            help="Raw vendor export, for the Y call. Defaults to the file recorded "
            "in provenance.json. yhaplo's positions are GRCh37 only, so the "
            "Y call is skipped for a GRCh38 export."
        ),
    ] = None,
) -> None:
    """Maternal (mtDNA) and paternal (Y) lineage labels — ancestry, not health."""
    out = settings.sample_dir(sample)
    source = out / "genotyped.grch38.vcf.gz"
    if not source.exists():
        _fail(FileNotFoundError(f"{source} not found. Run `ingest` first."))

    try:
        provenance = ingest_stage.load_provenance(sample, settings)
    except (ingest_stage.IngestError, ValueError) as exc:
        _fail(exc)

    array_path = array
    if array_path is None and provenance.source_files:
        for sf in provenance.source_files:
            p = Path(sf)
            if p.exists():
                array_path = p
                break

    try:
        result = haplogroups_stage.analyse(
            source,
            sample,
            settings,
            provenance=provenance,
            array_path=array_path,
            work_dir=out / "haplogroups",
        )
    except (haplogroups_stage.HaplogroupError, MissingToolError) as exc:
        _fail(exc)

    atomicio.write_model(out / "haplogroups.json", result)
    summary_parts = []
    if result.mt_haplogroup:
        summary_parts.append(f"mtDNA {result.mt_haplogroup}")
    elif result.mt_reason:
        summary_parts.append("mtDNA not determined")
    if result.y_haplogroup:
        summary_parts.append(f"Y {result.y_haplogroup}")
    elif result.y_reason:
        summary_parts.append("Y not determined")
    summary = ", ".join(summary_parts) or "haplogroups recorded"
    typer.echo(f"{summary} -> {out / 'haplogroups.json'}")


@app.command()
def lookup(
    rsids: Annotated[
        list[str], typer.Argument(help="One or more rsIDs, e.g. rs429358.")
    ],
    sample: SampleOption = "sample",
) -> None:
    """What this sample's data says at each rsID: genotype, provenance
    (assayed / imputed with DR2 / not observed), ClinVar, PharmCAT, catalogue.

    Reads only the artifacts a finished run left behind; runs no stage and
    fetches nothing. "Not observed" and "unknown position" are answers, not
    errors -- an absent site is never treated as reference.
    """
    out = settings.sample_dir(sample)
    if not (out / "provenance.json").exists():
        _fail(FileNotFoundError(f"{out} has no provenance.json. Run `ingest` first."))
    try:
        result = results_stage.load_result(out)
    except results_stage.ResultError as exc:
        _fail(exc)
    items = lookup_stage.lookup(rsids, out, settings, result=result)
    typer.echo(lookup_stage.format_all(items))


@app.command()
def serve(
    sample: Annotated[str, typer.Option("--sample", "-s", help="Sample to view.")],
    port: Annotated[int, typer.Option("--port", "-p", help="Port to bind.")] = 8000,
    lan: Annotated[
        bool,
        typer.Option(
            "--lan",
            help="Bind on all network interfaces instead of loopback. Requires --token.",
        ),
    ] = False,
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            help="One-shot token required by --lan. A single request may present it.",
        ),
    ] = None,
) -> None:
    """Serve the local web viewer for a sample's analysis."""
    if lan and not token:
        _fail(ValueError("--lan requires --token to be set."))

    try:
        from . import viewer
    except ImportError:
        _fail(
            ImportError(
                "Viewer dependencies not installed. "
                "Install with `uv sync --extra viewer`."
            )
        )

    host, url_host = _serve_bind(lan)
    viewer_app = viewer.create_app(sample, lan_token=token if lan else None)
    typer.echo(f"Viewer -> http://{url_host}:{port}")
    viewer.run(viewer_app, host=host, port=port)


def _relative_pairs(
    sample: str, relative: list[str] | None, relation: list[str] | None
) -> list[tuple[str, str]]:
    """Pair --relative/--relation by position. Calls `_fail` on a bad pairing."""
    relatives = list(relative or [])
    relations = [(r or "").strip().casefold() for r in (relation or [])]
    if len(relatives) != len(relations):
        _fail(
            ValueError("Give one --relation for every --relative, in the same order.")
        )
    if relations.count("mother") > 1:
        _fail(ValueError("Give at most one --relation mother."))
    if relations.count("father") > 1:
        _fail(ValueError("Give at most one --relation father."))
    for rel_sample in relatives:
        if rel_sample == sample:
            _fail(ValueError("A sample cannot be its own relative."))
    return list(zip(relatives, relations, strict=True))


@app.command()
def report(
    sample: SampleOption = "sample",
    profile: ProfileOption = None,
    relative: RelativeOption = None,
    relation: RelationOption = None,
) -> None:
    """Render the HTML and Markdown reports from whatever stages have completed."""
    pairs = _relative_pairs(sample, relative, relation)
    try:
        result = load_result(sample, settings, profile_path=profile)
        if pairs:
            loaded = [
                relatives_stage.load_relative(rel_sample, rel, settings)
                for rel_sample, rel in pairs
            ]
            result = relatives_stage.cross_check(result, loaded)
    except (results_stage.ResultError, relatives_stage.RelativeError) as exc:
        _fail(exc)
    for path in report_stage.write_all(result, settings):
        typer.echo(f"Report -> {path}")


def load_result(
    sample: str, settings: Settings, profile_path: Path | None = None
) -> AnalysisResult:
    """Assemble an AnalysisResult from the artifacts each stage left behind.

    Compatible entry point: the reader itself lives in `results.py` so it can
    be imported without clinvar/pysam (#33). Missing stages degrade to empty
    sections rather than failing, so a partial pipeline still yields a
    readable report. A malformed `profile.json` is the exception -- see
    `results.load_profile` -- and raises `results.ResultError` rather than
    degrading, which `report`/`run` must let reach `_fail` uncaught.
    """
    return results_stage.load_result(settings.sample_dir(sample), profile_path)


@app.command()
def run(
    files: Annotated[list[Path], typer.Argument(help="Raw DNA export file(s).")],
    sample: SampleOption = "sample",
    trait: Annotated[
        list[str] | None, typer.Option(help="Trait to score; repeatable.")
    ] = None,
    pgs: Annotated[
        str | None, typer.Option(help="Comma-separated PGS Catalog IDs.")
    ] = None,
    covered: Annotated[
        bool,
        typer.Option(
            "--covered",
            help="Score the best array-coverable model for every PGS Catalog "
            "trait, then rank by extremity. Exclusive with --pgs and --trait.",
        ),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(
            help="Maximum scores to compute per trait. Default 6; no cap with --covered."
        ),
    ] = None,
    run_imputation: Annotated[
        bool,
        typer.Option(
            "--impute/--no-impute",
            help="Phase and impute against the reference panel first "
            "(hours; needs the 30-50 GB panel). Off by default.",
        ),
    ] = False,
    impute_force: Annotated[
        bool,
        typer.Option(
            "--impute-force",
            help="Recompute cached imputation chromosomes even when the cache looks valid. Requires --impute.",
        ),
    ] = False,
    skip_imputation: Annotated[
        bool,
        typer.Option(
            help="Deprecated: imputation is off by default now. Retained for "
            "compatibility with existing scripts and generated reports.",
            hidden=True,
        ),
    ] = False,
    skip_pharmaco: Annotated[
        bool,
        typer.Option(
            help="Skip the PharmCAT stage. analyse.ps1 passes this because it "
            "runs PharmCAT on the host instead -- inside the container there "
            "is no Docker socket for it.",
        ),
    ] = False,
    clinvar_limited: Annotated[
        bool | None,
        typer.Option(
            "--clinvar-limited/--no-clinvar-limited",
            help="Also list 1-star ClinVar records in a limited block.",
        ),
    ] = None,
    skip_haplogroups: Annotated[
        bool,
        typer.Option(help="Skip the haplogroup stage (mtDNA and Y lineage labels)."),
    ] = False,
    profile: ProfileOption = None,
    relative: RelativeOption = None,
    relation: RelationOption = None,
) -> None:
    """Run the full pipeline end to end.

    This is the single orchestrator: stage order, defaults and the
    scoring/ancestry routing live here, and both PowerShell runners delegate
    to it (issue #28). Stages that cannot run — a missing panel, no Docker
    for PharmCAT — are reported and skipped rather than aborting, so the
    report still contains everything that did succeed.

    ClinVar limited evidence is opt-in (`--clinvar-limited`) and off by default;
    it shows single-submitter records in a separate uncounted block.

    Imputation is opt-in (`--impute`, `--impute-force`). It does not change the polygenic
    scores: a vendor export is always scored by the array scorer reading the
    raw file, because that path applies LD-proxy recovery and MAF filling
    the VCF scorer does not. What imputation buys is ancestry-model coverage
    over the gate (#60, #83) — which is what lets percentiles be
    ancestry-matched at all — and a second, lower-confidence clinical tier.
    A sequenced VCF has no raw export and goes through `score_vcf`, graded
    on the same two floors (#292). A multi-file ingest writes a merged
    export that scoring reads so extra assayed sites count; any score the
    merge covers worse falls back to the first file. Both coverage floors
    still apply.

    Each `--trait` gets its own `score` call, with `--replace` on the first
    only, so a re-run starts clean but the remaining traits merge into it
    rather than wiping each other. `--pgs` makes one call with no trait,
    because explicit IDs already win inside `select_scores`. `--covered` is
    the same one-call shape, walking the catalogue instead of a named trait
    (issue #134).
    """
    ingest(files=list(files), sample=sample)

    # Not named `impute`: that would shadow the module-level `impute` command
    # this function calls.
    do_impute = run_imputation and not skip_imputation
    if do_impute:
        imputed = _try("Imputation", lambda: impute(sample=sample, force=impute_force))
        if not imputed:
            typer.secho(
                "Continuing without imputation; ancestry matching and the "
                "imputed clinical tier will be unavailable. The polygenic "
                "scores are unaffected — they come from the array either way.",
                fg=typer.colors.YELLOW,
                err=True,
            )

    # A direct Python caller may pass a bare string for one trait.
    traits = [trait] if isinstance(trait, str) else list(trait or [])
    if covered and (traits or pgs):
        _fail(ValueError("--covered cannot be combined with --pgs or --trait."))
    if traits or pgs or covered:
        # A vendor export is scored through the array scorer ALWAYS, whether
        # or not imputation ran: that path applies LD-proxy recovery and MAF
        # filling, and array floors still grade it (#28). A VCF input has no
        # raw export to read, so it falls through to `_scoring_source` and
        # `score_vcf` -- and `detect_assembly` inside `score` would choke on
        # a VCF, which is why `array` must be None there rather than the VCF
        # passed to the array path. Sequenced scores are graded on both
        # floors; most non-WGS VCFs fail the measured-fraction floor
        # visibly (#292).
        array = None if prs_stage.VCF_SUFFIXES.search(files[0].name) else files[0]
        if array is None:
            notice, scare = _vcf_scoring_notice(_load_source_kind(sample))
            typer.secho(
                notice,
                fg=typer.colors.YELLOW if scare else None,
                err=True,
            )
        elif len(files) > 1:
            if _merged_export_exists(sample):
                typer.secho(
                    "Scoring uses the merged export written by ingest, "
                    "falling back to the first file for any score the merge "
                    "covers worse.",
                    err=True,
                )
            else:
                typer.secho(
                    f"Scoring from {array.name} only; the merged superset "
                    f"from the other {len(files) - 1} file(s) never reaches "
                    f"polygenic scoring, because ingest did not write a "
                    f"merged export.",
                    fg=typer.colors.YELLOW,
                    err=True,
                )
        if pgs:
            _try(
                "Polygenic scoring",
                lambda: score(sample=sample, pgs=pgs, limit=limit, array=array),
            )
        elif covered:
            _try(
                "Polygenic scoring",
                lambda: score(
                    sample=sample,
                    covered=True,
                    limit=limit,
                    array=array,
                    replace=True,
                ),
            )
        else:
            for i, t in enumerate(traits):
                _try(
                    "Polygenic scoring",
                    lambda t=t, first=(i == 0): score(
                        sample=sample, trait=t, limit=limit, array=array, replace=first
                    ),
                )

    def run_annotate():
        if clinvar_limited is None:
            annotate(sample=sample)
        else:
            annotate(sample=sample, clinvar_limited=clinvar_limited)

    _try("ClinVar annotation", run_annotate)
    if not skip_pharmaco:
        _try("Pharmacogenomics", lambda: pharmaco(sample=sample))
    _try("Genome panel", lambda: panel(sample=sample))
    if not skip_haplogroups:
        array_for_y = None if prs_stage.VCF_SUFFIXES.search(files[0].name) else files[0]
        _try("Haplogroups", lambda: haplogroups(sample=sample, array=array_for_y))

    report(sample=sample, profile=profile, relative=relative, relation=relation)


def _try(label: str, step) -> bool:
    """Run a pipeline stage, reporting failure without aborting the run.

    Returns True on success. `typer.Exit` is caught because the stage commands
    signal failure through `_fail`, and STAGE_ERRORS covers the cases that reach
    here uncaught. Programming errors are deliberately not caught: they should
    surface as tracebacks rather than be reported as a skipped stage.
    """
    try:
        step()
    except typer.Exit as exc:
        if exc.exit_code:
            typer.secho(f"{label} skipped.", fg=typer.colors.YELLOW, err=True)
            return False
        return True
    except STAGE_ERRORS as exc:
        typer.secho(
            f"{label} skipped: {type(exc).__name__}: {exc}",
            fg=typer.colors.YELLOW,
            err=True,
        )
        return False
    return True


if __name__ == "__main__":
    app()

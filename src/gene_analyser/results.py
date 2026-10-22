"""Assemble an AnalysisResult from stage JSON artifacts.

Import-thin on purpose: this module imports only `models` and the stdlib, so a
report renderer or a future local app can load artifacts without dragging in
pysam (and therefore Docker on Windows). `cli.load_result` is a compatible
wrapper around `load_result` here.

Missing stages degrade to empty sections rather than failing. A missing
`provenance.json` is the exception: every result needs one, and ingest is what
writes it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from pydantic import ValidationError

from .models import (
    AnalysisResult,
    AncestryResult,
    ClinicalFinding,
    CarrierCoverage,
    FILTER_RULE_ID,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    PanelFinding,
    PgxFinding,
    PRSFinding,
    Profile,
    Provenance,
)

logger = logging.getLogger(__name__)


class ResultError(RuntimeError):
    """A sample directory cannot be assembled into an AnalysisResult."""


# Mitochondrial sample-level QC (issue #229). Haplogrep's private-mutation
# counts say whether this sample's MT reads look like a real genome (zero to
# three unexplained changes) or like a noisy array read (ten or more). The
# floors live in `Settings`; the routing here only trusts the recorded status.
_MT_CHROMS = frozenset({"m", "mt", "chrm", "chrmt"})

MT_QC_UNAVAILABLE_TEXT = (
    "Mitochondrial calls could not be quality-checked because the haplogroups "
    "stage did not run."
)


def is_mt_chrom(chrom: str | None) -> bool:
    """True for a canonical mitochondrial contig name ('M', 'MT', 'chrM', 'chrMT').

    Deliberately local to this module: `clinvar` imports pysam, and this module
    must stay import-thin (#33).
    """
    return (chrom or "").strip().lower() in _MT_CHROMS


def mt_noisy_artifact_reason(haplogroups: HaplogroupResult | None) -> str | None:
    """The exact sentence a noisy-MT sample's findings carry, or None.

    Shared with `lookup` so both print the same caveat in the same words.
    """
    if haplogroups is None or haplogroups.mt_qc_status != "noisy":
        return None
    private = haplogroups.mt_private_mutations or 0
    nonsyn = haplogroups.mt_private_nonsynonymous or 0
    return (
        f"This sample's mitochondrial reads carry {private} unexplained changes "
        f"({nonsyn} amino-acid changing) against its haplogroup; that is the "
        "platform, not the person. Set aside."
    )


def source_fingerprint(path: Path) -> str:
    """Content identity of the genotyped VCF an imputed artifact was built from.

    Issue #62: cached per-chromosome output and the merged imputed VCF used to
    be keyed on file existence alone, so a re-`ingest` (merging a second vendor
    export, say) left every cached chromosome silently in place and `score`
    kept preferring a merged file built from the old input.

    Hashes the raw bytes rather than reading the VCF, so a re-ingest that
    produces an identical file keeps the cache -- which size+mtime would not --
    and so a zero-byte stub can be fingerprinted in tests.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pgx_source(out: Path) -> Path | None:
    """The VCF `pharmaco` reads for this sample, or None if there is none.

    Pharmaco reads measured genotypes only. An imputed VCF is not a substitute
    for the specific positions that define a star allele (#66, #187). Shared
    with the staleness check so the two cannot disagree about which file
    produced `pgx.json`.
    """
    genotyped = out / "genotyped.grch38.vcf.gz"
    return genotyped if genotyped.exists() else None


def stale_pgx_reason(out: Path) -> str | None:
    """Why `pgx.json` cannot be trusted for the genotypes now on disk, or None.

    Issue #66. `pgx.json` records nothing about what produced it, so a re-ingest
    -- a new export, a corrected file -- leaves the previous run's diplotypes in
    place and `report` folds them into a fresh report with nothing marking them
    as old. A drug-gene result read as current when it came from other data is
    the same class of harm as an absent result read as a normal one, which is
    why `pgx.STRUCTURALLY_UNCALLABLE` exists. So it is dropped, not footnoted.

    Strictly older only: equal timestamps happen when both land in the same
    filesystem tick, and must count as fresh or a same-tick run would wrongly
    discard its own output. This mirrors `_imputed_staleness`.
    """
    pgx = out / "pgx.json"
    source = pgx_source(out)
    if not pgx.exists() or source is None:
        return None
    if pgx.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return (
            f"{pgx.name} predates {source.name}, so it describes genotypes that "
            "are no longer on disk. Re-run `pharmaco` to rebuild it."
        )
    return None


def read_imputation_qc(out: Path) -> ImputationQC | None:
    path = out / "imputation_qc.json"
    if not path.exists():
        return None
    return ImputationQC.model_validate_json(path.read_text(encoding="utf-8"))


def _read_imputation_qc_lenient(path: Path) -> ImputationQC | None:
    """Recorded imputation QC, or None if absent or unreadable.

    A corrupt QC file must not break scoring; it degrades to the mtime check.
    """
    if not path.exists():
        return None
    try:
        return ImputationQC.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def stale_imputed_reason(out: Path, *, clinical: bool = False) -> str | None:
    """Why the merged imputed VCF cannot be trusted for this input, or None.

    Order of decision:
    1. No genotyped or imputed VCF -- nothing to compare against / nothing to be stale, so usable.
    2. A readable `imputation_qc.json` with a recorded fingerprint or inconsistency flag decides.
    3. Otherwise, fall back to mtime ordering so pre-existing installs get some protection.
    4. When clinical=True: if QC is present and any chromosome was filtered under a different
       retention rule (or None, the pre-stamp state), refuse it for clinical annotation.
    """
    imputed = out / "imputed.grch38.vcf.gz"
    genotyped = out / "genotyped.grch38.vcf.gz"
    if not imputed.exists() or not genotyped.exists():
        return None

    qc = _read_imputation_qc_lenient(out / "imputation_qc.json")
    if qc is not None and not qc.source_consistent:
        return "it merges chromosomes built from more than one genotyped VCF"
    if qc is not None and qc.source_fingerprint is not None:
        if qc.source_fingerprint != source_fingerprint(genotyped):
            return "it was built from a different genotyped VCF"
    elif imputed.stat().st_mtime_ns < genotyped.stat().st_mtime_ns:
        return "it predates the current genotyped VCF"

    if clinical and qc is not None:
        if any(c.filter_rule != FILTER_RULE_ID for c in qc.chromosomes):
            return (
                "it contains chromosome(s) filtered under an older retention rule "
                "(no filter-rule id recorded); re-run impute --force to rebuild it"
            )

    return None


def _load_list(path: Path, model):
    if not path.exists():
        return []
    return [
        model.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]


def load_profile(out: Path, profile_path: Path | None = None) -> Profile | None:
    """Read profile.json, or None when there is none.

    A missing default file (`out / "profile.json"`) is a supported state --
    the profile is optional and the report renders exactly as it would
    without one. Everything else is an error, deliberately: a profile that
    exists but does not parse would otherwise disable the medication ranking
    in silence while the report still looked complete, and the reader would
    have no way to tell that their medication list was never consulted.

    An explicit `profile_path` that does not exist is always an error, even
    though the default path being absent is not -- the caller asked for a
    specific file, so a typo'd path should not be read as "no profile".
    """
    path = profile_path or (out / "profile.json")
    if not path.exists():
        if profile_path is not None:
            raise ResultError(f"No profile at {path}.")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ResultError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return Profile.model_validate(data)
    except ValidationError as exc:
        raise ResultError(f"{path} does not match the profile schema: {exc}") from exc


def load_result(out: Path, profile_path: Path | None = None) -> AnalysisResult:
    """Assemble an AnalysisResult from the artifacts each stage left behind.

    `out` is the sample directory (`results/<sample>/`). Missing stages degrade
    to empty sections rather than failing, so a partial pipeline still yields a
    readable report. Stale `pgx.json` is dropped the same way `cli.load_result`
    used to drop it. Stale imputed clinical findings are dropped similarly.

    `profile_path` overrides the default `out / "profile.json"` location; see
    `load_profile` for what counts as absent versus an error.
    """
    provenance_path = out / "provenance.json"
    if not provenance_path.exists():
        raise ResultError(
            f"No provenance at {provenance_path}; run the ingest stage first."
        )
    provenance = Provenance.model_validate(
        json.loads(provenance_path.read_text(encoding="utf-8"))
    )

    ancestry = None
    ancestry_path = out / "ancestry.json"
    if ancestry_path.exists():
        ancestry = AncestryResult.model_validate_json(
            ancestry_path.read_text(encoding="utf-8")
        )

    haplogroups = None
    haplogroups_path = out / "haplogroups.json"
    if haplogroups_path.exists():
        haplogroups = HaplogroupResult.model_validate_json(
            haplogroups_path.read_text(encoding="utf-8")
        )

    pgx = _load_list(out / "pgx.json", PgxFinding)
    stale_pgx = stale_pgx_reason(out)
    if stale_pgx and pgx:
        logger.warning("Ignoring stale pharmacogenomic results: %s", stale_pgx)
        pgx = []

    clinical = _load_list(out / "clinical.json", ClinicalFinding)
    imputed_reason = stale_imputed_reason(out, clinical=True)
    if imputed_reason and any(f.origin is GenotypeOrigin.IMPUTED for f in clinical):
        logger.warning("Ignoring stale imputed clinical findings: %s", imputed_reason)
        clinical = [f for f in clinical if f.origin is not GenotypeOrigin.IMPUTED]

    # Mitochondrial sample QC (issue #229). A sample whose MT reads carry many
    # private mutations against its haplogroup is a noisy array read, so a rare
    # pathogenic MT call from it is far more often a misread than a finding.
    # Applied in memory only — `clinical.json` on disk is never rewritten.
    # The sample-level statement supersedes a per-variant one (issue #244)
    # because it explains every MT call on this sample at once, and both
    # outcomes set the finding aside either way — only the sentence changes.
    # Imputed and nuclear findings are left exactly as the artifact recorded
    # them.
    mt_reason = mt_noisy_artifact_reason(haplogroups)
    if mt_reason:
        clinical = [
            f.model_copy(update={"artifact_reason": mt_reason})
            if (
                f.origin is GenotypeOrigin.MEASURED
                and is_mt_chrom(f.chrom)
            )
            else f
            for f in clinical
        ]

    imputation_qc = read_imputation_qc(out)
    imputed_vcf = out / "imputed.grch38.vcf.gz"
    imputation_qc_file = out / "imputation_qc.json"

    if imputed_reason is not None:
        imputation_status = "stale"
    elif (
        imputation_qc is not None
        and imputation_qc.chromosomes
        and all(c.from_cache for c in imputation_qc.chromosomes)
    ):
        imputation_status = "reused"
    elif not imputation_qc_file.exists() and not imputed_vcf.exists():
        imputation_status = "skipped"
    else:
        imputation_status = None

    return AnalysisResult(
        provenance=provenance,
        imputation=imputation_qc,
        imputation_status=imputation_status,
        ancestry=ancestry,
        prs=_load_list(out / "prs.json", PRSFinding),
        clinical=clinical,
        pgx=pgx,
        panel=_load_list(out / "panel.json", PanelFinding),
        carrier_coverage=_load_list(out / "carrier_coverage.json", CarrierCoverage),
        haplogroups=haplogroups,
        profile=load_profile(out, profile_path),
    )


__all__ = [
    "MT_QC_UNAVAILABLE_TEXT",
    "ResultError",
    "is_mt_chrom",
    "load_profile",
    "load_result",
    "mt_noisy_artifact_reason",
    "pgx_source",
    "read_imputation_qc",
    "source_fingerprint",
    "stale_imputed_reason",
    "stale_pgx_reason",
]

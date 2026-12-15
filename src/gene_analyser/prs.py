"""Stage 3 — polygenic scores with ancestry-matched percentiles.

All scoring maths is delegated to `just-prs`, which validates against PLINK2's
`--score` to r=1.0. Reimplementing it would add risk without adding capability,
so this module only orchestrates and translates into report types.

Two things here matter more than the score arithmetic:

**Ancestry drives interpretation.** A raw polygenic score is meaningless in
isolation; it only becomes interpretable as a percentile against a matched
reference population. The same score can be 20th percentile in one population
and 80th in another, so ancestry is inferred first and every percentile records
which population it was computed against.

**Coverage gates reporting.** A score whose variants are largely missing still
produces a number. Presenting it as a percentile would be the most misleading
thing this tool could do, so scores are graded on weight-mass coverage — the
share of total effect-weight actually observed — and gated before display.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from .config import Settings
from .models import (
    PGS_BROAD_ANCESTRY,
    AncestryResult,
    GenotypeOrigin,
    PRSFinding,
    SourceKind,
)

logger = logging.getLogger(__name__)

# Matched against the whole filename rather than Path.suffix, which sees only
# ".gz" for genotyped.grch38.vcf.gz.
VCF_SUFFIXES = re.compile(r"\.(vcf|bcf)(\.b?gz)?$", re.IGNORECASE)


class ScoringError(RuntimeError):
    pass


def _catalog(settings: Settings):
    from just_prs import PRSCatalog

    return PRSCatalog(cache_dir=settings.data_dir / "just-prs")


def _attr(obj: Any, *names: str, default=None):
    """Read the first present attribute, tolerating library field renames."""
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return default


def _require(obj: Any, name: str) -> Any:
    """Read an attribute that must exist, so an absent one fails loudly.

    `_attr`'s tolerance is right for optional fields and wrong for the coverage
    diagnostics. `PRSCatalog.infer_sample_ancestry` returns a `SampleAncestry`,
    which carries neither `coverage` nor `n_variants_used`; read through `_attr`
    those silently became 0.0 and 0, so every ancestry call looked like
    zero-evidence and was discarded by the guard in `infer_ancestry`. A missing
    field is a wiring error and must not be indistinguishable from a real zero.
    """
    if not hasattr(obj, name):
        raise ScoringError(
            f"{type(obj).__name__} has no {name!r}. just-prs returns different "
            "shapes from different ancestry entry points; this one cannot be "
            "graded for coverage, and defaulting it would silently discard a "
            "good call or accept a bad one."
        )
    return getattr(obj, name)


def to_ancestry_result(inference: Any, panel: str) -> AncestryResult:
    """Translate a just-prs ancestry inference into the report model."""
    return AncestryResult(
        panel=_attr(inference, "panel", default=panel),
        superpopulation=_attr(inference, "superpopulation", default="UNKNOWN"),
        confidence=float(_attr(inference, "confidence", default=0.0)),
        probabilities=dict(_attr(inference, "probabilities", default={}) or {}),
        fine_population=_attr(inference, "fine_population"),
        mixture=_attr(inference, "mixture"),
        mixture_method=_attr(inference, "mixture_method"),
        coverage=float(_require(inference, "coverage")),
        n_variants_used=int(_require(inference, "n_variants_used")),
    )


def fill_trait_names(
    findings: list[PRSFinding], settings: Settings
) -> list[PRSFinding]:
    """Fill in trait names the score result did not carry.

    `compute_array_prs` returns no `trait_reported`, so on the no-imputation
    path — the default — every finding had `trait=None` and both templates fell
    back to the ID, rendering `PGS000125 (PGS000125)`.

    Resolved per ID through `PRSCatalog.score_info_row` rather than threaded out
    of `select_scores`, because a trait query is not the only way scores are
    chosen: explicit `--pgs PGS000018` never runs a search at all, and would
    otherwise stay unnamed. The catalogue metadata is already cached under
    `data/just-prs`, so this needs no network.

    A lookup that fails leaves the name unset and the template falls back to the
    ID as before. A missing label is not worth failing a score that computed
    fine.
    """
    missing = [f for f in findings if not f.trait]
    if not missing:
        return findings
    try:
        catalog = _catalog(settings)
    except Exception as exc:  # noqa: BLE001 - naming is cosmetic, scoring is not
        logger.warning("Could not open the catalogue for trait names: %s", exc)
        return findings

    for finding in missing:
        try:
            row = catalog.score_info_row(finding.pgs_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("No trait name for %s: %s", finding.pgs_id, exc)
            continue
        name = (row or {}).get("trait_reported")
        if name:
            finding.trait = str(name)
    return findings


def to_prs_finding(
    result: Any, *, origin: GenotypeOrigin, absent_is_homref: bool = False
) -> PRSFinding:
    """Translate a just-prs score result into the report model.

    `ArrayPRSResult` carries array-specific coverage fields (proxied, MAF-filled,
    effective coverage) that the plain VCF `PRSResult` also reports in just-prs
    0.7.7; both are handled so the array and sequenced paths produce comparable
    findings. `absent_is_homref` is the WGS variant-only exception; default
    False keeps every array score and every older caller on array semantics.
    """
    performance = _attr(result, "performance")
    auroc = _attr(performance, "auroc", "AUROC") if performance else None

    absolute = _attr(result, "absolute_risk")
    absolute_pct = None
    if absolute is not None:
        # The unit follows the field name, never the magnitude. just-prs's
        # `AbsoluteRisk.absolute_risk` is documented as a probability
        # ("0.18 = 18% lifetime risk"); a `risk_percent` field, if a future
        # rename introduces one, is already a percent. The old magnitude
        # heuristic (raw <= 1.0 means fraction) read a genuine 0.4% as 0.004
        # of a percent-scale value and reported 40% -- a hundredfold
        # overstatement for exactly the rare-disease risks where the mistake
        # matters most (issue #94). `absolute_risk_percent` is just-prs's own
        # percent-named field (written by `enrich.py`, not the scoring path
        # this project calls today), so it is read the same unaltered way.
        pct = _attr(absolute, "risk_percent", "absolute_risk_percent")
        if pct is not None:
            absolute_pct = float(pct)
        else:
            raw = _attr(absolute, "absolute_risk", "risk")
            if raw is not None:
                absolute_pct = float(raw) * 100.0

    # `score` is the one field a finding cannot exist without, and just-prs
    # declares it required -- so its absence is a wiring error, not a data
    # condition. Defaulting it to 0.0 would hand a fabricated number to the
    # ancestry-percentile pass, which would then grade the fabrication against
    # a real reference distribution (issue #93). Same reasoning as `_require`:
    # absent must never be indistinguishable from zero.
    score = _require(result, "score")
    if score is None:
        raise ScoringError(
            f"{type(result).__name__}.score is None for "
            f"{_attr(result, 'pgs_id', default='unknown')}: a scoreless result "
            "cannot become a finding, and 0.0 would be a fabrication."
        )

    variants_total = int(_attr(result, "variants_total", default=0) or 0)
    variants_matched = int(_attr(result, "variants_matched", default=0) or 0)

    # No fallback. `effective_coverage` is an array-scorer field; the plain VCF
    # scorer does not report it, and substituting the raw match rate did not
    # give the grading "something meaningful" — it gave it the wrong quantity.
    # Match rate counts variants; the gate asks about effect-weight, and a score
    # can match most of its variants while missing the few carrying the signal.
    # `PRSFinding.confidence` now refuses to grade what it cannot grade, and
    # `AnalysisResult.reportable_prs` withholds it (issue #57). `match_rate` is
    # recorded separately below and stays available for diagnostics.
    # An unreported figure stays None rather than becoming 0.0, so prs.json
    # distinguishes "does not apply to this path" from "measured as zero" (#90).
    # Passed bare below, exactly like `weight_mass_coverage`: the field is
    # `float | None` and pydantic coerces a reported value itself.

    return PRSFinding(
        pgs_id=_attr(result, "pgs_id", default="unknown"),
        trait=_attr(result, "trait_reported"),
        score=float(score),
        percentile=_attr(result, "percentile"),
        z_score=_attr(result, "z_score"),
        percentile_method=_attr(result, "percentile_method"),
        ancestry_used=_attr(result, "ancestry"),
        variants_matched=variants_matched,
        variants_total=variants_total,
        match_rate=float(_attr(result, "match_rate", default=0.0) or 0.0),
        variants_proxied=int(_attr(result, "variants_proxied", default=0) or 0),
        variants_maf_filled=int(_attr(result, "variants_maf_filled", default=0) or 0),
        variants_assumed_hom_ref=int(
            _attr(result, "variants_assumed_hom_ref", default=0) or 0
        ),
        absent_is_homref=absent_is_homref,
        effective_coverage=_attr(result, "effective_coverage"),
        weight_mass_coverage=_attr(result, "weight_mass_coverage"),
        coverage_tier=_attr(result, "coverage_tier", default="unknown"),
        origin=origin,
        absolute_risk_pct=absolute_pct,
        auroc=float(auroc) if auroc is not None else None,
    )


def _log_ungradeable(findings: list[PRSFinding]) -> None:
    """Name the scores the report will withhold for want of coverage numbers.

    A score with no `weight_mass_coverage` cannot be graded and is withheld
    (issue #57). Withholding it silently is indistinguishable from failing to
    compute it, which sends the reader looking for the wrong bug.
    """
    ungradeable = [f.pgs_id for f in findings if not f.has_coverage_diagnostics]
    if ungradeable:
        logger.warning(
            "%d of %d scores carry no weight-mass coverage or variant counts "
            "and will be withheld from the report: %s",
            len(ungradeable),
            len(findings),
            ", ".join(ungradeable[:10]),
        )


def _match_rows(matches: Any) -> list[dict]:
    """Normalize whatever `PRSCatalog.search` returned into a list of dicts.

    just-prs returns a polars LazyFrame, so the previous `list(matches)` raised
    `TypeError: LazyFrame is not subscriptable`. Earlier releases returned record
    objects, and the CLI's `--trait` path is the only caller, so both shapes are
    accepted rather than pinning a version.
    """
    collect = getattr(matches, "collect", None)
    if callable(collect):
        matches = collect()

    to_dicts = getattr(matches, "to_dicts", None)
    if callable(to_dicts):
        return to_dicts()

    return [
        {"pgs_id": _attr(m, "pgs_id", "id"), "gsa_v3_array_ready": None}
        for m in matches
    ]


def _rank_by_strength(rows: list[dict]) -> list[dict]:
    """Variant count first, coverage as a tiebreak.

    Ordering by coverage alone looks right and is actively wrong: a 3-variant
    score is trivially 100% covered, so coverage-descending sorts the weakest
    predictors to the top. On the real type 2 diabetes query that returned the
    five smallest scores and dropped the 21-variant one — the only one of them
    worth reporting. Coverage establishes the chip can read the score; among
    those, more variants is the better model.

    Nulls sort last rather than first, which is why this is a Python sort and
    not a polars one.
    """
    return sorted(
        rows,
        key=lambda r: (
            r.get("n_variants") or 0,
            r.get("gsa_v3_coverage") or 0.0,
        ),
        reverse=True,
    )


def _coverage_floor_candidates(
    rows: list[dict], settings: Settings
) -> tuple[list[dict], str]:
    """Restrict to scores the chip is predicted to cover, same floor as reporting.

    Select on the catalogue's per-score array coverage against this project's
    own gate, rather than on its `gsa_v3_array_ready` boolean. The boolean is
    far stricter than the gate: for coronary artery disease it flags nothing
    at all, yet PGS000011 has 50 variants at 84% array coverage and is
    perfectly reportable. Reusing min_weight_mass_coverage keeps selection and
    reporting answering the same question, so a loosened threshold widens both
    together.

    Array coverage is a variant-count proxy for weight-mass coverage, not the
    same quantity, so this predicts the gate rather than pre-empting it; the
    gate still has the final say.
    """
    floor = settings.min_weight_mass_coverage
    candidates = [r for r in rows if (r.get("gsa_v3_coverage") or 0.0) >= floor]
    if candidates:
        return candidates, f"array coverage >= {floor:.0%}"
    # Older catalogue snapshots carry the flag but no coverage column.
    flagged = [r for r in rows if r.get("gsa_v3_array_ready")]
    return flagged, "flagged array-ready"


DEV_ANCESTRY_PARQUET = Path("metadata") / "score_development_ancestry.parquet"
MULTI_ANCESTRY_SHARE = 0.2


@lru_cache(maxsize=4)
def _dev_ancestry_table(path: Path) -> dict[str, dict]:
    if not path.exists():
        logger.warning(
            "Development ancestry table %s is missing; models cannot be preferred by training ancestry and scores will be labelled unknown",
            path,
        )
        return {}
    try:
        import polars as pl

        return {
            r["pgs_id"]: r for r in pl.read_parquet(path).to_dicts() if r.get("pgs_id")
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not read development ancestry table %s (%s); feature disabled",
            path,
            type(exc).__name__,
        )
        return {}


def _dev_ancestry(settings: Settings) -> dict[str, dict]:
    return _dev_ancestry_table(settings.data_dir / "just-prs" / DEV_ANCESTRY_PARQUET)


def _dev_share(row: dict, superpopulation: str) -> float:
    value = row.get("dev_ancestry_distribution")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return 0.0
    if not isinstance(value, dict):
        return 0.0
    label = PGS_BROAD_ANCESTRY[superpopulation]
    for key, amount in value.items():
        if str(key).strip().casefold() in {
            superpopulation.casefold(),
            label.casefold(),
        }:
            try:
                share = float(amount)
                return share / 100 if share > 1 else share
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def _ancestry_match(
    row: dict | None, superpopulation: str | None
) -> Literal["matched", "multi", "mismatched", "unknown"]:
    if not superpopulation or superpopulation.upper() not in PGS_BROAD_ANCESTRY:
        return "unknown"
    if row is None:
        return "unknown"
    sp = superpopulation.upper()
    expected = {sp.casefold(), PGS_BROAD_ANCESTRY[sp].casefold()}
    broad = str(row.get("dev_ancestry_broad") or "").strip().casefold()
    if broad in expected:
        return "matched"
    if row.get("dev_is_multi_ancestry") and _dev_share(row, sp) >= MULTI_ANCESTRY_SHARE:
        return "multi"
    return "mismatched"


def _trait_key(value: Any) -> str:
    if isinstance(value, dict):
        raw, fallback = value.get("trait_reported"), value.get("pgs_id")
    else:
        raw, fallback = getattr(value, "trait", None), getattr(value, "pgs_id", None)
    return str(raw or fallback or "").strip().casefold()


_SUBSCORE_SUFFIX = re.compile(r"\s*\(based on[^)]*\)\s*$", re.IGNORECASE)


def parent_trait_key(value: Any) -> str:
    """Casefolded trait with a PGS Catalog sub-score suffix stripped."""
    key = _trait_key(value)
    stripped = _SUBSCORE_SUFFIX.sub("", key).strip()
    return stripped or key


def parent_trait_label(finding: PRSFinding) -> str:
    """Display name: `finding.trait` with the same suffix stripped, original casing."""
    raw = finding.trait or finding.pgs_id
    if not raw:
        return ""
    stripped = _SUBSCORE_SUFFIX.sub("", raw).strip()
    return stripped or raw


@dataclass
class PrsTraitGroup:
    key: str
    trait: str  # parent_trait_label(primary)
    primary: PRSFinding
    members: tuple[PRSFinding, ...]  # everyone except primary, original relative order

    @property
    def findings(self) -> tuple[PRSFinding, ...]:
        return (self.primary, *self.members)


_MATCH_RANK = {"matched": 0, "multi": 1, "unknown": 2, "mismatched": 3}


def _primary_rank_key(f: PRSFinding) -> tuple[int, float]:
    match_rank = _MATCH_RANK.get(f.ancestry_match or "unknown", 2)
    cov = f.weight_mass_coverage
    cov_val = -cov if cov is not None else float("inf")
    return (match_rank, cov_val)


def _pick_primary(group: list[PRSFinding]) -> PRSFinding:
    return min(group, key=_primary_rank_key)


def group_prs_by_trait(findings: list[PRSFinding]) -> list[PrsTraitGroup]:
    """One group per parent trait, primary first.

    Input order is `reportable_prs` order (distance from the median). Groups
    themselves are ordered by the primary's distance from 50, so unusual
    traits still lead. Does not drop anyone.
    """
    groups_dict: dict[str, list[PRSFinding]] = {}
    for f in findings:
        groups_dict.setdefault(parent_trait_key(f), []).append(f)

    trait_groups: list[PrsTraitGroup] = []
    for key, group_findings in groups_dict.items():
        primary = _pick_primary(group_findings)
        members = tuple(f for f in group_findings if f is not primary)
        trait = parent_trait_label(primary)
        trait_groups.append(
            PrsTraitGroup(
                key=key,
                trait=trait,
                primary=primary,
                members=members,
            )
        )

    return sorted(
        trait_groups,
        key=lambda g: abs((g.primary.percentile or 50.0) - 50.0),
        reverse=True,
    )


def _ancestry_partition(rows, superpopulation, dev):
    """Stable partition: models trained in the sample's ancestry first."""
    if not superpopulation or not dev:
        return rows
    preferred, rest = [], []
    for row in rows:
        target = (
            preferred
            if _ancestry_match(dev.get(row.get("pgs_id")), superpopulation)
            in {"matched", "multi"}
            else rest
        )
        target.append(row)
    return preferred + rest


def _best_per_trait(
    rows: list[dict],
    *,
    superpopulation: str | None = None,
    dev: dict[str, dict] | None = None,
) -> list[dict]:
    """Keep one model per trait: strongest first.

    Ranking "where you are extreme" is about traits. Scoring five CAD models
    would crowd the report with the same question. Trait names are matched
    case-insensitively; a row with no trait name keeps its own PGS ID so it
    does not collapse into one anonymous bucket.
    """
    ordered = _ancestry_partition(_rank_by_strength(rows), superpopulation, dev)
    seen: set[str] = set()
    out: list[dict] = []
    for row in ordered:
        key = _trait_key(row)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
        if superpopulation and dev:
            cls = _ancestry_match(dev.get(row.get("pgs_id")), superpopulation) in {
                "matched",
                "multi",
            }
            alternatives = [
                candidate
                for candidate in ordered
                if _trait_key(candidate) == key
                and (
                    _ancestry_match(dev.get(candidate.get("pgs_id")), superpopulation)
                    in {"matched", "multi"}
                )
                != cls
            ]
            if alternatives:
                out.append(alternatives[0])
    return out


def _ids(rows: list[dict], limit: int | None) -> list[str]:
    ids = [i for i in (r.get("pgs_id") for r in rows) if i]
    return ids[:limit] if limit else ids


def _catalog_rows(
    catalog: Any, *, trait_query: str | None, covered: bool
) -> list[dict]:
    """Load catalogue rows for a trait search or the whole scores table."""
    if covered:
        scores = getattr(catalog, "scores", None)
        if callable(scores):
            return _match_rows(scores())
        # Older just-prs: empty search is a no-op filter and returns every row.
        return _match_rows(catalog.search(""))
    return _match_rows(catalog.search(trait_query))


def select_scores(
    settings: Settings,
    *,
    pgs_ids: list[str] | None = None,
    trait_query: str | None = None,
    covered: bool = False,
    limit: int | None = None,
    array_ready_only: bool = False,
    superpopulation: str | None = None,
) -> list[str]:
    """Resolve which PGS Catalog scores to compute.

    Explicit IDs win; otherwise a trait search or `--covered` is used. With
    none of those, the caller gets nothing rather than the full ~5,000-score
    catalogue, which would take hours and bury any signal.

    `array_ready_only` matters on the no-imputation path. A trait query returns
    scores in catalogue order, which is roughly chronological and dominated by
    genome-wide models; on a 650K array those fail the weight-mass coverage gate
    and are withheld, so `--limit 50` can spend an hour computing 50 scores that
    the report then refuses to show. Candidates are instead restricted to scores
    the catalogue says an array can cover, and ordered so the limit keeps the
    strongest of them.

    `--covered` (issue #134) walks the whole catalogue the same way: coverage
    floor, then one best model per trait. It does *not* fall through to scoring
    genome-wide models when nothing qualifies — that fallback is right for a
    named trait that only has huge models, and wrong when the question is
    "what can this chip actually cover".
    """
    if pgs_ids:
        return pgs_ids
    if not covered and trait_query is None:
        raise ScoringError(
            "Specify either explicit PGS IDs, a trait query, or --covered. "
            "Scoring the entire catalogue by default would take hours and "
            "produce an unreadable report."
        )
    dev = _dev_ancestry(settings) if superpopulation else {}
    catalog = _catalog(settings)
    rows = _catalog_rows(catalog, trait_query=trait_query, covered=covered)
    total = len(rows)

    if covered:
        candidates, basis = _coverage_floor_candidates(rows, settings)
        if not candidates:
            raise ScoringError(
                "No PGS Catalog scores meet the array coverage floor "
                f"({settings.min_weight_mass_coverage:.0%}). Nothing to score."
            )
        chosen = _best_per_trait(candidates, superpopulation=superpopulation, dev=dev)
        logger.info(
            "Covered-catalog selection: %d of %d scores usable on an array "
            "(%s), %d after one-per-trait",
            len(candidates),
            total,
            basis,
            len(chosen),
        )
        return _ids(chosen, limit)

    if array_ready_only:
        candidates, basis = _coverage_floor_candidates(rows, settings)

        if candidates:
            rows = _ancestry_partition(
                _rank_by_strength(candidates), superpopulation, dev
            )
            logger.info(
                "Trait query %r matched %d scores, %d usable on an array (%s)",
                trait_query,
                total,
                len(rows),
                basis,
            )
        else:
            # Attempt them rather than returning nothing — some traits are only
            # modelled genome-wide, and the gate still decides what is shown.
            # Order best-covered first so a limit takes the least bad of them;
            # catalogue order would lead with a multi-million-variant score at
            # 7% coverage, which is guaranteed to be withheld.
            rows = _ancestry_partition(
                sorted(
                    rows,
                    key=lambda r: (
                        r.get("gsa_v3_coverage") or 0.0,
                        r.get("n_variants") or 0,
                    ),
                    reverse=True,
                ),
                superpopulation,
                dev,
            )
            logger.warning(
                "Trait query %r matched %d scores, none with array coverage >= "
                "%.0f%%. Scoring the best-covered anyway; expect most to be "
                "withheld.",
                trait_query,
                total,
                settings.min_weight_mass_coverage * 100,
            )
    else:
        logger.info("Trait query %r matched %d scores", trait_query, total)

    return _ids(rows, limit)


def score_array(
    array_path: Path,
    pgs_ids: list[str],
    settings: Settings,
    *,
    genome_build: str = "GRCh37",
    array_format: str | None = None,
) -> list[PRSFinding]:
    """Score directly from a raw consumer array file.

    This path exists because it is genuinely useful without imputation: LD-proxy
    substitution and MAF filling recover a large share of missing scoring
    variants, so a usable report is available before committing hours of
    imputation compute. Coverage is lower than the imputed path, and the
    per-finding coverage fields make that visible rather than hiding it.

    Issue #28: this is now the only scoring path `cli.run` uses for a vendor
    export, whether or not imputation ran. The array scorer applies LD-proxy
    recovery and MAF filling that the VCF path does not; routing a vendor
    export to `score_vcf` would lose that recovery and still subtract
    assumed-hom-ref as untyped.

    `array_format` is passed straight through to `compute_array_prs`.
    `detect_array_format` sniffs the first 4,000 characters for vendor
    strings, and a merged export's `snps` header carries
    `# Source(s): AncestryDNA, 23andMe`, so detection is a coin flip
    between a 4-column and a 5-column layout. The merged export is always
    the 4-column `rsid / chromosome / position / genotype` shape, which
    is just-prs's `"23andme"` format, so the caller states it rather than
    letting it be guessed.
    """
    from just_prs import compute_array_prs, ensure_scoring_file

    cache = settings.data_dir / "just-prs"
    findings: list[PRSFinding] = []

    for pgs_id in pgs_ids:
        try:
            scoring_file = ensure_scoring_file(
                pgs_id, cache_dir=cache / "scores", genome_build=genome_build
            )
            result = compute_array_prs(
                array_path=array_path,
                scoring_file=scoring_file,
                genome_build=genome_build,
                cache_dir=cache,
                pgs_id=pgs_id,
                ld_proxy=True,
                maf_fill=True,
                min_proxy_r2=settings.ld_proxy_min_r2,
                panel=settings.reference_panel,
                array_format=array_format,
            )
        except Exception as exc:  # noqa: BLE001 - one bad score must not end the run
            logger.warning("Scoring %s failed: %s: %s", pgs_id, type(exc).__name__, exc)
            continue
        findings.append(to_prs_finding(result, origin=GenotypeOrigin.MEASURED))

    _log_ungradeable(findings)
    return fill_trait_names(findings, settings)


def _weight_mass(finding: PRSFinding | None) -> float:
    """Sort key: None coverage ranks below any reported number."""
    if finding is None or finding.weight_mass_coverage is None:
        return float("-inf")
    return finding.weight_mass_coverage


def score_array_pair(
    merged_path: Path,
    primary_path: Path,
    pgs_ids: list[str],
    settings: Settings,
    *,
    merged_build: str,
    primary_build: str,
    merged_format: str | None = "23andme",
) -> list[PRSFinding]:
    """Score a merged export, falling back to the primary file per score.

    Two merged consumer exports usually land above 800,000 markers, and
    `just_prs.arrays.detect_chip_generation` then reports
    `ld_proxy_available=False`. LD-proxy recovery is gated on that flag
    (not on the `chip=` argument), so the merged file can lose proxies
    the single file had and withhold a score that previously cleared the
    floors. This second pass is only over the withheld subset, and it
    keeps whole findings — never a field copied from one into the other
    (`docs/invariants.md`: do not blend coverage numbers).
    """
    merged_findings = score_array(
        merged_path,
        pgs_ids,
        settings,
        genome_build=merged_build,
        array_format=merged_format,
    )
    by_merged = {f.pgs_id: f for f in merged_findings}
    retry_ids = [
        pgs_id
        for pgs_id in pgs_ids
        if (finding := by_merged.get(pgs_id)) is None
        or not finding.passes_floors(
            settings.min_weight_mass_coverage, settings.min_measured_fraction
        )
    ]

    by_primary: dict[str, PRSFinding] = {}
    if retry_ids:
        for finding in score_array(
            primary_path, retry_ids, settings, genome_build=primary_build
        ):
            by_primary[finding.pgs_id] = finding

    out: list[PRSFinding] = []
    n_merged = 0
    n_primary = 0
    for pgs_id in pgs_ids:
        merged_finding = by_merged.get(pgs_id)
        primary_finding = by_primary.get(pgs_id)
        if merged_finding is None and primary_finding is None:
            continue
        if primary_finding is not None and (
            merged_finding is None
            or _weight_mass(primary_finding) > _weight_mass(merged_finding)
        ):
            chosen = primary_finding
            n_primary += 1
        else:
            assert merged_finding is not None
            chosen = merged_finding
            n_merged += 1
        out.append(chosen)

    logger.info(
        "Merged-array scoring: %d finding(s) from the merged export, "
        "%d from the primary file",
        n_merged,
        n_primary,
    )
    return out


def score_vcf(
    vcf_path: Path,
    pgs_ids: list[str],
    settings: Settings,
    *,
    origin: GenotypeOrigin = GenotypeOrigin.IMPUTED,
    genome_build: str = "GRCh38",
    source_kind: SourceKind = SourceKind.VCF,
) -> list[PRSFinding]:
    """Score from an imputed (or sequenced) VCF via the batch path.

    Batch scoring caches the parsed genotypes once and reuses them across every
    score, which is what makes scoring hundreds of models practical.

    Issue #28: `cli.run` never routes a vendor export here. just-prs 0.7.7's
    `compute_prs_batch` emits `weight_mass_coverage` and the fill / assumption
    counts, so a sequenced genome is graded on both floors rather than
    withheld for want of numbers. What still withholds most non-WGS VCFs is
    `measured_fraction`: absent scoring loci count as assumed-hom-ref, and
    that category is only credited as measured when `source_kind` is `wgs`
    and just-prs resolved `genotype_input_mode=variant_only`. Default
    `source_kind` is `vcf` so a caller that does not say gets the
    conservative reading. This function exists for genuine WGS/VCF input,
    where no raw export exists to hand the array scorer.
    """
    from just_prs import compute_prs_batch

    batch = compute_prs_batch(
        vcf_path=vcf_path,
        pgs_ids=pgs_ids,
        genome_build=genome_build,
        cache_dir=settings.data_dir / "just-prs" / "scores",
    )

    failed = _attr(batch, "failed_ids", default=[]) or []
    if failed:
        logger.warning("%d scores failed: %s", len(failed), ", ".join(failed[:10]))

    findings: list[PRSFinding] = []
    modes: list[str] = []
    credited = False
    for result in _attr(batch, "results", default=[]) or []:
        mode = str(_attr(result, "genotype_input_mode", default="") or "")
        absent_is_homref = source_kind is SourceKind.WGS and mode == "variant_only"
        credited = credited or absent_is_homref
        if mode:
            modes.append(mode)
        findings.append(
            to_prs_finding(result, origin=origin, absent_is_homref=absent_is_homref)
        )
    resolved = ",".join(dict.fromkeys(modes)) or "unset"
    logger.info(
        "Batch-scored %s VCF (genotype_input_mode=%s); absent loci counted as "
        "reference observations: %s",
        source_kind.value,
        resolved,
        credited,
    )
    _log_ungradeable(findings)
    return fill_trait_names(findings, settings)


def label_dev_ancestry(
    findings: list[PRSFinding], superpopulation: str | None, settings: Settings
) -> list[PRSFinding]:
    """Stamp each finding with its training ancestry and how it matches the sample."""
    dev = _dev_ancestry(settings) if superpopulation else {}
    for finding in findings:
        row = dev.get(finding.pgs_id)
        finding.dev_ancestry = (row or {}).get("dev_ancestry_broad")
        finding.ancestry_match = _ancestry_match(row, superpopulation)
    return findings


def keep_disagreeing_pairs(
    findings: list[PRSFinding], settings: Settings
) -> list[PRSFinding]:
    """One model per trait, or two when their matched percentiles disagree.

    The gap is `Settings.prs_disagreement_percentiles`. Only scores that clear
    both coverage floors and carry an ancestry-matched percentile are compared.
    Sub-scores are always kept.
    """
    groups: dict[str, list[PRSFinding]] = {}
    for finding in findings:
        groups.setdefault(parent_trait_key(finding), []).append(finding)
    kept: set[int] = set()
    for parent_key, group in groups.items():
        exact_models = [f for f in group if _trait_key(f) == parent_key]
        subscores = [f for f in group if _trait_key(f) != parent_key]
        kept.update(id(f) for f in subscores)
        if not exact_models:
            continue
        passing = [
            f
            for f in exact_models
            if f.passes_floors(
                settings.min_weight_mass_coverage, settings.min_measured_fraction
            )
        ]
        comparable: list[tuple[PRSFinding, float]] = [
            (f, f.percentile)
            for f in passing
            if f.ancestry_used and f.percentile is not None
        ]
        chosen = [exact_models[0]] if not passing else [passing[0]]
        if len(comparable) >= 2:
            first, first_pct = comparable[0]
            other, other_pct = max(
                comparable[1:], key=lambda pair: abs(pair[1] - first_pct)
            )
            if abs(other_pct - first_pct) >= settings.prs_disagreement_percentiles:
                chosen = [first, other]
        kept.update(id(f) for f in chosen)
    return [f for f in findings if id(f) in kept]


def apply_ancestry_percentiles(
    findings: list[PRSFinding],
    ancestry: AncestryResult | None,
    settings: Settings,
) -> list[PRSFinding]:
    """Recompute percentiles against the sample's own reference population.

    Issue #86. Neither scorer can do this itself: `compute_prs_batch` and
    `compute_array_prs` take no ancestry argument, so both return a percentile
    computed against a theoretical distribution. `score` inferred a good ancestry
    call in the same run, wrote it to `ancestry.json`, and then discarded it —
    so every percentile stayed unmatched however well covered the inference was,
    and `recommend.from_prs` dropped each one to INSUFFICIENT for want of the
    number sitting in the next file along.

    A percentile is rewritten only where the reference distributions actually
    hold that `(pgs_id, superpopulation)` pair. Where they do not,
    `ancestry_percentile` returns None and the finding keeps both its theoretical
    percentile and its empty `ancestry_used` — which is what makes the report
    badge it "unmatched" and the recommendation stay INSUFFICIENT. Claiming a
    match that was never looked up is the failure this is shaped to avoid.

    `ancestry` is None when inference failed or the coverage gate refused it, and
    then nothing is rewritten at all. An unmatched percentile is the honest
    output; quietly grading a sparse sample against a European reference is the
    specific mistake the domain invariants forbid.
    """
    if ancestry is None or not findings:
        return findings

    superpopulation = ancestry.superpopulation
    if not superpopulation or superpopulation == "UNKNOWN":
        return findings

    try:
        from just_prs import ancestry_percentile

        distributions = _catalog(settings).reference_distributions(
            panel=settings.reference_panel
        )
    except Exception as exc:  # noqa: BLE001 - a percentile must never fail scoring
        logger.warning(
            "Could not load the %s reference distributions, so percentiles stay "
            "unmatched: %s: %s",
            settings.reference_panel,
            type(exc).__name__,
            exc,
        )
        return findings

    matched = 0
    for finding in findings:
        try:
            percentile = ancestry_percentile(
                prs_score=finding.score,
                pgs_id=finding.pgs_id,
                superpopulation=superpopulation,
                distributions_lf=distributions,
            )
        except Exception as exc:  # noqa: BLE001 - one missing score is not fatal
            logger.debug(
                "No %s percentile for %s: %s: %s",
                superpopulation,
                finding.pgs_id,
                type(exc).__name__,
                exc,
            )
            continue
        if percentile is None:
            continue

        finding.percentile = float(percentile)
        finding.percentile_method = "ancestry_matched"
        finding.ancestry_used = superpopulation
        # The theoretical z-score described the percentile just replaced, and
        # nothing recomputes it here. Leaving it would pair a matched percentile
        # with an unmatched z. Nothing renders it, so empty beats wrong.
        finding.z_score = None
        # Same reason as the z-score above, and now it is rendered, so the
        # stakes are higher. just-prs derives an absolute risk from the
        # z-score of the percentile this line just replaced, so keeping it
        # would print a risk figure beside a percentile it does not describe.
        # Empty beats wrong.
        finding.absolute_risk_pct = None
        matched += 1

    logger.info(
        "%d of %d percentiles matched against the %s reference population",
        matched,
        len(findings),
        superpopulation,
    )
    return findings


def _ancestry_backend():
    """Late-import seam for just-prs's ancestry entry points.

    Deliberately not `PRSCatalog.infer_sample_ancestry`, which is the obvious
    call and the wrong one here for two reasons. It returns a `SampleAncestry`
    carrying no coverage diagnostics, so its result cannot be graded; and it
    does not expose `assume_homref_absent`, whose default is correct for a
    variant-only WGS VCF and actively harmful for a genotyping array. The
    lower-level entry point is public API and gives both.
    """
    from just_prs.ancestry import infer_ancestry as infer
    from just_prs.ancestry import load_ancestry_model
    from just_prs.vcf import read_genotypes

    return infer, load_ancestry_model, read_genotypes


def _consensus_backend():
    """Late-import seam for just-prs's cross-panel fusion helpers.

    `PRSCatalog.infer_ancestry_consensus` is the obvious call and the wrong one,
    for exactly the reason `_ancestry_backend` avoids `infer_sample_ancestry`:
    it takes no `assume_homref_absent` and applies no hom-ref restoration, so on
    an array it fabricates a hom-ref observation at every model site the file
    does not contain and reports coverage it does not have — the #6 bug, once
    per panel. Only the fusion maths is reused; the per-panel inferences are
    made here, through the low-level entry point.
    """
    from just_prs.ancestry import bayesian_consensus, to_canonical_superpops

    return bayesian_consensus, to_canonical_superpops


# Only unambiguous diploid homozygous-reference calls. `compute_dosage_expr`
# maps a no-call to dosage 0 rather than to missing, so treating "./." here
# would assert homozygous-reference at a position the array failed to read.
_HOMREF_GT: tuple[str, ...] = ("0/0", "0|0")


def _restore_homref_sites(genotypes_lf: Any, sites: Any) -> Any:
    """Count assayed homozygous-reference calls as observed rather than missing.

    A row with `ALT='.'` means the array assayed the position and read both
    alleles as reference: dosage 0, and real evidence about this person.
    just-prs identifies a model site by its ALT allele, so `.` fails the
    allele match and the site is scored missing. On the 677K AncestryDNA export
    that discarded 5,365 of the 14,027 model sites the chip covers, taking
    coverage from 26% to 16% — under just-prs's own floor, so the call came back
    UNKNOWN from data that was present all along.

    Naming the model's ALT, which such a sample carries zero copies of, restores
    them. This assumes the site is biallelic in practice; at a genuinely
    multi-allelic position the array's probe may target a different alternate
    than the model's, and the restored dosage would be 0 for the wrong allele.
    Consumer arrays type few such positions, and the alternative is discarding
    a third of the usable model sites.
    """
    import polars as pl

    alt = pl.col("alt").cast(pl.Utf8)
    is_assayed_homref = (alt.is_null() | alt.is_in([".", ""])) & pl.col("GT").cast(
        pl.Utf8
    ).is_in(_HOMREF_GT)

    model_alt = sites.lazy().select(
        pl.col("chrom").cast(pl.Utf8).alias("_m_chrom"),
        pl.col("pos").cast(pl.Int64).alias("_m_pos"),
        pl.col("alt").cast(pl.Utf8).alias("_m_alt"),
    )
    return (
        genotypes_lf.with_columns(
            pl.col("chrom").cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chrom"),
            pl.col("pos").cast(pl.Int64),
        )
        .join(
            model_alt,
            left_on=["chrom", "pos"],
            right_on=["_m_chrom", "_m_pos"],
            how="left",
        )
        .with_columns(
            pl.when(is_assayed_homref & pl.col("_m_alt").is_not_null())
            .then(pl.col("_m_alt"))
            .otherwise(pl.col("alt"))
            .alias("alt")
        )
        .drop("_m_alt")
    )


def ancestry_model_positions(
    settings: Settings, *, genome_build: str = "GRCh38"
) -> dict[str, frozenset[int]] | None:
    """Positions the ancestry model reads, keyed by chromosome without any 'chr'.

    Issue #60. Beagle's DR2 floor is right for scoring and wrong for ancestry:
    it drops most of these positions, so `min_ancestry_coverage` became
    unreachable no matter how much was imputed. `impute` exempts them, and this
    is where it learns which they are.

    Returns None when the model cannot be loaded -- the model is a downloaded
    artifact and may be absent. That must mean "no exemptions", never "exempt
    everything", and it must never stop imputation.

    The build is GRCh38 because that is what `impute` produces by construction;
    a site list on any other build would silently exempt the wrong positions.
    """
    import polars as pl

    model_dir = settings.data_dir / "just-prs" / "ancestry"
    try:
        _infer, load_ancestry_model, _read_genotypes = _ancestry_backend()
        model = load_ancestry_model(model_dir, settings.reference_panel, genome_build)
        sites = (
            _require(model, "sites")
            .lazy()
            .select(
                pl.col("chrom")
                .cast(pl.Utf8)
                .str.replace("(?i)^chr", "")
                .alias("chrom"),
                pl.col("pos").cast(pl.Int64).alias("pos"),
            )
            .collect()
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Ancestry model sites unavailable (%s: %s); imputed sites will be "
            "filtered on DR2 alone and ancestry coverage will stay low.",
            type(exc).__name__,
            exc,
        )
        return None

    by_chrom: dict[str, set[int]] = {}
    for chrom, pos in zip(
        sites["chrom"].to_list(), sites["pos"].to_list(), strict=True
    ):
        by_chrom.setdefault(chrom, set()).add(int(pos))
    return {chrom: frozenset(positions) for chrom, positions in by_chrom.items()}


def _panel_inference(
    infer,
    load_ancestry_model,
    model_dir: Path,
    genotypes: Any,
    *,
    panel: str,
    genome_build: str,
) -> tuple[AncestryResult, Any] | None:
    """One panel's super-population call, plus the frame it was made from.

    Every panel carries its own site list, so the hom-ref restoration is redone
    per panel **from the original genotypes**. `_restore_homref_sites` rewrites
    an assayed hom-ref row's `ALT='.'` to the ALT the model names; feeding one
    panel's restored frame to another panel would hand it the first panel's
    allele at every shared site, and the second panel would score those sites
    missing on an allele mismatch — silently, as a coverage drop.

    Raises rather than logging: the caller decides whether an unavailable panel
    is fatal (the primary one) or skippable (a consensus one).
    """
    model = load_ancestry_model(model_dir, panel, genome_build)
    prepared = _restore_homref_sites(genotypes, model.sites)
    inference = infer(
        model_dir,
        prepared,
        panel=panel,
        build=genome_build,
        # Never assume homozygous-reference for a site the file does not
        # contain. That default suits a variant-only WGS VCF, where an absent
        # common site really is hom-ref. On an array absent means untyped, and
        # asserting hom-ref fabricated ~39,500 observations out of 53,526 —
        # reporting 90% coverage from a 26% chip.
        assume_homref_absent=False,
        resolution="superpop",
    )
    if inference is None:
        return None
    return to_ancestry_result(inference, panel), prepared


# The five 1000 Genomes super-populations. A "fine" call that returns one of
# these has refined nothing, so it is not a fine label.
_SUPERPOPULATIONS: frozenset[str] = frozenset({"AFR", "AMR", "EAS", "EUR", "SAS"})

# 1000 Genomes population -> super-population. Used only to check that a fine
# label sits inside the super-population the broad call already produced, when
# the fine inference does not report its own super-population.
_POPULATION_SUPERPOPULATION: dict[str, str] = {
    "CHB": "EAS",
    "JPT": "EAS",
    "CHS": "EAS",
    "CDX": "EAS",
    "KHV": "EAS",
    "CEU": "EUR",
    "TSI": "EUR",
    "FIN": "EUR",
    "GBR": "EUR",
    "IBS": "EUR",
    "YRI": "AFR",
    "LWK": "AFR",
    "GWD": "AFR",
    "MSL": "AFR",
    "ESN": "AFR",
    "ASW": "AFR",
    "ACB": "AFR",
    "MXL": "AMR",
    "PUR": "AMR",
    "CLM": "AMR",
    "PEL": "AMR",
    "GIH": "SAS",
    "PJL": "SAS",
    "BEB": "SAS",
    "STU": "SAS",
    "ITU": "SAS",
}


def _fine_population(
    infer,
    model_dir: Path,
    genotypes_lf: Any,
    settings: Settings,
    *,
    genome_build: str,
    broad: AncestryResult,
) -> str | None:
    """Refine an already-gated super-population call with a finer label.

    This is a refinement of a call that has already cleared
    `settings.min_ancestry_coverage`, never attempted before that: a fine label
    splits the same evidence across 26 clusters instead of 5, so it is
    strictly less robust than the broad one, and data too thin to support the
    broad call cannot support a narrower one. It is informational only — it
    reaches `ancestry.json` and the report's ancestry section — and is never
    used as a reference population for percentiles. Anything that goes wrong
    here returns None; the broad result is the product and must survive
    untouched.
    """
    try:
        fine = infer(
            model_dir,
            genotypes_lf,
            panel=settings.reference_panel,
            build=genome_build,
            # Same reasoning as the broad call: on an array, absent means
            # untyped, not homozygous reference.
            assume_homref_absent=False,
            resolution="population",
        )
    except TypeError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Fine-population inference failed (%s: %s); fine population left "
            "unset, the super-population call is unaffected.",
            type(exc).__name__,
            exc,
        )
        return None

    if fine is None:
        logger.warning(
            "Fine-population inference returned no result; fine population "
            "left unset, the super-population call is unaffected."
        )
        return None

    # Read the coverage diagnostics through `_require`, never `_attr`: a
    # missing field is a wiring error, not a soft failure (see the #6/#7
    # history in CLAUDE.md's "Ancestry is gated on coverage" section), and
    # must not be mistaken for a fine call that merely did not work.
    fine_result = to_ancestry_result(fine, settings.reference_panel)

    if fine_result.coverage < settings.min_ancestry_coverage:
        logger.warning(
            "Fine-population call covered only %.1f%% of model sites (need "
            "%.0f%%); fine population left unset, the super-population call "
            "is unaffected.",
            fine_result.coverage * 100,
            settings.min_ancestry_coverage * 100,
        )
        return None

    label = _attr(fine, "population", "fine_population")
    if not label:
        label = _attr(fine, "superpopulation")
    if not label or label in _SUPERPOPULATIONS:
        logger.warning(
            "Fine-population call returned no narrower label than the "
            "super-population; fine population left unset."
        )
        return None

    fine_superpopulation = _attr(fine, "superpopulation")
    if fine_superpopulation not in _SUPERPOPULATIONS:
        fine_superpopulation = _POPULATION_SUPERPOPULATION.get(label)

    if fine_superpopulation is None:
        logger.warning(
            "Cannot confirm fine population %s sits inside %s; fine "
            "population left unset.",
            label,
            broad.superpopulation,
        )
        return None

    if fine_superpopulation != broad.superpopulation:
        logger.warning(
            "Fine population %s (%s) disagrees with the super-population call "
            "%s; fine population left unset.",
            label,
            fine_superpopulation,
            broad.superpopulation,
        )
        return None

    logger.info(
        "Fine population: %s (within %s, %.1f%% coverage)",
        label,
        broad.superpopulation,
        fine_result.coverage * 100,
    )
    return label


def _canonical_vote(
    to_canonical_superpops, probabilities: dict[str, float]
) -> str | None:
    """One panel's call, read in the 1000 Genomes vocabulary, or None if it has none.

    Panels disagree about names before they disagree about answers: the
    installed hgdp_1kg model labels its 3,330 references
    AFR/AMR/CSA/EAS/EUR/MID, so its Central/South Asian call is CSA where 1000
    Genomes says SAS. Read raw, that is a disagreement between synonyms.
    just-prs's own folding is reused rather than a second mapping table being
    written here; it maps CSA to SAS and drops MID, which has no equivalent at
    all.

    None means the whole posterior fell outside the canonical five. That panel
    cannot vote: `bayesian_consensus` would smooth it into a flat contribution,
    which is arithmetically the same as abstaining but reads in the log as a
    panel that agreed.
    """
    canonical = to_canonical_superpops(probabilities)
    if not canonical or sum(canonical.values()) <= 0:
        return None
    return max(canonical, key=canonical.get)


PANEL_DROPPED = "dropped (coverage < floor)"


def _fuse_extra_panels(
    infer,
    load_ancestry_model,
    model_dir: Path,
    genotypes: Any,
    settings: Settings,
    *,
    genome_build: str,
    broad: AncestryResult,
) -> AncestryResult:
    """Fuse the gated broad call with every extra panel that also clears the gate.

    A second reference panel is a second, differently-built view of the same
    genotypes, so agreement between them is worth more than either alone. The
    fusion is just-prs's `bayesian_consensus`: a Laplace-smoothed
    product-of-experts over the canonical five super-populations.

    Three rules make this safe to report:

    - **Per-panel gating, same floor.** Each panel is judged on its own
      coverage against `min_ancestry_coverage` before it may vote. A panel too
      thinly observed to be trusted alone is not evidence when outvoting
      another, and an ungated vote would re-introduce the centroid collapse the
      gate exists to catch — once per panel.
    - **Never before the broad gate.** Called only after the primary panel's
      call has cleared, for the same ordering reason as `_fine_population`.
    - **The fused posterior is not a coverage claim.** Product-of-experts
      sharpens on agreement, so `confidence` rises simply for having asked
      twice. Nothing gates on it; `coverage` and `n_variants_used` stay the
      primary panel's, and `panel_superpopulations` records what each panel
      actually said so agreement is legible rather than implied.

    Returns `broad` unchanged whenever nothing could be fused — no extra panels
    configured, models not downloaded, a panel below the gate, or a label with
    no canonical super-population equivalent. A consensus is an improvement on
    the single-panel call, never a precondition for it.
    """
    extra = tuple(
        panel
        for panel in settings.ancestry_consensus_panels
        if panel != settings.reference_panel
    )
    if not extra:
        return broad

    try:
        bayesian_consensus, to_canonical_superpops = _consensus_backend()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Cross-panel ancestry consensus unavailable (%s: %s); keeping the "
            "single-panel call.",
            type(exc).__name__,
            exc,
        )
        return broad

    broad_vote = _canonical_vote(to_canonical_superpops, broad.probabilities)
    if broad_vote is None:
        logger.info(
            "The %s call carries no posterior over the canonical "
            "super-populations, so there is nothing to fuse against; keeping "
            "the single-panel call.",
            broad.panel,
        )
        return broad

    # Keyed by the configured panel id, the same identity the extra panels are
    # keyed by, rather than by whatever `panel` string the library echoed back.
    labels: dict[str, str] = {settings.reference_panel: broad_vote}
    distributions: list[dict[str, float]] = [broad.probabilities]

    for panel in extra:
        try:
            outcome = _panel_inference(
                infer,
                load_ancestry_model,
                model_dir,
                genotypes,
                panel=panel,
                genome_build=genome_build,
            )
        except TypeError:
            # A signature mismatch is a programming error, not a missing panel.
            raise
        except Exception as exc:  # noqa: BLE001
            logger.info(
                "Ancestry panel %s unavailable (%s: %s); it is not fused and the "
                "%s call stands. Install it with `scripts/fetch_reference_data.py "
                "--what ancestry`.",
                panel,
                type(exc).__name__,
                exc,
                broad.panel,
            )
            continue

        if outcome is None:
            logger.warning(
                "Ancestry panel %s returned no result; it is not fused.", panel
            )
            continue

        panel_result, _prepared = outcome
        if panel_result.coverage < settings.min_ancestry_coverage:
            logger.warning(
                "Ancestry panel %s observed %.1f%% of its model's sites (need "
                "%.0f%%); it is not fused. Each panel is gated on its own "
                "coverage: below the floor the projection collapses toward that "
                "model's centroid, so the vote would be confident and empty.",
                panel,
                panel_result.coverage * 100,
                settings.min_ancestry_coverage * 100,
            )
            labels[panel] = PANEL_DROPPED
            continue

        vote = _canonical_vote(to_canonical_superpops, panel_result.probabilities)
        if vote is None:
            logger.warning(
                "Ancestry panel %s called %s, which has no canonical "
                "super-population equivalent; it is not fused.",
                panel,
                panel_result.superpopulation,
            )
            continue

        labels[panel] = vote
        distributions.append(panel_result.probabilities)

    if len(distributions) == 1:
        if any(v == PANEL_DROPPED for v in labels.values()):
            return broad.model_copy(update={"panel_superpopulations": labels})
        return broad

    label, posterior = bayesian_consensus(distributions)
    voting_labels = {k: v for k, v in labels.items() if v != PANEL_DROPPED}
    fused = broad.model_copy(
        update={
            "panel": "+".join(voting_labels),
            "superpopulation": label,
            "confidence": float(posterior.get(label, 0.0)),
            "probabilities": posterior,
            "panel_superpopulations": labels,
        }
    )

    per_panel = ", ".join(f"{name}={voting_labels[name]}" for name in voting_labels)
    if set(voting_labels.values()) == {label}:
        logger.info(
            "Ancestry consensus across %d panels (%s): %s (fused posterior %.2f)",
            len(voting_labels),
            per_panel,
            label,
            fused.confidence,
        )
    else:
        logger.warning(
            "Ancestry panels disagree (%s). The fused posterior calls %s, and "
            "that is what percentiles are matched against; every panel's own "
            "label is kept in ancestry.json. Disagreement flattens the fused "
            "posterior, so read the confidence rather than the label alone.",
            per_panel,
            label,
        )
    return fused


def infer_ancestry(
    genotype_path: Path, settings: Settings, *, genome_build: str = "GRCh38"
) -> AncestryResult | None:
    """Infer genetic ancestry, which every percentile is then computed against.

    Returns None when inference is unavailable or too poorly covered to trust;
    callers must then fall back to a clearly-labelled unmatched percentile rather
    than silently assuming a European reference, which is the standard way these
    tools mislead non-European users.

    Requires a VCF. just-prs reads genotypes through `scan_vcf`, whose Rust
    backend aborts with a `pyo3_runtime.PanicException` on a raw vendor export —
    and that inherits from BaseException, so the handler below cannot catch it
    and the whole command dies. The extension is therefore checked up front.

    **A confident posterior is not evidence of coverage.** Sites the sample does
    not observe are mean-imputed before projection, which pulls the point toward
    the reference centroid; the centroid lies inside the most diffuse cluster
    (AMR), so a sparse sample collapses onto it and KNN reports near-certainty.
    On the real 677K export the projection landed 14.9 from the global centroid
    where the average reference sample sits at 62.4, outside *every*
    superpopulation cluster, and still returned AMR at posterior 1.00. Coverage
    is therefore the gate and the posterior is not.

    The call reported is a consensus across panels when more than one is
    available (`settings.ancestry_consensus_panels`, issue #98): each panel is
    inferred and gated separately, and those that clear are fused. With one
    panel installed — the common case until the extra models are downloaded —
    this is exactly the single-panel call it has always been.

    The caller feeds this the densest *current* VCF (`cli._ancestry_source`),
    which is the imputed one when one exists and is not stale. On a consumer
    array that is the only way the coverage gate opens at all (#60, #83): the
    measured VCF covers too few of the model's sites, whatever the posterior
    says.
    """
    if not VCF_SUFFIXES.search(genotype_path.name):
        logger.warning(
            "Ancestry inference needs a VCF; %s is a raw export. Percentiles will "
            "be labelled unmatched. Run `ingest` first to enable ancestry matching.",
            genotype_path.name,
        )
        return None

    model_dir = settings.data_dir / "just-prs" / "ancestry"
    try:
        infer, load_ancestry_model, read_genotypes = _ancestry_backend()
        # Collected once and re-planned per panel: each panel restores hom-ref
        # sites from these raw genotypes against its own site list. A LazyFrame
        # is a query plan, so building several from one collected frame is fine.
        genotypes = read_genotypes(genotype_path).collect().lazy()
        outcome = _panel_inference(
            infer,
            load_ancestry_model,
            model_dir,
            genotypes,
            panel=settings.reference_panel,
            genome_build=genome_build,
        )
    except TypeError:
        # A signature mismatch is a programming error, not an environment one.
        # Degrading it to a warning is what hid it the first time; the same
        # reasoning keeps `cli._try` from catching bare Exception.
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Ancestry inference unavailable (%s: %s). Percentiles will fall back to "
            "the score's own reference distribution and be labelled as unmatched.",
            type(exc).__name__,
            exc,
        )
        return None

    if outcome is None:
        logger.warning(
            "Ancestry inference returned no result. Percentiles will be labelled "
            "unmatched."
        )
        return None

    # `prepared` is kept so the gated fine call below reuses the same restored
    # frame rather than skipping the hom-ref restoration.
    result, prepared = outcome

    if result.coverage < settings.min_ancestry_coverage:
        logger.warning(
            "Ancestry call %s discarded: %d of the model's sites observed "
            "(%.1f%%, need %.0f%%). Below this the projection collapses toward "
            "the reference centroid and the posterior stops meaning anything, so "
            "percentiles will be labelled unmatched. `impute` keeps ancestry-model "
            "sites regardless of DR2 (issue #60), so re-running it raises this "
            "number; whether it clears the gate depends on the array.",
            result.superpopulation,
            result.n_variants_used,
            result.coverage * 100,
            settings.min_ancestry_coverage * 100,
        )
        return None

    if not result.is_reliable:
        logger.warning(
            "Ancestry call %s has low coverage (observed %.1f%%, %d model variants). "
            "Percentiles derived from it should be treated as approximate.",
            result.superpopulation,
            result.coverage * 100,
            result.n_variants_used,
        )
    else:
        logger.info(
            "Ancestry: %s (posterior %.2f, %d model variants, %.1f%% coverage)",
            result.superpopulation,
            result.confidence,
            result.n_variants_used,
            result.coverage * 100,
        )

    # Both of the calls below must stay after the gate check above, for the same
    # reason: they refine a call the gate has already accepted, and data too
    # thin to support the broad call cannot support either. Do not move them
    # above the `coverage` check.
    result = _fuse_extra_panels(
        infer,
        load_ancestry_model,
        model_dir,
        genotypes,
        settings,
        genome_build=genome_build,
        broad=result,
    )
    # After the fusion, so the fine label is checked against the super-population
    # that is actually reported rather than against a panel that was outvoted.
    result.fine_population = _fine_population(
        infer,
        model_dir,
        prepared,
        settings,
        genome_build=genome_build,
        broad=result,
    )
    return result

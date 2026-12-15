#!/usr/bin/env python3
"""Measure ancestry label recovery against observed coverage (issue #8).

`settings.min_ancestry_coverage` (0.8) gates every polygenic percentile in the
report: a percentile is only meaningful against a matched reference
population, so a low-coverage ancestry call is discarded rather than shown.
That number was picked to sit comfortably above the 26% a real 677K consumer
array achieves, then measured by this script (issue #8) and confirmed
leave-one-out (issue #84). Re-run it if the model or the gate changes.

Method, mirroring `benchmark_imputation.py`'s approach to the same class of
question:

  1. Take 1000 Genomes reference samples whose true superpopulation label is
     known (`ancestry_refpcs_1000g_GRCh38.parquet`).
  2. Mask each one down to progressively sparser subsets of the ancestry
     model's 53,526 sites, writing the result as an array would report it:
     an assayed homozygous-reference call as `ALT='.'`, an unassayed site as
     an absent row.
  3. Run the project's own `prs.infer_ancestry` on the masked file, with the
     coverage gate opened (`min_ancestry_coverage=0.0`) so the harness can see
     what the gate would discard.
  4. Compare the predicted superpopulation against the known truth, per
     coverage level and per superpopulation.

This produces evidence, not a decision. It never changes
`settings.min_ancestry_coverage`'s default — that is a separate commit made
after reading this script's output.

Self-match bias (issue #61): the 2,575 reference samples are the ancestry
model's own training set, so its KNN classifier can see a sample's own
reference point among its neighbours and vote for itself, which inflates
every raw recovery number in the main table. The harness now computes a
per-level leave-one-out recovery too: it reproduces just-prs's classifier
(`knn_predict`) over the same captured PC coordinates, once with the sample's
own reference row included and once with it excluded, and prints both side
by side in a second table beneath the main one, along with how often the
raw reproduction agrees with just-prs's own answer (a sanity check on the
reproduction itself). The raw figures in the main table -- and in
`config.py`'s recorded numbers -- are the inflated ones; read the
leave-one-out table for the honest coverage floor.

Nothing this script produces may be committed: outputs go under
`results/ancestry_calibration/`, which is gitignored. No network is used —
every asset it reads is already on disk.

Usage (see also the module-level docstring section "How to run it" in the
project spec; the venv cannot build on Windows because pysam has no Windows
wheel, so run this via the container):

    docker run --rm --memory 10g \\
        -v ${PWD}/data:/app/data -v ${PWD}/results:/app/results \\
        --entrypoint python gene-analyser:local \\
        scripts/calibrate_ancestry_coverage.py --samples-per-superpop 2 --levels 0.2,1.0

On Linux/macOS with the project venv installed, plain
`uv run scripts/calibrate_ancestry_coverage.py ...` works directly.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("calibrate_ancestry")

DEFAULT_LEVELS: tuple[float, ...] = tuple(round(x * 0.1, 1) for x in range(1, 11))
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.90, 0.95, 0.99)


# --------------------------------------------------------------------------
# Pure metric logic. No filesystem, no pysam, no polars, no just-prs. This is
# the part the tests exercise directly and offline.
# --------------------------------------------------------------------------


def level_rng(seed: int, level: float) -> random.Random:
    """An independent, deterministic RNG per masking level.

    Seeded with a string because `random.Random` accepts no tuple: passing
    (seed, level) directly raised TypeError on the script's first real run,
    after the eight-minute genotype extraction had already finished.
    """
    return random.Random(f"{seed}:{level:.6f}")


def mask_indices(n_sites: int, fraction: float, rng: random.Random) -> list[int]:
    """Pick a deterministic, seeded subset of site indices to keep.

    Returns exactly `round(fraction * n_sites)` distinct indices, sorted. The
    same (n_sites, fraction, rng-state) always gives the same indices, so one
    mask can be shared across every sample at a given level — samples at the
    same nominal level are then being compared like-for-like.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    k = round(fraction * n_sites)
    if k <= 0:
        return []
    if k >= n_sites:
        return list(range(n_sites))
    return sorted(rng.sample(range(n_sites), k))


def balanced_sample(
    labels: dict[str, str], per_group: int, rng: random.Random
) -> list[str]:
    """Choose up to `per_group` ids from each label group, deterministically.

    A group smaller than `per_group` (AMR, with 351 reference samples, is the
    one that hits this in practice) contributes all of its members rather than
    raising.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for iid, label in labels.items():
        groups[label].append(iid)

    chosen: list[str] = []
    for label in sorted(groups):
        members = sorted(groups[label])
        rng.shuffle(members)
        chosen.extend(members[:per_group])
    return chosen


@dataclass
class LevelStats:
    """Accumulated label-recovery counts for one coverage level.

    `n` counts inferences that returned a result; `refused` counts inferences
    the coverage gate would have discarded (`infer_ancestry` returning
    `None`). They are tracked separately because a refusal is a real, honest
    outcome at low coverage, not a dropped sample.
    """

    n: int = 0
    refused: int = 0
    correct: int = 0
    posteriors: list[float] = field(default_factory=list)
    posteriors_wrong: list[float] = field(default_factory=list)
    coverages: list[float] = field(default_factory=list)
    centroid_ratios: list[float] = field(default_factory=list)
    # per true label: [n, correct]
    by_label: dict[str, list[int]] = field(
        default_factory=lambda: defaultdict(lambda: [0, 0])
    )
    # per true label: count predicted as the collapse target
    by_label_predicted: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    # Issue #61: leave-one-out accounting, paired with a shared denominator
    # (`loo_n`) so raw and LOO are never computed over different subsets --
    # some low-coverage samples get no LOO comparison at all (empty
    # pc_coords), and mixing denominators would blend that dropout into the
    # self-match-bias signal this exists to isolate.
    loo_n: int = 0
    repro_correct: int = 0
    loo_correct: int = 0
    repro_agreements: int = 0

    def add(
        self,
        true_label: str,
        predicted_label: str,
        posterior: float,
        coverage: float,
        centroid_ratio: float | None = None,
        *,
        repro_label: str | None = None,
        loo_label: str | None = None,
    ) -> None:
        self.n += 1
        is_correct = true_label == predicted_label
        self.correct += int(is_correct)
        self.posteriors.append(posterior)
        if not is_correct:
            self.posteriors_wrong.append(posterior)
        self.coverages.append(coverage)
        if centroid_ratio is not None:
            self.centroid_ratios.append(centroid_ratio)

        counts = self.by_label[true_label]
        counts[0] += 1
        counts[1] += int(is_correct)
        self.by_label_predicted[true_label][predicted_label] += 1

        if repro_label is not None and loo_label is not None:
            self.loo_n += 1
            self.repro_correct += int(repro_label == true_label)
            self.loo_correct += int(loo_label == true_label)
            self.repro_agreements += int(repro_label == predicted_label)

    def add_refusal(self) -> None:
        self.refused += 1

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def repro_accuracy(self) -> float:
        return self.repro_correct / self.loo_n if self.loo_n else 0.0

    @property
    def loo_accuracy(self) -> float:
        return self.loo_correct / self.loo_n if self.loo_n else 0.0

    @property
    def repro_agreement(self) -> float:
        return self.repro_agreements / self.loo_n if self.loo_n else 0.0

    @property
    def self_match_inflation(self) -> float:
        return self.repro_accuracy - self.loo_accuracy

    @property
    def accuracy_by_label(self) -> dict[str, float]:
        return {
            label: (correct / total if total else 0.0)
            for label, (total, correct) in self.by_label.items()
        }

    def collapse_rate(self, target: str = "AMR") -> float:
        """Fraction of non-`target` truths predicted `target`.

        Named for the documented failure mode: the reference centroid lies
        inside AMR, the most diffuse superpopulation cluster, so a sparse
        sample's mean-imputed sites pull its projection toward AMR regardless
        of its true label.
        """
        eligible = 0
        collapsed = 0
        for true_label, predictions in self.by_label_predicted.items():
            if true_label == target:
                continue
            for predicted_label, count in predictions.items():
                eligible += count
                if predicted_label == target:
                    collapsed += count
        return collapsed / eligible if eligible else 0.0

    @property
    def mean_coverage(self) -> float:
        return sum(self.coverages) / len(self.coverages) if self.coverages else 0.0

    @property
    def mean_posterior(self) -> float:
        return sum(self.posteriors) / len(self.posteriors) if self.posteriors else 0.0

    @property
    def mean_posterior_when_wrong(self) -> float:
        return (
            sum(self.posteriors_wrong) / len(self.posteriors_wrong)
            if self.posteriors_wrong
            else 0.0
        )

    @property
    def mean_centroid_ratio(self) -> float | None:
        if not self.centroid_ratios:
            return None
        return sum(self.centroid_ratios) / len(self.centroid_ratios)


def breakdown_level(
    rows: list[tuple[float, float]], min_accuracy: float
) -> float | None:
    """The smallest coverage above which every level meets `min_accuracy`.

    Accuracy is not guaranteed to be monotone in coverage (a bumpy sweep can
    have a dip and recover), so "the first level scanning down that still
    passes" would overstate the safe floor. This is the conservative reading:
    a coverage value only qualifies if it and every higher level in `rows`
    also meet the bar. Returns `None` if no level qualifies.
    """
    ordered = sorted(rows, key=lambda r: r[0])
    best: float | None = None
    # Walk from the highest coverage down; a level qualifies only while every
    # level seen so far (i.e. itself and everything above it) has passed.
    for coverage, accuracy in reversed(ordered):
        if accuracy < min_accuracy:
            break
        best = coverage
    return best


def centroid_ratio(
    point: list[float] | None,
    centroid: list[float],
    mean_radius: float,
) -> float | None:
    """Distance from `point` to `centroid`, normalised by `mean_radius`.

    ~0 means the projection sits at the reference centroid (the collapse
    failure mode); ~1 means it sits about as far out as the average reference
    sample. `None` in, `None` out — the coordinate seam is best-effort and a
    missing point must not be silently scored as 0.
    """
    if point is None:
        return None
    if mean_radius <= 0:
        return None
    if len(point) != len(centroid):
        return None
    dist = sum((p - c) ** 2 for p, c in zip(point, centroid, strict=True)) ** 0.5
    return dist / mean_radius


def knn_predict(
    ref_pcs: list[list[float]],
    ref_labels: list[str],
    query: list[float],
    k: int,
    *,
    exclude_index: int | None = None,
) -> tuple[str, float] | None:
    """Reproduce `just_prs.ancestry._knn_predict` in pure Python.

    Plain Euclidean-distance majority vote over the `k` nearest reference
    rows, ties broken by the alphabetically-first label (matching
    `np.unique` + `argmax`, which returns labels sorted and picks the first
    maximum). The winning label's confidence is `count / k` -- note the
    denominator is `k`, not the number of neighbours actually used, matching
    the original.

    `exclude_index` drops one reference row (and its label) from the pool
    before ranking -- the leave-one-out case, so the sample under test
    cannot vote for itself. Distances are compared squared (ranking is
    identical, and it avoids a needless sqrt per row).

    Returns `None` rather than a fabricated answer when the comparison is
    impossible: empty `ref_pcs`, empty `query`, `k <= 0`, no rows left after
    exclusion, or a query whose dimension does not match the reference rows.
    If `k` exceeds the number of available rows, all of them are used and the
    confidence divides by that smaller count instead.
    """
    if not ref_pcs or not query or k <= 0:
        return None
    dim = len(query)

    pairs: list[tuple[float, str]] = []
    for i, (row, label) in enumerate(zip(ref_pcs, ref_labels, strict=True)):
        if exclude_index is not None and i == exclude_index:
            continue
        if len(row) != dim:
            return None
        sq_dist = sum((r - q) ** 2 for r, q in zip(row, query, strict=True))
        pairs.append((sq_dist, label))

    if not pairs:
        return None

    pairs.sort(key=lambda p: p[0])
    neighbours = pairs[:k]
    n_used = len(neighbours)

    counts: dict[str, int] = defaultdict(int)
    for _, label in neighbours:
        counts[label] += 1

    # sorted(counts) gives alphabetical order; max() returns the first
    # element it sees among ties, so this reproduces np.unique + argmax's
    # alphabetically-first tie break.
    best_label = max(sorted(counts), key=lambda lab: counts[lab])
    return best_label, counts[best_label] / n_used


def reference_row_index(iids: list[str], iid: str) -> int | None:
    """Row number of `iid` in the reference frame, or `None` if absent.

    The reference frame is not expected to contain duplicate ids; if it did,
    this returns the first match.
    """
    try:
        return iids.index(iid)
    except ValueError:
        return None


def reference_centroid_and_radius(
    points: list[list[float]],
) -> tuple[list[float], float]:
    """Compute the centroid and mean distance-to-centroid of a set of points."""
    if not points:
        return [], 0.0
    dim = len(points[0])
    centroid = [sum(p[i] for p in points) / len(points) for i in range(dim)]
    radius = sum(
        sum((p[i] - centroid[i]) ** 2 for i in range(dim)) ** 0.5 for p in points
    ) / len(points)
    return centroid, radius


# --------------------------------------------------------------------------
# Filesystem / pysam / polars / just-prs. Not imported or exercised by tests.
# --------------------------------------------------------------------------


def _load_assets(settings, build: str):
    """Load the model sites, reference labels and metadata from disk."""
    import polars as pl

    ancestry_dir = settings.data_dir / "just-prs" / "ancestry"
    model_parquet = (
        ancestry_dir / f"ancestry_model_{settings.reference_panel}_{build}.parquet"
    )
    refpcs_parquet = (
        ancestry_dir / f"ancestry_refpcs_{settings.reference_panel}_{build}.parquet"
    )
    meta_json = (
        ancestry_dir / f"ancestry_model_{settings.reference_panel}_{build}_meta.json"
    )

    for path, what in (
        (model_parquet, "Ancestry model"),
        (refpcs_parquet, "Reference PCs"),
        (meta_json, "Ancestry model metadata"),
    ):
        if not path.exists():
            raise SystemExit(
                f"{what} not found at {path}. This script needs the just-prs "
                "ancestry assets already present under data/just-prs/ancestry "
                "-- it does not download anything."
            )

    sites = (
        pl.read_parquet(model_parquet, columns=["chrom", "pos", "ref", "alt"])
        .unique(subset=["chrom", "pos", "alt"])
        .with_columns(pl.col("chrom").cast(pl.Utf8).str.replace("(?i)^chr", ""))
        .sort(["chrom", "pos"])
    )
    refpcs = pl.read_parquet(refpcs_parquet, columns=["iid", "superpop", "population"])
    meta = json.loads(meta_json.read_text())
    return sites, refpcs, meta


def extract_reference_genotypes(
    settings,
    sites,
    sample_ids: list[str],
    *,
    cache_path: Path,
    refresh: bool = False,
):
    """Pull dosages for `sites` x `sample_ids` out of the panel VCFs, once.

    Returns a polars DataFrame: chrom, pos, ref, alt, then one Int8 column per
    sample id (-1 for a no-call). Cached to `cache_path` because pulling
    53,526 sites out of 22 tabix-indexed 28 GB VCFs is the slow part of a
    sweep and should not repeat on every re-run.
    """
    import polars as pl
    import pysam

    if cache_path.exists() and not refresh:
        cached = pl.read_parquet(cache_path)
        have = set(cached.columns) - {"chrom", "pos", "ref", "alt"}
        if set(sample_ids) <= have:
            logger.info("Reusing cached genotypes at %s", cache_path)
            return cached
        logger.info("Cache at %s missing requested samples; rebuilding", cache_path)

    start = time.monotonic()
    kept = no_record = alt_not_present = 0
    columns: dict[str, list[int]] = {sid: [] for sid in sample_ids}
    out_chrom: list[str] = []
    out_pos: list[int] = []
    out_ref: list[str] = []
    out_alt: list[str] = []

    for chrom, group in sites.group_by("chrom", maintain_order=True):
        chrom = chrom[0] if isinstance(chrom, tuple) else chrom
        vcf_path = settings.panel_vcf(chrom)
        if not vcf_path.exists():
            logger.warning(
                "Panel VCF missing for chrom %s at %s; skipping %d sites",
                chrom,
                vcf_path,
                group.height,
            )
            no_record += group.height
            continue
        with pysam.VariantFile(str(vcf_path)) as vf:
            header_samples = set(vf.header.samples)
            missing_samples = [s for s in sample_ids if s not in header_samples]
            if missing_samples:
                raise SystemExit(
                    f"Sample(s) {missing_samples[:5]} not present in {vcf_path}; "
                    "balanced_sample should only choose ids present in the panel."
                )
            for pos, ref, alt in group.select("pos", "ref", "alt").iter_rows():
                matches = [
                    rec
                    for rec in vf.fetch(f"chr{chrom}", pos - 1, pos)
                    if rec.pos == pos
                ]
                if not matches:
                    no_record += 1
                    continue
                rec = matches[0]
                if alt not in (rec.alts or ()):
                    alt_not_present += 1
                    continue
                alt_index = rec.alts.index(alt) + 1  # REF is allele 0
                out_chrom.append(chrom)
                out_pos.append(pos)
                out_ref.append(ref)
                out_alt.append(alt)
                for sid in sample_ids:
                    gt = rec.samples[sid].get("GT")
                    if gt is None or any(a is None for a in gt):
                        columns[sid].append(-1)
                    else:
                        columns[sid].append(sum(1 for a in gt if a == alt_index))
                kept += 1

    elapsed = time.monotonic() - start
    total = kept + no_record + alt_not_present
    logger.info(
        "Extraction: kept=%d no_record=%d alt_not_present=%d total=%d (%.1fs)",
        kept,
        no_record,
        alt_not_present,
        total,
        elapsed,
    )

    frame = pl.DataFrame(
        {"chrom": out_chrom, "pos": out_pos, "ref": out_ref, "alt": out_alt}
        | {sid: pl.Series(columns[sid], dtype=pl.Int8) for sid in sample_ids}
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(cache_path)
    return frame


def write_masked_vcf(
    path: Path,
    sites: list[tuple[str, int, str, str]],
    dosages: list[int],
    indices: list[int],
    sample: str,
    *,
    homref_as_dot: bool = True,
) -> None:
    """Write a masked, array-shaped VCF for one sample at one coverage level.

    A kept site with dosage -1 (no call at that position) is an absent row --
    on an array, "absent" means "untyped". A kept hom-ref site is written with
    `ALT='.'` by default, matching what `ingest` writes for an assayed
    reference call, so `prs._restore_homref_sites` is genuinely exercised.
    """
    contigs = sorted({sites[i][0] for i in indices}, key=lambda c: (len(c), c))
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
    rows = []
    for i in indices:
        dose = dosages[i]
        if dose < 0:
            continue
        chrom, pos, ref, alt = sites[i]
        if dose == 0:
            written_alt = "." if homref_as_dot else alt
            gt = "0/0"
        elif dose == 1:
            written_alt = alt
            gt = "0/1"
        else:
            written_alt = alt
            gt = "1/1"
        rows.append((chrom, pos))
        lines.append(
            "\t".join([chrom, str(pos), ".", ref, written_alt, ".", ".", ".", "GT", gt])
        )

    text_path = path.with_suffix("")
    text_path.write_text("\n".join(lines) + "\n")

    import pysam

    pysam.tabix_compress(str(text_path), str(path), force=True)
    pysam.tabix_index(str(path), preset="vcf", force=True)
    text_path.unlink(missing_ok=True)


def _capturing_backend(target: dict):
    """Wrap `prs._ancestry_backend` to capture the raw `AncestryInference`.

    `AncestryResult` (what `prs.infer_ancestry` returns) does not carry the
    projected PC coordinates, only the classifier output. This seam -- the
    same one `tests/test_prs.py` uses to stub the backend -- lets the script
    see the raw object for the centroid-distance column without touching
    `prs.py`.
    """
    from gene_analyser import prs

    real_backend = prs._ancestry_backend

    def capturing():
        infer, load_model, read = real_backend()

        def wrapped(*args, **kwargs):
            result = infer(*args, **kwargs)
            target["last"] = result
            return result

        return wrapped, load_model, read

    return capturing


def install_capturing_backend(target: dict) -> None:
    """Point `prs._ancestry_backend` at the capturing wrapper.

    The seam is a zero-arg callable that `infer_ancestry` invokes on every
    call. Assigning the factory's *result* — a tuple — instead of the factory
    crashed the first calibration run at the first inference.
    """
    from gene_analyser import prs

    prs._ancestry_backend = _capturing_backend(target)


def report(
    rows: list[dict],
    loo_accuracy: float,
    current_gate: float,
) -> None:
    header = (
        f"{'level':<8} {'nominal':>8} {'observed':>9} {'n':>5} {'refused':>8} "
        f"{'acc':>6} {'AFR':>6} {'AMR':>6} {'EAS':>6} {'EUR':>6} {'SAS':>6} "
        f"{'->AMR':>7} {'post':>6} {'post_wrong':>11} {'centroid':>9}"
    )
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        by_label = row["accuracy_by_label"]
        centroid = row["mean_centroid_ratio"]
        centroid_s = f"{centroid:.3f}" if centroid is not None else "n/a"
        marker = " *" if row["brackets_gate"] else ""
        print(
            f"{row['level_name']:<8} {row['nominal'] * 100:>7.0f}% {row['observed']:>9.3f} "
            f"{row['n']:>5} {row['refused']:>8} {row['accuracy']:>6.3f} "
            f"{by_label.get('AFR', 0.0):>6.3f} {by_label.get('AMR', 0.0):>6.3f} "
            f"{by_label.get('EAS', 0.0):>6.3f} {by_label.get('EUR', 0.0):>6.3f} "
            f"{by_label.get('SAS', 0.0):>6.3f} {row['collapse_rate']:>7.3f} "
            f"{row['mean_posterior']:>6.3f} {row['mean_posterior_when_wrong']:>11.3f} "
            f"{centroid_s:>9}{marker}"
        )

    print(
        f"\nModel leave-one-out ceiling: {loo_accuracy:.4f} (from ancestry_model_*_meta.json)."
    )
    coverage_accuracy = [(r["observed"], r["accuracy"]) for r in rows]
    for threshold in DEFAULT_THRESHOLDS:
        floor = breakdown_level(coverage_accuracy, threshold)
        floor_s = (
            f"{floor:.3f}" if floor is not None else "not reached by any level tested"
        )
        print(
            f"Accuracy stays at or above {threshold:.2f} down to observed coverage {floor_s}."
        )
    print(f"Current gate (settings.min_ancestry_coverage): {current_gate:.2f}.")
    print(
        "\nThis script does not change the gate. Decide the value from this "
        "table and change it in a separate commit."
    )

    _report_self_match_bias(rows)


def _report_self_match_bias(rows: list[dict]) -> None:
    """Issue #61: print raw vs. leave-one-out recovery beside each other.

    The masked samples are the ancestry model's own training set, so a
    sample's own reference point can sit among its k neighbours and vote for
    itself. This reproduces the classifier twice per sample -- once with that
    row included, once excluded -- and reports both, so the reader sees the
    honest (leave-one-out) recovery instead of only the inflated raw number.
    """
    loo_rows = [r for r in rows if r["loo_n"] > 0]
    if not loo_rows:
        print(
            "\nSelf-match bias (issue #61): leave-one-out comparison "
            "unavailable -- no level produced usable PC coordinates (the "
            "reference model or reference PCs likely failed to load)."
        )
        return

    print(
        "\nSelf-match bias (issue #61): the masked samples are the model's "
        "own training set, so a sample's own reference point can vote for "
        "itself. `raw` includes it, `loo` excludes it. `agree` is how often "
        "the raw reproduction matched just-prs's own answer -- if it is not "
        "~1.00, the loo column cannot be trusted."
    )
    header = f"{'level':<8} {'observed':>9} {'n_loo':>6} {'raw':>7} {'loo':>7} {'inflation':>10} {'agree':>7}"
    print()
    print(header)
    print("-" * len(header))
    low_agreement: list[str] = []
    for row in loo_rows:
        if row["repro_agreement"] < 0.99:
            low_agreement.append(row["level_name"])
        print(
            f"{row['level_name']:<8} {row['observed']:>9.3f} {row['loo_n']:>6} "
            f"{row['repro_accuracy']:>7.3f} {row['loo_accuracy']:>7.3f} "
            f"{row['self_match_inflation']:>10.3f} {row['repro_agreement']:>7.3f}"
        )

    print("\nLeave-one-out breakdown (the honest coverage floor):")
    loo_coverage_accuracy = [(r["observed"], r["loo_accuracy"]) for r in loo_rows]
    for threshold in DEFAULT_THRESHOLDS:
        floor = breakdown_level(loo_coverage_accuracy, threshold)
        floor_s = (
            f"{floor:.3f}" if floor is not None else "not reached by any level tested"
        )
        print(
            f"Leave-one-out accuracy stays at or above {threshold:.2f} down to observed coverage {floor_s}."
        )

    if low_agreement:
        print(
            f"\nWARNING: reproduction disagreed with just-prs's own answer "
            f"(agree < 0.99) at level(s) {', '.join(low_agreement)}. The "
            "leave-one-out figures for those levels are not trustworthy."
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--samples-per-superpop", type=int, default=40)
    parser.add_argument(
        "--levels", type=str, default=",".join(str(v) for v in DEFAULT_LEVELS)
    )
    parser.add_argument(
        "--array-sites",
        type=Path,
        default=None,
        help="Real vendor export; adds a real-array coverage level.",
    )
    parser.add_argument(
        "--homref-as-dot", dest="homref_as_dot", action="store_true", default=True
    )
    parser.add_argument(
        "--no-homref-as-dot", dest="homref_as_dot", action="store_false"
    )
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--build", type=str, default="GRCh38")
    args = parser.parse_args()

    from gene_analyser import prs
    from gene_analyser.config import Settings
    from gene_analyser.config import settings as default_settings

    levels = [float(x) for x in args.levels.split(",") if x.strip()]
    if 1.0 not in levels:
        levels.append(1.0)
    levels = sorted(set(levels))

    sites, refpcs, meta = _load_assets(default_settings, args.build)
    labels = dict(zip(refpcs["iid"], refpcs["superpop"], strict=True))

    rng = random.Random(args.seed)
    sample_ids = balanced_sample(labels, args.samples_per_superpop, rng)
    logger.info(
        "Selected %d reference samples across %d superpopulations",
        len(sample_ids),
        len(set(labels.values())),
    )

    out_dir = default_settings.results_dir / "ancestry_calibration"
    cache_path = args.cache or (
        out_dir
        / f"reference_genotypes_{default_settings.reference_panel}_{args.build}.parquet"
    )
    genotypes = extract_reference_genotypes(
        default_settings,
        sites,
        sample_ids,
        cache_path=cache_path,
        refresh=args.refresh_cache,
    )
    # Intersect chosen samples with what extraction actually produced columns for.
    sample_ids = [s for s in sample_ids if s in genotypes.columns]

    # `genotypes` only contains sites that were actually matched in the panel
    # (extraction drops no_record/alt_not_present sites), so the site list
    # used for masking and VCF writing must come from `genotypes` itself, not
    # from the original (larger) model site list -- otherwise mask indices
    # would point at the wrong sites.
    site_tuples = list(genotypes.select("chrom", "pos", "ref", "alt").iter_rows())
    dosage_by_sample = {sid: genotypes[sid].to_list() for sid in sample_ids}
    n_sites = genotypes.height

    array_indices = None
    if args.array_sites:
        sys.path.insert(0, str(Path(__file__).parent))
        from benchmark_imputation import load_array_sites  # noqa: E402

        array_positions = load_array_sites(args.array_sites)
        array_indices = [
            i
            for i, (_, pos, _, _) in enumerate(
                zip(
                    genotypes["chrom"],
                    genotypes["pos"],
                    genotypes["ref"],
                    genotypes["alt"],
                    strict=False,
                )
            )
            if pos in array_positions
        ]

    ungated = Settings(
        data_dir=default_settings.data_dir,
        results_dir=default_settings.results_dir,
        reference_panel=default_settings.reference_panel,
        min_ancestry_coverage=0.0,
    )

    capture: dict = {}
    install_capturing_backend(capture)

    centroid, mean_radius = [], 0.0
    loo_ref_pcs: list[list[float]] | None = None
    loo_ref_iids: list[str] = []
    loo_ref_superpops: list[str] = []
    loo_k = 20
    try:
        import numpy as np
        from just_prs.ancestry import load_ancestry_model

        model = load_ancestry_model(
            default_settings.data_dir / "just-prs" / "ancestry",
            default_settings.reference_panel,
            args.build,
        )
        ref_pcs_rows = [list(row) for row in np.asarray(model.ref_pcs)]
        centroid, mean_radius = reference_centroid_and_radius(ref_pcs_rows)

        # Issue #61: reuse the same conversion for the leave-one-out neighbour
        # pool. `refpcs["iid"][i]` only names the sample in `ref_pcs` row `i`
        # if the two are the same length and in the same order -- assert it
        # rather than risk silently mis-indexing and excluding the wrong row.
        candidate_iids = refpcs["iid"].to_list()
        candidate_superpops = refpcs["superpop"].to_list()
        if len(candidate_iids) == len(ref_pcs_rows):
            loo_ref_pcs = ref_pcs_rows
            loo_ref_iids = candidate_iids
            loo_ref_superpops = candidate_superpops
            if "knn_k" not in meta:
                logger.warning(
                    "Ancestry model metadata has no knn_k; defaulting to %d", loo_k
                )
            else:
                loo_k = int(meta["knn_k"])
        else:
            logger.warning(
                "refpcs (%d rows) and model.ref_pcs (%d rows) disagree in length; "
                "leave-one-out columns will read n/a rather than risk mis-indexing",
                len(candidate_iids),
                len(ref_pcs_rows),
            )
    except Exception as exc:  # noqa: BLE001 - the centroid/LOO columns are best-effort
        logger.warning(
            "Could not compute reference centroid/leave-one-out pool; those "
            "columns will read n/a (%s)",
            exc,
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="ancestry_calibration_"))
    detail_rows: list[dict] = []
    result_rows: list[dict] = []
    try:
        run_levels: list[tuple[str, float, list[int]]] = [
            (f"{lvl:.2f}", lvl, mask_indices(n_sites, lvl, level_rng(args.seed, lvl)))
            for lvl in levels
        ]
        if array_indices is not None:
            run_levels.append(
                (
                    "array",
                    len(array_indices) / n_sites if n_sites else 0.0,
                    array_indices,
                )
            )

        for level_name, nominal, indices in run_levels:
            stats = LevelStats()
            for sid in sample_ids:
                vcf_path = tmp_dir / f"{level_name}_{sid}.vcf.gz"
                write_masked_vcf(
                    vcf_path,
                    site_tuples,
                    dosage_by_sample[sid],
                    indices,
                    sid,
                    homref_as_dot=args.homref_as_dot,
                )
                capture.clear()
                try:
                    result = prs.infer_ancestry(
                        vcf_path, ungated, genome_build=args.build
                    )
                finally:
                    vcf_path.unlink(missing_ok=True)
                    Path(str(vcf_path) + ".tbi").unlink(missing_ok=True)

                true_label = labels[sid]
                if result is None:
                    stats.add_refusal()
                    detail_rows.append(
                        {
                            "level": level_name,
                            "iid": sid,
                            "true": true_label,
                            "predicted": None,
                            "posterior": None,
                            "coverage": None,
                            "predicted_repro": None,
                            "predicted_loo": None,
                        }
                    )
                    continue

                ratio = None
                repro_label = loo_label = None
                raw = capture.get("last")
                pc_coords = (
                    list(getattr(raw, "pc_coords", []) or []) if raw is not None else []
                )
                if raw is not None and centroid:
                    ratio = centroid_ratio(pc_coords or None, centroid, mean_radius)

                # Issue #61: reproduce just-prs's classifier once with the
                # sample's own reference row included, once excluded.
                if pc_coords and loo_ref_pcs is not None:
                    repro = knn_predict(
                        loo_ref_pcs, loo_ref_superpops, pc_coords, loo_k
                    )
                    if repro is not None:
                        repro_label = repro[0]
                    row_index = reference_row_index(loo_ref_iids, sid)
                    if row_index is not None:
                        loo = knn_predict(
                            loo_ref_pcs,
                            loo_ref_superpops,
                            pc_coords,
                            loo_k,
                            exclude_index=row_index,
                        )
                        if loo is not None:
                            loo_label = loo[0]

                stats.add(
                    true_label,
                    result.superpopulation,
                    result.confidence,
                    result.coverage,
                    ratio,
                    repro_label=repro_label,
                    loo_label=loo_label,
                )
                detail_rows.append(
                    {
                        "level": level_name,
                        "iid": sid,
                        "true": true_label,
                        "predicted": result.superpopulation,
                        "posterior": result.confidence,
                        "coverage": result.coverage,
                        "predicted_repro": repro_label,
                        "predicted_loo": loo_label,
                    }
                )

            result_rows.append(
                {
                    "level_name": level_name,
                    "nominal": nominal,
                    "observed": stats.mean_coverage,
                    "n": stats.n,
                    "refused": stats.refused,
                    "accuracy": stats.accuracy,
                    "accuracy_by_label": stats.accuracy_by_label,
                    "collapse_rate": stats.collapse_rate(),
                    "mean_posterior": stats.mean_posterior,
                    "mean_posterior_when_wrong": stats.mean_posterior_when_wrong,
                    "mean_centroid_ratio": stats.mean_centroid_ratio,
                    "brackets_gate": abs(
                        stats.mean_coverage - default_settings.min_ancestry_coverage
                    )
                    < 0.05,
                    "loo_n": stats.loo_n,
                    "repro_accuracy": stats.repro_accuracy,
                    "loo_accuracy": stats.loo_accuracy,
                    "self_match_inflation": stats.self_match_inflation,
                    "repro_agreement": stats.repro_agreement,
                }
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not sample_ids:
        raise SystemExit("No reference samples selected; nothing to calibrate.")

    out_path = args.out or (out_dir / "recovery.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        fh.write(
            "level,nominal,observed,n,refused,accuracy,collapse_rate,mean_posterior,"
            "mean_posterior_when_wrong,mean_centroid_ratio,loo_n,accuracy_repro,"
            "accuracy_loo,self_match_inflation,repro_agreement\n"
        )
        for row in result_rows:
            centroid_s = (
                ""
                if row["mean_centroid_ratio"] is None
                else f"{row['mean_centroid_ratio']:.4f}"
            )
            fh.write(
                f"{row['level_name']},{row['nominal']:.4f},{row['observed']:.4f},{row['n']},"
                f"{row['refused']},{row['accuracy']:.4f},{row['collapse_rate']:.4f},"
                f"{row['mean_posterior']:.4f},{row['mean_posterior_when_wrong']:.4f},{centroid_s},"
                f"{row['loo_n']},{row['repro_accuracy']:.4f},{row['loo_accuracy']:.4f},"
                f"{row['self_match_inflation']:.4f},{row['repro_agreement']:.4f}\n"
            )

    detail_path = out_dir / "recovery_detail.csv"
    with detail_path.open("w") as fh:
        fh.write(
            "level,iid,true,predicted,posterior,coverage,predicted_repro,predicted_loo\n"
        )
        for row in detail_rows:
            fh.write(
                f"{row['level']},{row['iid']},{row['true']},{row['predicted'] or ''},"
                f"{'' if row['posterior'] is None else f'{row["posterior"]:.4f}'},"
                f"{'' if row['coverage'] is None else f'{row["coverage"]:.4f}'},"
                f"{row['predicted_repro'] or ''},{row['predicted_loo'] or ''}\n"
            )

    report(
        result_rows,
        meta.get("loo_accuracy", float("nan")),
        default_settings.min_ancestry_coverage,
    )
    print(f"\nFull table: {out_path}\nPer-sample detail: {detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the local gnomAD allele-frequency table `gene_analyser.gnomad.GnomadAF` reads.

See `specs/bd522de1_gnomad-frequency-lookup_v2.md` for the full design and the
evidence behind every decision below; this docstring is the short version.

## What this needs

- `settings.clinvar_vcf` already downloaded. On Windows that is
  `.\\scripts\\run.ps1 -Fetch clinvar`, not `uv run`. Linux / in-container:
  `scripts/fetch_reference_data.py --what clinvar`.
- Network access to a gnomAD v4.1 sites mirror (Google Cloud Storage by
  default, `--host s3` for the S3 mirror) *unless* `--url-template` points at
  files already on disk.
- Hours, not minutes, and tens to hundreds of gigabytes of transfer even
  though the table this writes lands around 5 MB. The size gap is the whole
  engineering problem here: gnomAD has nothing indexed by "positions ClinVar
  cares about", so getting a ~5 MB answer means touching a lot more than 5 MB
  of gnomAD.

## What it costs, and the measure-chr21-first rule

Region-merged ranged reads (the default mode) were measured at two very
different costs by two independent runs against real ClinVar positions: one
extrapolated to a few GB and a few hours, the other to ~774 GB and ~71 hours
-- worse than downloading gnomAD's entire 198 GB exomes set. The difference is
redundant re-fetching of the same bgzf blocks by neighbouring variants in the
same gene, which region merging is supposed to remove. Merging is a
hypothesis about the cost, not a measurement.

    uv run scripts/build_gnomad_af.py --chromosomes 21

MEASURE THIS FIRST. It prints region count, span and a running byte counter.
Multiply the byte total by ~20 for a genome-wide estimate. If that extrapolates
above ~200 GB, region-merged ranged reads have lost to plain sequential
streaming -- use `--stream` instead, which downloads each source file exactly
once, transfers exactly 198 GB (exomes) with no redundancy, and cannot be
worse than itself.

## Indel representation

ClinVar and gnomAD are both left-aligned against GRCh38, so exact ref/alt
string matching is correct for SNVs -- the overwhelming majority of what an
array assays and therefore of what `clinvar.annotate` can ever ask about.
Indel representation can still differ between the two sources; those keys
sometimes get no row, which degrades to today's behaviour (no gnomAD
frequency) rather than to a wrong one. This script does not add a
normalisation layer.

## The bcftools fallback

If neither ranged reads nor `--stream` work from wherever this runs (a
firewalled network, a mirror that has changed shape), `bcftools view -R` and
`bcftools query -R` over an HTTPS URL exercise the same remote-ranged-read
path as `pysam.VariantFile` and can be scripted by hand against a region file
this script's `--probe` output helps construct. That is a manual escape
hatch, not a mode this script implements.

## Why not a live lookup at annotate time

`clinvar.annotate` only ever needs ~10-50 gnomAD lookups per run -- one per
sample variant that already matched a pathogenic ClinVar record. A live
remote lookup would be smaller and simpler than this whole script. It is
rejected on privacy, not on cost: a ranged read into a sorted VCF is a
byte-offset request, and the offsets this pipeline would ever request are
exactly the set of pathogenic loci a given person carries -- sent to a third
party that logs it. A prebuilt table's own fetch pattern is driven by
ClinVar, not by any one person's genome, and is identical for every user of
this pipeline. Under CLAUDE.md's "personal data is local-only" rule that is
not a close call. Do not re-add a live lookup path.

## Continental frequencies

Column 8 (`af_groups`) packs per-group allele frequencies for the five
continental groups the pipeline's inferred ancestry can map onto
(`afr`, `amr`, `eas`, `nfe`, `sas`). The plausibility gate does not
read it — it still judges on the existing `af`/`an`/`nhomalt` columns
(grpmax/global). A v1 seven-column table keeps working until someone
chooses to rebuild: the reader loads it with empty groups.

## Usage

    uv run scripts/build_gnomad_af.py --probe                # one region, then exit
    uv run scripts/build_gnomad_af.py --chromosomes 21        # MEASURE FIRST
    uv run scripts/build_gnomad_af.py                         # exomes, all chromosomes
    uv run scripts/build_gnomad_af.py --stream                # bounded fallback
    uv run scripts/build_gnomad_af.py --min-stars 2            # smaller, faster, riskier

Windows (ClinVar first, then the build in the container — never `uv run`):

    .\\scripts\\run.ps1 -Fetch clinvar

    $env:MSYS_NO_PATHCONV = '1'
    docker run --rm -v "${PWD}/resources:/app/resources" -v "${PWD}/scripts:/app/scripts" `
      -v "${PWD}/src:/app/src" --entrypoint python gene-analyser:local scripts/build_gnomad_af.py --probe

Never run this against a real mirror inside an automated test or a sandboxed
session -- every test in `tests/test_build_gnomad_af.py` points
`--url-template` at a small local synthetic VCF instead.
"""

from __future__ import annotations

import argparse
import bisect
import logging
import sys
import time
import urllib.request
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pysam

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gene_analyser.clinvar import (  # noqa: E402
    MIN_PLAUSIBLE_HOMOZYGOTE_AF,
    canonical_chrom,
    is_pathogenic,
    review_status_to_stars,
)
from gene_analyser.config import require_file, settings  # noqa: E402
from gene_analyser.gnomad import GroupFrequency, _parse_groups  # noqa: E402
from gene_analyser.vcfio import info_get, info_str  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("build_gnomad_af")

# How far a key is expanded before merging into fetch regions, and how close
# two expanded keys must be to merge into one region. Both are build-cost
# knobs, not correctness knobs -- a smaller window or a smaller merge-gap
# fetches less but risks missing the nearby "was this even surveyed" evidence
# the zero-row decision needs.
DEFAULT_WINDOW = 100
DEFAULT_MERGE_GAP = 30_000

# Below this allele number, "gnomAD never saw it" is a coverage gap rather
# than real evidence, so no zero row is written -- an absent key just gets no
# row, same as today. Derived from clinvar.MIN_PLAUSIBLE_HOMOZYGOTE_AF: under
# Hardy-Weinberg the chance of observing zero copies of a variant at that
# frequency across AN chromosomes is (1 - MIN_PLAUSIBLE_HOMOZYGOTE_AF)^AN,
# about 2e-9 at AN = 20,000 -- decisive well below what gnomAD usually
# reports for a surveyed site.
MIN_SURVEYED_AN = 20_000
assert (1 - MIN_PLAUSIBLE_HOMOZYGOTE_AF) ** MIN_SURVEYED_AN < 1e-8, (
    "MIN_SURVEYED_AN no longer clears the decisiveness bar this comment claims"
)

# The five gnomAD v4 genetic-ancestry groups the pipeline's own inferred
# super-population can map onto (1000 Genomes AFR/AMR/EAS/EUR/SAS).
# ami, asj, fin, mid and remaining are left out: nothing reads them.
CONTINENTAL_GROUPS = ("afr", "amr", "eas", "nfe", "sas")

# Display-quality floor, not a decision floor. Below this a group's
# frequency is not worth printing: one observed allele in 2,000 chromosomes
# is 5e-4, roughly half clinvar.MIN_PLAUSIBLE_HOMOZYGOTE_AF, so under that
# size the estimate cannot tell "rare" from "never seen". Do not confuse
# this with MIN_SURVEYED_AN, which gates the surveyed-absent zero row.
MIN_GROUP_AN = 2_000

# gnomAD's exomes/genomes files use one set of INFO names; the joint file
# renames every one of them with a `_joint` suffix (and v2/v3 called grpmax
# `popmax`). A parser written against one naming finds nothing in another and
# does not error -- so field names are always looked up through this dict,
# never assumed.
#
# Per-group templates: gnomAD v4.1 exomes/genomes name these AF_<group> /
# AN_<group> (verified). The joint file's AF_joint_<group> / AN_joint_<group>
# form is UNVERIFIED -- assumed by analogy with AF_joint / AN_joint. The
# header check in `_fetch_chromosome_records` is what catches a wrong guess
# (empty continental columns, not wrong numbers). Never format a group
# field name inline; always go through this dict.
FIELD_NAMES: dict[str, dict[str, str]] = {
    "exomes": {
        "af": "AF",
        "af_grpmax": "AF_grpmax",
        "an": "AN",
        "nhomalt": "nhomalt",
        "af_group": "AF_{group}",
        "an_group": "AN_{group}",
    },
    "genomes": {
        "af": "AF",
        "af_grpmax": "AF_grpmax",
        "an": "AN",
        "nhomalt": "nhomalt",
        "af_group": "AF_{group}",
        "an_group": "AN_{group}",
    },
    "joint": {
        "af": "AF_joint",
        "af_grpmax": "AF_grpmax_joint",
        "an": "AN_joint",
        "nhomalt": "nhomalt_joint",
        "af_group": "AF_joint_{group}",  # UNVERIFIED, see the header check
        "an_group": "AN_joint_{group}",  # UNVERIFIED
    },
}

SOURCE_LABELS: dict[str, str] = {
    "exomes": "gnomAD v4.1 exomes",
    "genomes": "gnomAD v4.1 genomes",
    "joint": "gnomAD v4.1 joint",
}

# Google Cloud Storage is the default mirror: measured 3.4x faster than the S3
# mirror from here. Azure is decommissioned and gnomad-public-requester-pays
# returns 400 -- neither is offered as a --host choice.
DEFAULT_URL_TEMPLATES: dict[str, str] = {
    "gcs": (
        "https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/"
        "vcf/{source}/gnomad.{source}.v4.1.sites.chr{chrom}.vcf.bgz"
    ),
    "s3": (
        "https://gnomad-public-us-east-1.s3.amazonaws.com/release/4.1/vcf/"
        "{source}/gnomad.{source}.v4.1.sites.chr{chrom}.vcf.bgz"
    ),
}

PROBE_CHROM = "21"
PROBE_START = 25_880_000
PROBE_WINDOW = 200


# --- Data shapes -------------------------------------------------------------


@dataclass(frozen=True)
class Key:
    """One position ClinVar's pathogenic set says `clinvar.annotate` can ask about."""

    chrom: str  # canonicalised: bare '1', 'X', 'Y' -- never 'MT', see collect_pathogenic_keys
    pos: int
    ref: str
    alt: str


@dataclass(frozen=True)
class Region:
    """A merged fetch window: one or more keys' `--window` expansions, joined
    together whenever they are within `--merge-gap` of each other."""

    chrom: str
    start: int  # 1-based, inclusive
    end: int  # 1-based, inclusive

    @property
    def span(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True)
class GnomadRecord:
    """One (position, allele) observation read out of a gnomAD sites record,
    with field names already resolved for whichever `--source` produced it."""

    pos: int
    ref: str
    alt: str
    filter_pass: bool
    af: float | None
    an: int | None
    nhomalt: int | None
    groups: dict[str, GroupFrequency] = field(default_factory=dict)


@dataclass(frozen=True)
class Row:
    """One line of the output table -- see the "Table format" section of the plan."""

    chrom: str
    pos: int
    ref: str
    alt: str
    af: float
    an: int
    nhomalt: int | None
    groups: dict[str, GroupFrequency] = field(default_factory=dict)


@dataclass
class BuildStats:
    keys_targeted: int = 0
    exact_matches: int = 0
    surveyed_absent: int = 0
    no_row: int = 0
    rows_with_groups: int = 0
    regions: int = 0
    span: int = 0
    bytes_read: int = 0


# --- Step 2: collect keys -----------------------------------------------------


def collect_pathogenic_keys(clinvar_path: Path, *, min_stars: int = 0) -> list[Key]:
    """Every (chrom, pos, ref, alt) `clinvar.annotate` could ever ask gnomAD about.

    Filters with `clinvar.is_pathogenic` -- imported, never reimplemented, so
    the build set and the runtime filter cannot drift (issue #4's explicit
    requirement). MT is skipped entirely: `implausible_homozygote` exempts
    `homoplasmic` calls unconditionally, so an MT frequency could never change
    an outcome, and gnomAD's MT release uses a different schema
    (`AF_hom`/`AF_het`) that would need separate handling for no benefit.
    """
    keys: list[Key] = []
    with pysam.VariantFile(str(clinvar_path)) as vf:
        for rec in vf:
            if not is_pathogenic(info_str(rec, "CLNSIG")):
                continue
            stars = review_status_to_stars(info_str(rec, "CLNREVSTAT"))
            if stars < min_stars:
                continue
            if rec.ref is None or not rec.alts:
                continue
            canonical = canonical_chrom(rec.chrom)
            if canonical == "MT":
                continue
            for alt in rec.alts:
                keys.append(Key(canonical, rec.pos, rec.ref, alt))
    return keys


# --- Step 3: merge into regions -----------------------------------------------


def _chrom_sort_key(chrom: str) -> tuple[int, object]:
    """Numeric chromosomes sort numerically; X/Y/anything else sorts after, alphabetically."""
    return (0, int(chrom)) if chrom.isdigit() else (1, chrom)


def merge_regions(keys: Sequence[Key], *, window: int, merge_gap: int) -> list[Region]:
    """Expand each key by `window`, merge anything within `merge_gap`, per chromosome.

    Region merging is what removes the redundant re-fetching that made
    position-by-position ranged reads cost ~774 GB in the independent
    measurement this plan is based on -- see the module docstring.
    """
    by_chrom: dict[str, list[int]] = defaultdict(list)
    for key in keys:
        by_chrom[key.chrom].append(key.pos)

    regions: list[Region] = []
    for chrom in sorted(by_chrom, key=_chrom_sort_key):
        positions = sorted(by_chrom[chrom])
        cur_start = cur_end = None
        for pos in positions:
            lo, hi = max(1, pos - window), pos + window
            if cur_start is None:
                cur_start, cur_end = lo, hi
            elif lo - cur_end <= merge_gap:
                cur_end = max(cur_end, hi)
            else:
                regions.append(Region(chrom, cur_start, cur_end))
                cur_start, cur_end = lo, hi
        if cur_start is not None:
            regions.append(Region(chrom, cur_start, cur_end))
    return regions


# --- Step 4/5: field extraction and the decision rule -------------------------


def _scalar(value) -> object | None:
    """Read a Number=1 INFO value, which pysam may still hand back as a 1-tuple."""
    if isinstance(value, tuple):
        return value[0] if value else None
    return value


def _at_index(value, index: int) -> object | None:
    """Read a Number=A INFO value at a specific allele index -- never index 0
    unconditionally, since gnomAD is split one ALT per record but this code
    must not assume that stays true (see "Representation notes" in the plan)."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return value[index] if index < len(value) else None
    return value if index == 0 else None


def _choose_af(af_grpmax: float | None, af: float | None) -> float | None:
    """AF_grpmax where present, else AF -- never the reverse.

    AF_grpmax is always >= AF, so preferring it errs toward reporting a
    finding rather than suppressing one: a variant common in one ancestry
    group but rare globally does produce real homozygotes in someone from
    that group.
    """
    return af_grpmax if af_grpmax is not None else af


def _is_pass(rec) -> bool:
    """True for an explicit PASS or an unset filter; false for anything else.

    Only PASS records may supply an AF (a non-PASS record failed gnomAD's own
    QC), but a non-PASS record still counts as coverage evidence for the
    surveyed-AN window -- it proves the region was sequenced.
    """
    keys = set(rec.filter.keys())
    return not keys or keys == {"PASS"}


def decide_row(
    key: Key,
    records_in_window: Sequence[GnomadRecord],
    *,
    min_surveyed_an: int = MIN_SURVEYED_AN,
) -> Row | None:
    """The three-state decision rule, applied to one key.

    `records_in_window` must already be filtered to gnomAD records within
    `--window` of `key.pos` -- this function does no filtering of its own,
    both callers (the real fetch pipeline and the tests) do that filtering
    explicitly so there is exactly one place window/merge-gap semantics live.

    - An exact chrom/pos/ref/alt match on a PASS record -> its AF, AN and
      nhomalt, plus any continental groups that record carried.
    - Otherwise, any windowed record (PASS or not) with AN >= min_surveyed_an
      -> `af=0.0` with that AN and `groups={}`. A nearby record proving the
      region was surveyed is evidence about the position overall, not about
      any one group's survey size, so it makes no continental claim.
    - Otherwise -> None. No row is written; a lookup here degrades to
      today's "gnomAD has nothing to say" behaviour.
    """
    for record in records_in_window:
        if (
            record.pos == key.pos
            and record.ref == key.ref
            and record.alt == key.alt
            and record.filter_pass
            and record.af is not None
            and record.an is not None
        ):
            return Row(
                key.chrom,
                key.pos,
                key.ref,
                key.alt,
                af=record.af,
                an=record.an,
                nhomalt=record.nhomalt,
                groups=record.groups,
            )

    best_an = max((r.an for r in records_in_window if r.an is not None), default=None)
    if best_an is not None and best_an >= min_surveyed_an:
        return Row(
            key.chrom,
            key.pos,
            key.ref,
            key.alt,
            af=0.0,
            an=best_an,
            nhomalt=0,
            groups={},
        )

    return None


def _records_within_window(
    records_sorted: list[GnomadRecord], positions: list[int], pos: int, window: int
) -> list[GnomadRecord]:
    """Slice a pos-sorted record list to those within `window` of `pos`."""
    lo = bisect.bisect_left(positions, pos - window)
    hi = bisect.bisect_right(positions, pos + window)
    return records_sorted[lo:hi]


def _resolve_contig(vf: pysam.VariantFile, chrom: str) -> str | None:
    """Reconcile 'chr1' vs '1' naming between this script and the source VCF."""
    bare = chrom.removeprefix("chr")
    for candidate in (f"chr{bare}", bare):
        if candidate in vf.header.contigs:
            return candidate
    return None


def _groups_from_rec(
    rec, field_names: dict[str, str], index: int
) -> dict[str, GroupFrequency]:
    """Per-group AF (Number=A, this alt) and AN (Number=1) above MIN_GROUP_AN."""
    groups: dict[str, GroupFrequency] = {}
    for group in CONTINENTAL_GROUPS:
        af_g = _at_index(
            info_get(rec, field_names["af_group"].format(group=group)), index
        )
        an_g = _scalar(info_get(rec, field_names["an_group"].format(group=group)))
        if af_g is None or an_g is None:
            continue
        an_int = int(an_g)
        if an_int < MIN_GROUP_AN:
            continue
        groups[group] = GroupFrequency(af=float(af_g), an=an_int)
    return groups


def _gnomad_records_from_rec(
    rec, field_names: dict[str, str]
) -> Iterable[GnomadRecord]:
    if rec.ref is None or not rec.alts:
        return
    an = _scalar(info_get(rec, field_names["an"]))
    an_int = int(an) if an is not None else None
    filter_pass = _is_pass(rec)
    for index, alt in enumerate(rec.alts):
        af_grpmax = _at_index(info_get(rec, field_names["af_grpmax"]), index)
        af = _choose_af(af_grpmax, _at_index(info_get(rec, field_names["af"]), index))
        nhomalt = _at_index(info_get(rec, field_names["nhomalt"]), index)
        yield GnomadRecord(
            pos=rec.pos,
            ref=rec.ref,
            alt=alt,
            filter_pass=filter_pass,
            af=float(af) if af is not None else None,
            an=an_int,
            nhomalt=int(nhomalt) if nhomalt is not None else None,
            groups=_groups_from_rec(rec, field_names, index),
        )


def _check_group_header(
    vf, source: str, chrom: str, field_names: dict[str, str]
) -> None:
    """Log how many per-group INFO fields this source actually declares.

    The joint file's AF_joint_<group> naming is unverified. If none of the
    templates resolve, continental columns will be empty for this source —
    a loud warning, not a silently blank column.
    """
    expected = [field_names["af_group"].format(group=g) for g in CONTINENTAL_GROUPS] + [
        field_names["an_group"].format(group=g) for g in CONTINENTAL_GROUPS
    ]
    present = [name for name in expected if name in vf.header.info]
    logger.info(
        "chr%s %s: %d/%d continental group INFO fields present",
        chrom,
        source,
        len(present),
        len(expected),
    )
    if not present:
        logger.warning(
            "chr%s %s: no continental group INFO fields resolved "
            "(tried templates %r / %r); continental columns will be empty "
            "for this source",
            chrom,
            source,
            field_names["af_group"],
            field_names["an_group"],
        )


def _source_url(url_template: str | None, host: str, source: str, chrom: str) -> str:
    template = url_template or DEFAULT_URL_TEMPLATES[host]
    return template.format(source=source, chrom=chrom)


def _fetch_chromosome_records(
    url_template: str | None,
    host: str,
    source: str,
    chrom: str,
    regions: Sequence[Region],
) -> tuple[list[GnomadRecord], int]:
    """One `pysam.VariantFile` handle per (source, chromosome), reused across
    every region -- opening per region costs a fresh index fetch and TLS
    handshake each time (measured at ~9.5-11s for a cold handle)."""
    url = _source_url(url_template, host, source, chrom)
    records: list[GnomadRecord] = []
    bytes_read = 0
    with pysam.VariantFile(url) as vf:
        contig = _resolve_contig(vf, chrom)
        if contig is None:
            return records, 0
        field_names = FIELD_NAMES[source]
        _check_group_header(vf, source, chrom, field_names)
        for region in regions:
            for rec in vf.fetch(contig, region.start - 1, region.end):
                bytes_read += len(str(rec))
                records.extend(_gnomad_records_from_rec(rec, field_names))
    return records, bytes_read


# --- --stream mode -------------------------------------------------------------


def _parse_info_field(info: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for kv in info.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            result[k] = v
    return result


def _stream_field(raw: str | None, index: int) -> str | None:
    if raw is None:
        return None
    parts = raw.split(",")
    if index >= len(parts) or parts[index] in ("", "."):
        return None
    return parts[index]


def _groups_from_info_dict(
    info: dict[str, str], field_names: dict[str, str], index: int
) -> dict[str, GroupFrequency]:
    """Per-group AF (Number=A) and AN (Number=1, first comma-field) above MIN_GROUP_AN."""
    groups: dict[str, GroupFrequency] = {}
    for group in CONTINENTAL_GROUPS:
        af_raw = _stream_field(
            info.get(field_names["af_group"].format(group=group)), index
        )
        an_raw = info.get(field_names["an_group"].format(group=group))
        if af_raw is None or an_raw in (None, "."):
            continue
        try:
            an_int = int(an_raw.split(",")[0])
        except ValueError:
            continue
        if an_int < MIN_GROUP_AN:
            continue
        groups[group] = GroupFrequency(af=float(af_raw), an=an_int)
    return groups


def _parse_stream_line(line: str, field_names: dict[str, str]) -> list[GnomadRecord]:
    """Parse one gnomAD VCF line with string operations, not `pysam.VariantFile`.

    Parsing gnomAD's ~664 INFO fields per exomes record with pysam measured
    ~5,600 records/s -- slower than the network this mode exists to bound.
    Only the AF/AN/nhomalt keys this build needs (including per-group) are
    ever read.
    """
    fields = line.rstrip("\n").split("\t")
    if len(fields) < 8:
        return []
    pos = int(fields[1])
    ref = fields[3]
    alts = fields[4].split(",")
    filter_field = fields[6]
    filter_pass = filter_field in ("PASS", ".", "")
    info = _parse_info_field(fields[7])

    an_raw = info.get(field_names["an"])
    an = int(an_raw.split(",")[0]) if an_raw not in (None, ".") else None

    out: list[GnomadRecord] = []
    for index, alt in enumerate(alts):
        af_grpmax_raw = _stream_field(info.get(field_names["af_grpmax"]), index)
        af_raw = _stream_field(info.get(field_names["af"]), index)
        af_grpmax = float(af_grpmax_raw) if af_grpmax_raw is not None else None
        af_val = float(af_raw) if af_raw is not None else None
        nhomalt_raw = _stream_field(info.get(field_names["nhomalt"]), index)
        out.append(
            GnomadRecord(
                pos=pos,
                ref=ref,
                alt=alt,
                filter_pass=filter_pass,
                af=_choose_af(af_grpmax, af_val),
                an=an,
                nhomalt=int(float(nhomalt_raw)) if nhomalt_raw is not None else None,
                groups=_groups_from_info_dict(info, field_names, index),
            )
        )
    return out


def stream_resolve(
    keys: Sequence[Key],
    lines: Iterable[str],
    field_names: dict[str, str],
    *,
    window: int,
    min_surveyed_an: int = MIN_SURVEYED_AN,
) -> dict[Key, Row]:
    """Sweep a position-sorted gnomAD stream once, deciding every key as soon
    as its window has fully passed. No index, no seeking, one pass -- the
    cost is exactly the file's size no matter how many keys this resolves.
    """
    keys_sorted = (
        sorted((k for k in keys if k.chrom == keys[0].chrom), key=lambda k: k.pos)
        if keys
        else []
    )
    results: dict[Key, Row] = {}
    buffer: deque[GnomadRecord] = deque()
    next_key_idx = 0
    last_pos: int | None = None

    def finalize_ready(current_pos: int | None) -> None:
        nonlocal next_key_idx
        while next_key_idx < len(keys_sorted):
            key = keys_sorted[next_key_idx]
            if current_pos is not None and key.pos + window >= current_pos:
                break
            while buffer and buffer[0].pos < key.pos - window:
                buffer.popleft()
            windowed = [r for r in buffer if abs(r.pos - key.pos) <= window]
            row = decide_row(key, windowed, min_surveyed_an=min_surveyed_an)
            if row is not None:
                results[key] = row
            next_key_idx += 1

    for line in lines:
        if not line or line.startswith("#"):
            continue
        for rec in _parse_stream_line(line, field_names):
            buffer.append(rec)
            last_pos = rec.pos
        finalize_ready(last_pos)
        if keys_sorted:
            floor = keys_sorted[min(next_key_idx, len(keys_sorted) - 1)].pos - window
            while buffer and buffer[0].pos < floor:
                buffer.popleft()

    finalize_ready(None)
    return results


def _stream_resolve_chromosome(
    url: str,
    keys: Sequence[Key],
    field_names: dict[str, str],
    *,
    window: int,
    min_surveyed_an: int,
) -> dict[Key, Row]:
    with urllib.request.urlopen(url) as response:
        lines = (raw.decode("utf-8", errors="replace") for raw in response)
        return stream_resolve(
            keys, lines, field_names, window=window, min_surveyed_an=min_surveyed_an
        )


# --- Orchestration -------------------------------------------------------------


def _resolve_chromosome(
    chrom_keys: list[Key],
    regions: list[Region],
    *,
    sources: Sequence[str],
    url_template: str | None,
    host: str,
    stream: bool,
    window: int,
    min_surveyed_an: int,
    stats: BuildStats,
) -> list[Row]:
    """Try each requested source in order; a key resolved by an earlier source
    is not retried against a later one, which is what makes `--source`
    repeatable in one run -- e.g. exomes first, genomes filling the gaps."""
    unresolved = list(chrom_keys)
    resolved: dict[Key, Row] = {}
    chrom = chrom_keys[0].chrom

    for source in sources:
        if not unresolved:
            break
        field_names = FIELD_NAMES[source]

        if stream:
            url = _source_url(url_template, host, source, chrom)
            found = _stream_resolve_chromosome(
                url,
                unresolved,
                field_names,
                window=window,
                min_surveyed_an=min_surveyed_an,
            )
        else:
            records, bytes_read = _fetch_chromosome_records(
                url_template, host, source, chrom, regions
            )
            stats.bytes_read += bytes_read
            records_sorted = sorted(records, key=lambda r: r.pos)
            positions = [r.pos for r in records_sorted]
            found = {}
            for key in unresolved:
                windowed = _records_within_window(
                    records_sorted, positions, key.pos, window
                )
                row = decide_row(key, windowed, min_surveyed_an=min_surveyed_an)
                if row is not None:
                    found[key] = row

        resolved.update(found)
        unresolved = [k for k in unresolved if k not in resolved]

    for row in resolved.values():
        if row.af == 0.0:
            stats.surveyed_absent += 1
        else:
            stats.exact_matches += 1
        if row.groups:
            stats.rows_with_groups += 1
    stats.no_row += len(unresolved)

    return list(resolved.values())


def _format_groups(groups: dict[str, GroupFrequency]) -> str:
    if not groups:
        return "."
    return "|".join(
        f"{name}:{freq.af}:{freq.an}" for name, freq in sorted(groups.items())
    )


def _write_part(path: Path, rows: list[Row]) -> None:
    rows_sorted = sorted(rows, key=lambda r: r.pos)
    lines = [
        "\t".join(
            [
                row.chrom,
                str(row.pos),
                row.ref,
                row.alt,
                str(row.af),
                str(row.an),
                "." if row.nhomalt is None else str(row.nhomalt),
                _format_groups(row.groups),
            ]
        )
        for row in rows_sorted
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def _read_part(path: Path) -> list[Row]:
    """Read a chromosome part file. A 7-field (v1) line is the expected
    resume case: `.parts/` from an earlier run is reused unless `--force`,
    so mixed-shape parts are normal. They come back with `groups={}`."""
    rows = []
    for line in path.read_text().splitlines():
        if not line:
            continue
        fields = line.split("\t")
        chrom, pos, ref, alt, af, an, nhomalt = fields[:7]
        groups = _parse_groups(fields[7]) if len(fields) > 7 else {}
        rows.append(
            Row(
                chrom,
                int(pos),
                ref,
                alt,
                af=float(af),
                an=int(an),
                nhomalt=None if nhomalt == "." else int(nhomalt),
                groups=groups,
            )
        )
    return rows


def _finalize_table(
    out_path: Path,
    parts_dir: Path,
    *,
    sources: Sequence[str],
    clinvar_path: Path,
    min_surveyed_an: int,
    window: int,
) -> None:
    """Concatenate every chromosome's part file, bgzip, tabix, rename into place.

    Same partial-then-rename discipline as `fetch_reference_data.download()`:
    a truncated table at the real path would be silently reused forever by
    `clinvar.annotate`'s `.exists()` check.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_files = sorted(
        parts_dir.glob("chr*.part"),
        key=lambda p: _chrom_sort_key(p.stem.removeprefix("chr")),
    )

    clinvar_mtime = date.fromtimestamp(clinvar_path.stat().st_mtime).isoformat()
    source_label = " + ".join(SOURCE_LABELS[s] for s in sources)
    header = [
        "##gnomad_af_table_version=2",
        f"##source={source_label}",
        f"##clinvar_vcf={clinvar_path.name}",
        f"##clinvar_last_modified={clinvar_mtime}",
        f"##built={date.today().isoformat()}",
        f"##min_surveyed_an={min_surveyed_an}",
        f"##window_bp={window}",
        f"##continental_groups={','.join(CONTINENTAL_GROUPS)}",
        f"##min_group_an={MIN_GROUP_AN}",
        "#chrom\tpos\tref\talt\taf\tan\tnhomalt\taf_groups",
    ]

    plain = out_path.parent / f"{out_path.stem}.tmp"
    with plain.open("w") as fh:
        fh.write("\n".join(header) + "\n")
        for part in part_files:
            text = part.read_text()
            if text:
                fh.write(text if text.endswith("\n") else text + "\n")

    compressed_tmp = plain.with_name(plain.name + ".gz")
    try:
        pysam.tabix_compress(str(plain), str(compressed_tmp), force=True)
        pysam.tabix_index(
            str(compressed_tmp),
            seq_col=0,
            start_col=1,
            end_col=1,
            meta_char="#",
            force=True,
        )
    finally:
        plain.unlink(missing_ok=True)

    # Rename only after the index built successfully, so an interrupted or
    # broken build never reaches the path `clinvar.annotate` treats as cached.
    compressed_tmp.replace(out_path)
    Path(str(compressed_tmp) + ".tbi").replace(Path(str(out_path) + ".tbi"))


def build(
    *,
    clinvar_path: Path,
    out_path: Path,
    sources: Sequence[str] = ("exomes",),
    url_template: str | None = None,
    host: str = "gcs",
    chromosomes: Sequence[str] | None = None,
    merge_gap: int = DEFAULT_MERGE_GAP,
    window: int = DEFAULT_WINDOW,
    min_stars: int = 0,
    stream: bool = False,
    force: bool = False,
    min_surveyed_an: int = MIN_SURVEYED_AN,
) -> BuildStats:
    """Build (or resume) the gnomAD AF table. See the module docstring."""
    start = time.monotonic()
    keys = collect_pathogenic_keys(clinvar_path, min_stars=min_stars)
    by_chrom: dict[str, list[Key]] = defaultdict(list)
    for key in keys:
        by_chrom[key.chrom].append(key)

    target_chroms = (
        sorted(by_chrom, key=_chrom_sort_key)
        if chromosomes is None
        else [c for c in chromosomes if c in by_chrom]
    )
    logger.info(
        "%d pathogenic keys collected, %d chromosomes targeted this run",
        len(keys),
        len(target_chroms),
    )

    parts_dir = out_path.parent / f"{out_path.stem}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    stats = BuildStats(keys_targeted=sum(len(by_chrom[c]) for c in target_chroms))

    for chrom in target_chroms:
        part_path = parts_dir / f"chr{chrom}.part"
        if part_path.exists() and not force:
            logger.info("chr%s part already present, skipping (resume)", chrom)
            continue

        chrom_keys = by_chrom[chrom]
        regions = merge_regions(chrom_keys, window=window, merge_gap=merge_gap)
        span = sum(r.span for r in regions)
        # Log region count and span before fetching a single byte -- this is
        # the number the "measure chr21 first" rule exists to surface.
        logger.info(
            "chr%s: %d keys -> %d regions, %d bp total span",
            chrom,
            len(chrom_keys),
            len(regions),
            span,
        )
        stats.regions += len(regions)
        stats.span += span

        rows = _resolve_chromosome(
            chrom_keys,
            regions,
            sources=sources,
            url_template=url_template,
            host=host,
            stream=stream,
            window=window,
            min_surveyed_an=min_surveyed_an,
            stats=stats,
        )
        _write_part(part_path, rows)
        logger.info(
            "chr%s: %d rows written (%d bytes fetched so far)",
            chrom,
            len(rows),
            stats.bytes_read,
        )

    _finalize_table(
        out_path,
        parts_dir,
        sources=sources,
        clinvar_path=clinvar_path,
        min_surveyed_an=min_surveyed_an,
        window=window,
    )

    elapsed = time.monotonic() - start
    # Aggregate counts about a public reference database, never an individual
    # variant -- see CLAUDE.md's #52 rule and the module docstring's privacy
    # section.
    logger.info(
        "Build complete: %d keys targeted, %d exact matches, %d surveyed-absent, "
        "%d with no row, %d with continental groups, %d regions, %d bp span, "
        "%d bytes, %.1fs -> %s",
        stats.keys_targeted,
        stats.exact_matches,
        stats.surveyed_absent,
        stats.no_row,
        stats.rows_with_groups,
        stats.regions,
        stats.span,
        stats.bytes_read,
        elapsed,
        out_path,
    )
    return stats


def probe(
    url_template: str | None, host: str, source: str, chrom: str = PROBE_CHROM
) -> int:
    """Fetch one small region and report elapsed time and bytes, then stop.

    This is the reachability check the module docstring's "measure chr21
    first" rule assumes was already possible -- run this before committing to
    an hours-long build.
    """
    url = _source_url(url_template, host, source, chrom)
    start = time.monotonic()
    try:
        with pysam.VariantFile(url) as vf:
            contig = _resolve_contig(vf, chrom)
            if contig is None:
                raise RuntimeError(f"chromosome {chrom} not found in {url}")
            count = 0
            total_bytes = 0
            for rec in vf.fetch(contig, PROBE_START, PROBE_START + PROBE_WINDOW):
                count += 1
                total_bytes += len(str(rec))
    except Exception as exc:  # noqa: BLE001 - report and point at the fallbacks
        elapsed = time.monotonic() - start
        logger.error(
            "Probe failed after %.1fs: %s: %s. Fall back to --stream, or "
            "--url-template pointed at gnomAD files already downloaded locally.",
            elapsed,
            type(exc).__name__,
            exc,
        )
        return 1

    elapsed = time.monotonic() - start
    logger.info(
        "Probe OK: %d records, ~%d bytes, %.2fs against %s",
        count,
        total_bytes,
        elapsed,
        url,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--clinvar", type=Path, default=None, help="Default: settings.clinvar_vcf"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Default: settings.gnomad_af_table"
    )
    parser.add_argument(
        "--source",
        dest="sources",
        action="append",
        choices=["exomes", "genomes", "joint"],
        help="Repeatable. Tried in the order given; a key resolved by one is not "
        "retried against the next. Default: exomes.",
    )
    parser.add_argument("--host", choices=["gcs", "s3"], default="gcs")
    parser.add_argument(
        "--url-template",
        default=None,
        help="Override the source URL. Must be formattable with {source} and "
        "{chrom}. Point this at local files for testing -- never at a real "
        "mirror inside a test.",
    )
    parser.add_argument(
        "--chromosomes",
        default=None,
        help="Comma-separated (e.g. '21' or '21,22'). Default: every chromosome "
        "ClinVar's pathogenic set touches. MEASURE 21 FIRST before a full run.",
    )
    parser.add_argument("--merge-gap", type=int, default=DEFAULT_MERGE_GAP)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument(
        "--min-stars",
        type=int,
        default=0,
        help="0 (default) bakes in every P/LP record regardless of review status, "
        "matching the runtime's own default threshold as a flag rather than a "
        "baked-in cutoff. --min-stars 2 is a ~3.5x cheaper build for someone who "
        "will never lower the runtime threshold below that.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Bounded fallback: sequential download-and-discard instead of "
        "region-merged ranged reads. Slower if merging works, a guaranteed "
        "ceiling if it does not.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refetch chromosomes whose part file already exists.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Fetch one small region and exit. Run this before anything else.",
    )
    args = parser.parse_args()

    sources = tuple(args.sources) if args.sources else ("exomes",)
    chromosomes = (
        tuple(c.strip() for c in args.chromosomes.split(","))
        if args.chromosomes
        else None
    )

    if args.probe:
        probe_chrom = chromosomes[0] if chromosomes else PROBE_CHROM
        return probe(args.url_template, args.host, sources[0], chrom=probe_chrom)

    clinvar_path = require_file(
        args.clinvar or settings.clinvar_vcf,
        "ClinVar VCF",
        "Run `.\\scripts\\run.ps1 -Fetch clinvar` (Windows) or "
        "`scripts/fetch_reference_data.py --what clinvar` (container) first.",
    )
    out_path = args.out or settings.gnomad_af_table

    build(
        clinvar_path=clinvar_path,
        out_path=out_path,
        sources=sources,
        url_template=args.url_template,
        host=args.host,
        chromosomes=chromosomes,
        merge_gap=args.merge_gap,
        window=args.window,
        min_stars=args.min_stars,
        stream=args.stream,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

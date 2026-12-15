"""Local gnomAD allele-frequency lookup, restricted to ClinVar's pathogenic set.

`clinvar._population_af` reads three legacy ClinVar fields (`AF_EXAC`,
`AF_TGP`, `AF_ESP`) that are silent for 93.9% of pathogenic/likely-pathogenic
records (issue #4). This module reads a fourth, much better source: a small
local table of gnomAD v4.1 exomes frequencies, built offline by
`scripts/build_gnomad_af.py` and restricted to the positions ClinVar can ever
ask about.

The table is optional. Nothing here downloads or fetches anything remote —
that would leak the sample's own pathogenic loci to a third party (see
CLAUDE.md, "Live remote lookup" and specs/bd522de1_gnomad-frequency-lookup_v2.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import pysam

from .vcfio import info_get

# Used when a table has no `##source=` provenance line. Real tables built by
# `scripts/build_gnomad_af.py` always carry one; this only covers a
# hand-built or truncated file.
DEFAULT_LABEL = "local gnomAD table"


@dataclass(frozen=True)
class GroupFrequency:
    """One ancestry group's allele frequency for a single variant.

    `af` of 0.0 is a real value: this group was surveyed and the alt allele
    was never seen. Never test it for truthiness.
    """

    af: float  # 0.0 is a real value: surveyed in this group, never seen.
    an: int  # Chromosomes surveyed in this group.


def _parse_groups(raw: str) -> dict[str, GroupFrequency]:
    """Parse column 8 of the AF table into per-group frequencies.

    `"."` or `""` is "no continental data". A malformed triple is skipped,
    not raised — a truncated or hand-edited table must degrade to "no
    continental data", never crash the clinical stage. Columns 1-7 are
    parsed by the caller before this runs, so a bad column 8 cannot lose
    them.
    """
    if not raw or raw == ".":
        return {}
    groups: dict[str, GroupFrequency] = {}
    for triple in raw.split("|"):
        parts = triple.split(":")
        if len(parts) != 3:
            continue
        name, af_s, an_s = parts
        if not name:
            continue
        try:
            groups[name] = GroupFrequency(af=float(af_s), an=int(an_s))
        except ValueError:
            continue
    return groups


@dataclass(frozen=True)
class PopulationFrequency:
    af: float
    """AF_grpmax if the table recorded one, else AF. 0.0 is a real value: it
    means gnomAD surveyed this position and never saw the alt allele — not
    that gnomAD has nothing to say. Never test this field for truthiness."""
    an: int
    """Allele number backing `af` — how many chromosomes were surveyed."""
    nhomalt: int | None
    """Homozygotes gnomAD actually observed. None when the table did not
    record one (written as '.'), which is a different thing from 0."""
    label: str
    """Where this number came from, e.g. 'gnomAD v4.1 exomes'."""
    groups: dict[str, GroupFrequency] = field(default_factory=dict)
    """Per-ancestry-group frequencies from column 8, when the table has
    them. Empty for every row of a v1 (seven-column) table, and for any
    v2 row that recorded nothing continental. The dict makes this
    dataclass unhashable in practice — nothing hashes it today; do not
    start."""


class GnomadAF:
    """Reads a bgzipped, tabix-indexed TSV of gnomAD frequencies.

    See `specs/bd522de1_gnomad-frequency-lookup_v2.md`, "Table format", for the
    on-disk layout this reads.
    """

    def __init__(self, path: Path) -> None:
        self._tabix = pysam.TabixFile(str(path))
        self._label = _read_label(self._tabix.header)

    def lookup(
        self, chrom: str, pos: int, ref: str, alt: str
    ) -> PopulationFrequency | None:
        """Return the row matching this exact variant, or None if there isn't one.

        `None` means "gnomAD has nothing to say here" — a genuinely different
        thing from an `af == 0.0` row, which means gnomAD looked and saw
        nothing. Do not conflate the two by testing `af` for truthiness.
        """
        # Imported lazily: `clinvar` imports `GnomadAF` at module scope, so a
        # top-level import here would be circular. `_canonical_chrom` has no
        # dependency on the rest of `clinvar`, so this is safe and reuses the
        # one implementation rather than duplicating it (per the plan).
        from .clinvar import _canonical_chrom

        canonical = _canonical_chrom(chrom)
        if canonical not in self._tabix.contigs:
            return None
        for line in self._tabix.fetch(canonical, pos - 1, pos):
            fields = line.split("\t")
            if len(fields) < 7:
                continue
            row_pos, row_ref, row_alt, af, an, nhomalt = fields[1:7]
            if int(row_pos) != pos or row_ref != ref or row_alt != alt:
                continue
            groups = _parse_groups(fields[7]) if len(fields) > 7 else {}
            return PopulationFrequency(
                af=float(af),
                an=int(an),
                nhomalt=None if nhomalt == "." else int(nhomalt),
                label=self._label,
                groups=groups,
            )
        return None

    def close(self) -> None:
        self._tabix.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _read_label(header_lines) -> str:
    """Pull the table's own `##source=` line rather than hardcoding a version.

    The runtime must never assume which gnomAD release or subset the table
    holds — the table says what it is, so a table built with `--source
    genomes` or a future release labels itself correctly with no code change.
    """
    for raw in header_lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        if line.startswith("##source="):
            return line[len("##source=") :].strip()
    return DEFAULT_LABEL


# gnomAD v3.1 mitochondrial sites: one canonical release, no local build step,
# so the label is a constant rather than a `##source=` sniff.
MT_LABEL = "gnomAD v3.1 mtDNA"

# Contig names a mitochondrial sites VCF might use. Tried in this order
# against the file's header; the first hit is stored and used for every fetch.
_MT_CONTIG_CANDIDATES = ("chrM", "MT", "M", "chrMT")


@dataclass(frozen=True)
class MitochondrialFrequency:
    af_hom: float
    """Homoplasmic allele frequency. 0.0 is a real value: it means gnomAD
    surveyed this position and never saw a homoplasmic carrier — not that
    gnomAD has nothing to say. Never test this field for truthiness."""
    ac_hom: int
    """People carrying the allele homoplasmic. 0 is "looked and never saw it"."""
    an: int
    """People with a call at this position — the survey size. MT is
    single-copy, so this is people, not chromosomes."""
    label: str
    """Always `MT_LABEL`. Unlike `GnomadAF` this file has one canonical
    release and no local build step, so the label is a constant."""


class GnomadMT:
    """Reads the gnomAD v3.1 mitochondrial sites VCF by position/ref/alt.

    The file is chrM only and the caller has already established the record
    is mitochondrial, so `lookup` takes no chrom. A missing row is not
    "never observed": gnomAD excludes artefact-prone homopolymer regions
    from the MT release (roughly m.302-315, m.513-525, m.3105-3109), so
    absence must behave exactly like no source at all.

    The source label is a constant (`MT_LABEL`) rather than a `##source=`
    sniff, because this file has one canonical release and no local build
    step.
    """

    def __init__(self, path: Path) -> None:
        self._vcf = pysam.VariantFile(str(path))
        self._contig = next(
            (
                name
                for name in _MT_CONTIG_CANDIDATES
                if name in self._vcf.header.contigs
            ),
            None,
        )

    def lookup(self, pos: int, ref: str, alt: str) -> MitochondrialFrequency | None:
        """Return the homoplasmic frequency for this exact variant, or None.

        `None` means "gnomAD has nothing to say here" — a genuinely different
        thing from an `af_hom == 0.0` row, which means gnomAD looked and saw
        no homoplasmic carrier. Do not conflate the two by testing `af_hom`
        for truthiness. A missing row is also not evidence of rarity: the
        MT release simply does not survey some artefact-prone stretches.
        """
        if self._contig is None:
            return None
        for rec in self._vcf.fetch(self._contig, pos - 1, pos):
            if rec.pos != pos or rec.ref != ref or rec.alts is None:
                continue
            if alt not in rec.alts:
                continue
            alt_index = rec.alts.index(alt)
            an = _as_int(info_get(rec, "AN"))
            if an is None or an == 0:
                # Nothing to report a survey size from; keep scanning.
                continue
            af_hom = _per_allele(info_get(rec, "AF_hom"), alt_index)
            ac_hom = _per_allele(info_get(rec, "AC_hom"), alt_index)
            if af_hom is None or ac_hom is None:
                continue
            return MitochondrialFrequency(
                af_hom=float(af_hom),
                ac_hom=int(ac_hom),
                an=an,
                label=MT_LABEL,
            )
        return None

    def close(self) -> None:
        self._vcf.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _per_allele(value, alt_index: int):
    """Pick the value for one alt from a Number=A INFO field.

    pysam returns a tuple for Number=A even when there is one alt; a
    Number=1 field (or a header that forgot Number=A) arrives as a scalar.
    Take the matched alt's index, never blindly `[0]`, so a multi-allelic
    row reports the queried allele.
    """
    if value is None:
        return None
    if isinstance(value, tuple):
        if alt_index >= len(value):
            return None
        return value[alt_index]
    return value if alt_index == 0 else None


def _as_int(value) -> int | None:
    """Coerce a Number=1 INFO value to int, unpacking a one-element tuple."""
    if value is None:
        return None
    if isinstance(value, tuple):
        value = value[0] if value else None
        if value is None:
            return None
    return int(value)

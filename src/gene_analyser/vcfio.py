"""Small helpers for reading VCF records defensively.

pysam raises `ValueError('Invalid header')` when asked for an INFO key the VCF
header does not declare, rather than returning a default. Optional fields are
genuinely absent in normal operation — a measured array VCF has no DR2, a
ClinVar record has no IMP — so every optional read goes through here.
"""

from __future__ import annotations

import pysam


def info_get(rec: pysam.VariantRecord, key: str, default=None):
    """Read an INFO field, returning `default` when the header omits the key."""
    if key not in rec.header.info:
        return default
    value = rec.info.get(key, default)
    return default if value is None else value


def info_str(rec: pysam.VariantRecord, key: str) -> str | None:
    """Read an INFO field as a string, joining multi-valued fields with commas."""
    value = info_get(rec, key)
    if value is None:
        return None
    if isinstance(value, tuple):
        return ",".join(str(v) for v in value) if value else None
    return str(value)


def info_float(rec: pysam.VariantRecord, key: str) -> float | None:
    """Read a possibly per-allele numeric INFO field as a single float."""
    value = info_get(rec, key)
    if isinstance(value, tuple):
        value = value[0] if value else None
    return float(value) if value is not None else None

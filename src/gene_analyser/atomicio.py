"""Write a file so a reader never sees it half-written.

Writing straight to the final path means an interrupted stage leaves a
truncated file where a complete one should be. The next run reads it, fails to
parse it, and discards it -- which for `prs.json` throws away every score
accumulated by previous runs (#66). The same trap already bit the VCF side
(#39/#63), where `impute._concat` fixed it by landing under a partial name and
renaming.

A rename within one directory is atomic: a reader sees the whole old file or
the whole new one. The temp file must therefore sit *beside* the destination,
not in the system temp directory -- crossing a filesystem turns the rename
into a copy, and `ingest` already hit exactly that as an `OSError: Invalid
cross-device link`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel


def write_text(path: Path, text: str) -> Path:
    """Write `text` to `path` atomically, returning `path`.

    `encoding="utf-8"` is explicit because the default is the locale encoding,
    which on Windows is cp1252 and would mangle any non-ASCII gene or condition
    name that pydantic emits verbatim.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        # Guards a machine crash, not just a killed process: without it the
        # bytes may still be in the page cache when the rename lands. These
        # files are kilobytes, so the cost is irrelevant. The containing
        # directory is deliberately not fsynced -- that needs a directory file
        # descriptor, which Windows does not provide.
        os.fsync(fh.fileno())
    # `Path.replace` (os.replace), not `Path.rename`: replace overwrites an
    # existing destination atomically on both POSIX and Windows.
    partial.replace(path)
    return path


def write_models(path: Path, items: Sequence[BaseModel]) -> Path:
    """Write a list of pydantic models as an indented JSON array, atomically."""
    return write_text(
        path, json.dumps([item.model_dump(mode="json") for item in items], indent=2)
    )


def write_model(path: Path, item: BaseModel) -> Path:
    """Write a single pydantic model as indented JSON, atomically."""
    return write_text(path, item.model_dump_json(indent=2))

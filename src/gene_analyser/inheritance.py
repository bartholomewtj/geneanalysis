"""Mode of inheritance resolution from ClinGen curations and bundled overrides.

Provides mode of inheritance (autosomal dominant, autosomal recessive, X-linked,
mitochondrial, mixed, or unknown) for gene symbols.

Sources:
1. Bundled overrides in inheritance_overrides.yaml (win over ClinGen).
2. ClinGen's gene-disease validity curations CSV (downloadable from
   https://search.clinicalgenome.org/kb/gene-validity/download).

A missing or unparseable ClinGen table yields 'unknown' for every gene and
never raises — an absent reference file must not produce incorrect results,
only absent ones.

'unknown' is deliberately conservative: it produces today's loud
confirm-plus-family recommendation pair, not a quiet carrier card.
"""

from __future__ import annotations

import csv
import functools
import logging
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import carrier
from .config import settings

logger = logging.getLogger(__name__)

MODES: tuple[str, ...] = ("AD", "AR", "XL", "MT", "SD")

PLAIN: dict[str, str] = {
    "AD": "autosomal dominant",
    "AR": "autosomal recessive",
    "XL": "X-linked",
    "MT": "mitochondrial",
    "mixed": "more than one inheritance mode reported",
    "unknown": "not recorded",
}


class Inheritance(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: Literal["AD", "AR", "XL", "MT", "mixed", "unknown"] = "unknown"
    source: str = ""
    modes: tuple[str, ...] = ()
    classifications: tuple[str, ...] = ()

    @property
    def plain(self) -> str:
        return PLAIN[self.mode]


UNKNOWN = Inheritance()


class InheritanceOverrideError(ValueError):
    """inheritance_overrides.yaml failed schema validation."""


class OverrideGene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gene: str = Field(min_length=1)
    inheritance: Literal["AD", "AR", "XL", "MT"]
    citation: str = Field(min_length=1)


class OverrideFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    notes: str
    genes: list[OverrideGene]

    @model_validator(mode="after")
    def _check(self) -> OverrideFile:
        if not self.genes:
            raise ValueError("genes must not be empty")
        names = [g.gene for g in self.genes]
        if any(name != name.strip().upper() for name in names):
            raise ValueError("gene symbols must be uppercase")
        if len(names) != len(set(names)):
            raise ValueError("duplicate gene symbol")
        return self


OVERRIDES_PATH = Path(__file__).parent / "inheritance_overrides.yaml"


@functools.cache
def load_overrides(path: Path | None = None) -> OverrideFile:
    override_path = path or OVERRIDES_PATH
    try:
        data = yaml.safe_load(override_path.read_text(encoding="utf-8"))
        return OverrideFile.model_validate(data)
    except Exception as exc:
        raise InheritanceOverrideError(f"{override_path.name}: {exc}") from exc


def _parse_clingen_csv(path: Path) -> dict[str, Inheritance]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Could not read ClinGen table at %s: %s", path, exc)
        return {}

    reader = csv.reader(text.splitlines())
    gene_idx = -1
    moi_idx = -1
    class_idx = -1

    rows_iter = iter(reader)
    for row in rows_iter:
        if not row:
            continue
        cleaned = [c.strip().upper() for c in row]
        if "GENE SYMBOL" in cleaned:
            for idx, cell in enumerate(cleaned):
                if cell == "GENE SYMBOL":
                    gene_idx = idx
                elif cell == "MOI":
                    moi_idx = idx
                elif cell == "CLASSIFICATION":
                    class_idx = idx
            break

    if gene_idx == -1 or moi_idx == -1 or class_idx == -1:
        logger.warning("ClinGen table at %s missing required header columns", path)
        return {}

    max_idx = max(gene_idx, moi_idx, class_idx)
    skipped_short_rows = 0

    gene_mois: dict[str, set[str]] = {}
    gene_classes: dict[str, set[str]] = {}

    for row in rows_iter:
        if not row or not row[0].strip() or row[0].strip().startswith("+"):
            continue
        if len(row) <= max_idx:
            skipped_short_rows += 1
            continue

        symbol = row[gene_idx].strip().upper()
        if not symbol:
            continue

        raw_moi = row[moi_idx].strip()
        classification = row[class_idx].strip()

        code = raw_moi[:2].upper()
        if code in MODES:
            gene_mois.setdefault(symbol, set()).add(code)
            if classification:
                gene_classes.setdefault(symbol, set()).add(classification)
        else:
            gene_mois.setdefault(symbol, set())

    if skipped_short_rows > 0:
        logger.debug(
            "Skipped %d short rows in ClinGen table at %s",
            skipped_short_rows,
            path,
        )

    single_modes: dict[str, Literal["AD", "AR", "XL", "MT"]] = {
        "AD": "AD",
        "AR": "AR",
        "XL": "XL",
        "MT": "MT",
    }
    result: dict[str, Inheritance] = {}
    for symbol, codes in gene_mois.items():
        mode: Literal["AD", "AR", "XL", "MT", "mixed", "unknown"]
        if len(codes) == 1 and "SD" not in codes:
            raw_mode = next(iter(codes))
            mode = single_modes.get(raw_mode, "unknown")
        elif "SD" in codes or len(codes) >= 2:
            mode = "mixed"
        else:
            mode = "unknown"

        if mode != "unknown":
            classes = tuple(sorted(gene_classes.get(symbol, set())))
            class_str = f" ({', '.join(classes)})" if classes else ""
            source = f"ClinGen gene-disease validity{class_str}"
            result[symbol] = Inheritance(
                mode=mode,
                source=source,
                modes=tuple(sorted(codes)),
                classifications=classes,
            )
        else:
            result[symbol] = UNKNOWN

    return result


@functools.lru_cache(maxsize=16)
def _load_cached(path_str: str, mtime_ns: int, size: int) -> dict[str, Inheritance]:
    return _parse_clingen_csv(Path(path_str))


def load(path: Path | None = None) -> dict[str, Inheritance]:
    """Parse the ClinGen CSV into gene symbol -> Inheritance. Cached."""
    target = path if path is not None else settings.clingen_table
    if not target.exists():
        return {}
    try:
        st = target.stat()
        return _load_cached(str(target.resolve()), st.st_mtime_ns, st.st_size)
    except OSError as exc:
        logger.warning("Could not stat ClinGen table at %s: %s", target, exc)
        return {}


def _clear_caches() -> None:
    """Clear caches for tests."""
    load_overrides.cache_clear()
    _load_cached.cache_clear()


def _lookup_symbol(
    sym: str,
    override_genes: dict[str, OverrideGene],
    override_version: str,
    table_genes: dict[str, Inheritance],
) -> Inheritance | None:
    if sym in override_genes:
        entry = override_genes[sym]
        return Inheritance(
            mode=entry.inheritance,
            source=f"gene-analyser inheritance_overrides.yaml ({override_version}): {entry.citation}",
            modes=(entry.inheritance,),
            classifications=(),
        )
    if sym in table_genes and table_genes[sym].mode != "unknown":
        return table_genes[sym]
    return None


def lookup(
    gene: str | None,
    table: Path | None = None,
    *,
    overrides: Path | None = None,
) -> Inheritance:
    """Mode for a gene symbol. Overrides win; missing table -> UNKNOWN."""
    if not gene or not gene.strip():
        return UNKNOWN

    symbol = gene.strip().upper()

    try:
        override_data = load_overrides(overrides)
        override_genes = {g.gene: g for g in override_data.genes}
        override_version = override_data.version
    except Exception:
        override_genes = {}
        override_version = ""

    table_path = table if table is not None else settings.clingen_table
    table_genes = load(table_path) if (table_path and table_path.exists()) else {}

    # 1. Try symbol directly
    res = _lookup_symbol(symbol, override_genes, override_version, table_genes)
    if res is not None:
        return res

    # 2. Canonicalise through carrier.alias_lookup()
    panel = None
    canonical = None
    try:
        panel = carrier.load_panel()
        alias_map = carrier.alias_lookup(panel)
        canonical = alias_map.get(symbol)
    except Exception:
        pass

    if canonical and canonical != symbol:
        res = _lookup_symbol(canonical, override_genes, override_version, table_genes)
        if res is not None:
            return res

    # 3. Try every alias of that canonical symbol (or of symbol if symbol was canonical)
    target_canonical = canonical or symbol
    aliases: list[str] = []
    if panel is not None:
        for g in panel.genes:
            if g.gene == target_canonical:
                aliases = list(g.aliases)
                break

    for alias in aliases:
        if alias != symbol:
            res = _lookup_symbol(alias, override_genes, override_version, table_genes)
            if res is not None:
                return res

    return UNKNOWN

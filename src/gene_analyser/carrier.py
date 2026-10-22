"""Coverage of the carrier genes in `carrier_panel.yaml`.

Answers one question per gene: of the pathogenic ClinVar sites in it, how many
did this run read directly, how many only by imputation, and how many not at
all. It reports nothing about the person -- `clinvar.annotate` does that -- and
it never produces a recommendation.

**pysam is imported lazily**, inside the functions that read a VCF, so report
rendering remains importable without pysam.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Iterable, Literal, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import CarrierCoverage, ClinicalFinding, SourceKind
from .source_words import fill, source_words


logger = logging.getLogger(__name__)


class CarrierPanelError(ValueError):
    """carrier_panel.yaml failed schema validation."""


class CarrierGene(BaseModel):
    """One gene in the curated carrier coverage panel.

    `aliases` carries symbols this gene used to be, or is also, known by
    (e.g. GBA for the current HGNC symbol GBA1). ClinVar records are matched
    against the canonical symbol or any alias and reported under the
    canonical symbol.
    """

    model_config = ConfigDict(extra="forbid")

    gene: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    condition: str = Field(min_length=1)
    inheritance: Literal["AR", "XL"]
    callable: bool
    note: str = Field(min_length=1)


class CarrierPanel(BaseModel):
    """Validated carrier coverage panel."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str
    notes: str
    genes: list[CarrierGene]

    @model_validator(mode="after")
    def _check(self) -> CarrierPanel:
        if not self.genes:
            raise ValueError("genes must not be empty")
        names = [gene.gene for gene in self.genes]
        if any(name != name.strip().upper() for name in names):
            raise ValueError("gene symbols must be uppercase")
        if len(names) != len(set(names)):
            raise ValueError("duplicate gene symbol")
        # Canonical symbols and aliases share one namespace: a ClinVar
        # GENEINFO symbol must never map ambiguously to two coverage rows.
        namespace: dict[str, str] = {}
        for gene in self.genes:
            namespace[gene.gene] = gene.gene
        for gene in self.genes:
            seen_aliases: set[str] = set()
            for alias in gene.aliases:
                if not alias or alias != alias.strip().upper():
                    raise ValueError(
                        f"gene {gene.gene}: alias {alias!r} must be a non-empty uppercase symbol"
                    )
                if alias == gene.gene:
                    raise ValueError(
                        f"gene {gene.gene}: alias {alias!r} duplicates its own symbol"
                    )
                if alias in seen_aliases:
                    raise ValueError(
                        f"gene {gene.gene}: duplicate alias {alias!r}"
                    )
                seen_aliases.add(alias)
                owner = namespace.get(alias)
                if owner is not None:
                    raise ValueError(
                        f"alias {alias!r} duplicates the symbol of gene {owner!r}"
                    )
                namespace[alias] = gene.gene
        return self


PANEL_PATH = Path(__file__).parent / "carrier_panel.yaml"


@functools.cache
def load_panel(path: Path | None = None) -> CarrierPanel:
    """Parse and validate the bundled panel, raising CarrierPanelError."""
    panel_path = path or PANEL_PATH
    try:
        data = yaml.safe_load(panel_path.read_text(encoding="utf-8"))
        return CarrierPanel.model_validate(data)
    except Exception as exc:
        raise CarrierPanelError(f"{panel_path.name}: {exc}") from exc


def alias_lookup(panel: CarrierPanel | None = None) -> dict[str, str]:
    """Map every panel symbol (canonical or alias) to its canonical symbol."""
    selected = panel if panel is not None else load_panel()
    lookup: dict[str, str] = {}
    for gene in selected.genes:
        lookup[gene.gene] = gene.gene
        for alias in gene.aliases:
            lookup[alias] = gene.gene
    return lookup


def pathogenic_sites(
    clinvar_vcf: Path,
    genes: set[str],
    min_stars: int,
    alias_map: dict[str, str] | None = None,
) -> dict[str, set[tuple[str, int]]]:
    """Return distinct pathogenic ClinVar positions for each requested gene.

    `alias_map` maps every callable symbol a ClinVar GENEINFO field might
    carry (a canonical panel symbol or one of its aliases) back to the
    canonical panel symbol, so a renamed gene still matches its records and
    reports under the panel's current symbol. Each ClinVar record contributes
    at most one position per canonical gene, even when the record names both
    an alias and the current symbol.

    A callable gene whose symbol and aliases match no ClinVar record at all
    is logged at WARNING: the usual cause is a gene rename the panel has not
    followed, and the failure mode otherwise is a silent zero-coverage row.
    """
    import pysam

    from . import clinvar
    from .vcfio import info_str

    lookup = dict(alias_map) if alias_map else {}
    watched = set(genes) | set(lookup)
    aliases_by_gene: dict[str, list[str]] = {}
    for symbol, canonical in lookup.items():
        if symbol != canonical:
            aliases_by_gene.setdefault(canonical, []).append(symbol)

    result = {gene: set() for gene in genes}
    raw_matches: set[str] = set()
    scanned = 0
    with pysam.VariantFile(str(clinvar_vcf)) as variant_file:
        for record in variant_file:
            scanned += 1
            symbols = set(
                clinvar.gene_symbols(info_str(record, "GENEINFO"))
            ) & watched
            if not symbols:
                continue
            # Raw GENEINFO presence, before any pathogenicity or review
            # filtering, is what proves the symbol still resolves; the
            # rename warning below must not depend on these filters.
            raw_matches.update(lookup.get(symbol, symbol) for symbol in symbols)
            if not clinvar.is_pathogenic(info_str(record, "CLNSIG")):
                continue
            stars = clinvar.review_status_to_stars(
                info_str(record, "CLNREVSTAT")
            )
            if stars < min_stars:
                continue
            position = (clinvar.canonical_chrom(record.chrom), record.pos)
            for gene in {lookup.get(symbol, symbol) for symbol in symbols}:
                result[gene].add(position)
    for gene in sorted(genes):
        if gene in raw_matches:
            continue
        alias_text = ", ".join(sorted(aliases_by_gene.get(gene, [])))
        logger.warning(
            "Carrier gene %s matched no ClinVar record by symbol%s; if the "
            "gene has been renamed, update carrier_panel.yaml.",
            gene,
            f" or its alias(es) {alias_text}" if alias_text else "",
        )
    logger.info(
        "Scanned %d ClinVar records for %d carrier genes: %d distinct sites.",
        scanned,
        len(genes),
        sum(len(sites) for sites in result.values()),
    )
    return result


def assayed_positions(vcf: Path) -> set[tuple[str, int]]:
    """Return canonical positions present in a measured VCF."""
    import pysam

    from .clinvar import canonical_chrom

    with pysam.VariantFile(str(vcf)) as variant_file:
        return {
            (canonical_chrom(record.chrom), record.pos)
            for record in variant_file
        }


def imputed_positions(vcf: Path, min_dr2: float) -> set[tuple[str, int]]:
    """Return imputed VCF positions that meet the clinical DR2 floor."""
    import pysam

    from .clinvar import canonical_chrom
    from .vcfio import info_float, info_get

    positions = set()
    with pysam.VariantFile(str(vcf)) as variant_file:
        for record in variant_file:
            is_imputed = bool(info_get(record, "IMP", False))
            dr2 = info_float(record, "DR2")
            if is_imputed and (dr2 is None or dr2 < min_dr2):
                continue
            positions.add((canonical_chrom(record.chrom), record.pos))
    return positions


def finding_counts(findings: Iterable[ClinicalFinding]) -> dict[str, int]:
    """Return reported, non-artifact finding counts per uppercased gene."""
    counts: dict[str, int] = {}
    for finding in findings:
        if finding.is_suspected_artifact or not finding.gene:
            continue
        gene = finding.gene.upper()
        counts[gene] = counts.get(gene, 0) + 1
    return counts


def with_finding_counts(
    rows: Sequence[CarrierCoverage],
    findings: Iterable[ClinicalFinding],
    panel: CarrierPanel | None = None,
) -> list[CarrierCoverage]:
    """Copy coverage rows with findings re-derived from the supplied findings.

    Finding genes are canonicalised through the panel's alias lookup, so a
    clinical finding still labelled GBA counts on the GBA1 row.
    """
    lookup = alias_lookup(panel)
    counts: dict[str, int] = {}
    for finding in findings:
        if finding.is_suspected_artifact or not finding.gene:
            continue
        gene = lookup.get(finding.gene.upper(), finding.gene.upper())
        counts[gene] = counts.get(gene, 0) + 1
    return [
        row.model_copy(update={"findings": counts.get(row.gene.upper(), 0)})
        for row in rows
    ]


def count_coverage(
    *,
    clinvar_vcf: Path,
    min_stars: int,
    min_dr2: float,
    genotyped: Path | None,
    imputed: Path | None,
    findings: Sequence[ClinicalFinding] = (),
    panel: CarrierPanel | None = None,
    source_kind: SourceKind | None = None,
) -> list[CarrierCoverage]:
    """Return one coverage row per panel gene, in panel order."""
    words = source_words(source_kind or SourceKind.ARRAY)
    selected_panel = panel or load_panel()
    callable_genes = {
        gene.gene for gene in selected_panel.genes if gene.callable
    }
    lookup = alias_lookup(selected_panel)
    callable_lookup = {
        symbol: canonical
        for symbol, canonical in lookup.items()
        if canonical in callable_genes
    }
    if clinvar_vcf.exists():
        sites = pathogenic_sites(
            clinvar_vcf, callable_genes, min_stars, alias_map=callable_lookup
        )
    else:
        sites = {gene: set() for gene in callable_genes}
    measured = assayed_positions(genotyped) if genotyped else set()
    inferred = imputed_positions(imputed, min_dr2) if imputed else set()
    counts: dict[str, int] = {}
    for finding in findings:
        if finding.is_suspected_artifact or not finding.gene:
            continue
        gene = lookup.get(finding.gene.upper(), finding.gene.upper())
        counts[gene] = counts.get(gene, 0) + 1
    rows = []
    for gene in selected_panel.genes:
        finding_count = counts.get(gene.gene, 0)
        if not gene.callable:
            rows.append(
                CarrierCoverage(
                    gene=gene.gene,
                    condition=gene.condition,
                    inheritance=gene.inheritance,
                    callable=False,
                    note=fill(gene.note, words),
                    findings=finding_count,
                )
            )
            continue
        site_set = sites[gene.gene]
        assayed = len(site_set & measured)
        imputed_count = len((site_set - measured) & inferred)
        rows.append(
            CarrierCoverage(
                gene=gene.gene,
                condition=gene.condition,
                inheritance=gene.inheritance,
                callable=True,
                note=fill(gene.note, words),
                sites_total=len(site_set),
                assayed=assayed,
                imputed=imputed_count,
                not_covered=len(site_set) - assayed - imputed_count,
                findings=finding_count,
            )
        )
    return rows

# geneanalysis (public) — map

Public distribution of the gene-analyser local pipeline.
Upstream is `Projects\geneanalysis` (`bartholomewtj/gene-analyser`).
GitHub `bartholomewtj/geneanalysis`. Not medical care.

## Go here for

| Task | Read |
|---|---|
| What it is, demo, how to run | `README.md` |
| Architecture, invariants, traps | `docs/architecture.md`, `docs/invariants.md`, `docs/traps.md` |
| Pipeline code | `src/gene_analyser/`; tests in `tests/` |

## Standing rules

- Never commit genomic data, raw exports, VCFs, or real sample results.
- Upstream changes land in `Projects\geneanalysis` first, then pull over here.

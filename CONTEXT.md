# geneanalysis — repo map

Local genetic analytics pipeline (`gene-analyser` CLI). GitHub `bartholomewtj/geneanalysis`. Not medical care.

## Go here for

| Task | Read |
|---|---|
| Overview, live demo, setup, usage | `README.md` |
| Architecture, domain invariants, traps | `docs/architecture.md`, `docs/invariants.md`, `docs/traps.md`, `docs/hazard-log.md` |
| Interactive maps and synthetic demo | `docs/index.html`, `docs/archify/`, `docs/demo/` |
| Pipeline code | `src/gene_analyser/` |
| Test suite and privacy guards | `tests/`, `scripts/hooks/pre-commit` |

## Standing rules

- Never commit personal genomic data, raw exports, VCFs, `profile.json`, or real sample results under `data/raw/` or `results/`.
- Keep the repo self-contained and public-safe (`tests/test_privacy_hygiene.py` enforces this in CI).

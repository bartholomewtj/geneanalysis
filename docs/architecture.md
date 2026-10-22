# Architecture

Moved out of CLAUDE.md on 2026-09-03; read when the task touches this area.

A seven-stage pipeline (six plus the optional `haplogroups` stage, #108). Each stage is a CLI command writing a predictable artifact
into `results/<sample>/`, so stages are independently runnable and resumable.
`cli.load_result` reassembles those artifacts into an `AnalysisResult` for the
report; a missing stage degrades to an empty section rather than failing.

```
raw export ──ingest──> genotyped.grch38.vcf.gz ──impute──> imputed.grch38.vcf.gz
                              │                                    │
                              ├── score / annotate / pharmaco / panel / haplogroups ──┤
                              │                                    │
                              └──> recommend ──> report.html + report.md
```

`recommend.py` is derived, not a stage: it has no artifact and no CLI command,
and runs inside `report.build_context` so both output formats see identical
recommendations. Adding a stage that persists them would let the two drift.

`lookup.py` (`gene-analyser lookup rs… --sample me`, #70) is a reader, not a
stage: it answers "what does my data say at this rsID" from the artifacts
above plus the on-disk ClinVar and catalogue, writes nothing and fetches
nothing. Provenance is one of four states — assayed / imputed with DR2 /
not observed / unknown position — and the last two are printed as answers,
never treated as reference. The imputed VCF's IDs are `chr:pos:ref:alt`, so
a position must come from the array VCF, the catalogue or PharmCAT's match
JSON before an imputed genotype can be found; keep that ordering if you add
a source. pysam is imported lazily like `results.py`, so the module imports
anywhere but the VCF reads run in the container on Windows.

**One orchestrator.** `cli.run` owns stage order, defaults and the
scoring/ancestry routing; both PowerShell runners delegate to it (#28).
`scripts/analyse.ps1` adds only the one thing the container cannot do — PharmCAT
on the host — and must not re-implement a stage; `scripts/run.ps1` is a generic
passthrough. A change to any default belongs in `cli.py` (`DEFAULT_SCORE_LIMIT`
and the `run` signature), and `tests/test_scripts.py` asserts `analyse.ps1`'s
`-Limit` still matches it.

Scoring maths, imputation and star-allele calling are **delegated**, not
reimplemented: `just-prs` (PGS Catalog, ancestry PCA, percentiles), Beagle 5.4,
PharmCAT. `prs.py`, `impute.py` and `pgx.py` are orchestration and translation
layers into the `models.py` types. Resist reimplementing any of it.

### Two genotype artifacts, and which stage wants which

`ingest` always produces `genotyped.grch38.vcf.gz` (measured calls only).
`impute` optionally adds `imputed.grch38.vcf.gz` — measured on the real genome:
2,901,917 retained sites after the DR2 ≥ 0.8 floor, 4.47× the array, not the
20–30× once claimed (archive #41). (The earlier ~2.47M / ~3.7× measurement predates the
#60 (archive) ancestry exemption, which keeps 33,294 sites the floor used to drop.)
Stages deliberately disagree about which to prefer:

| Stage | Prefers | Why |
|---|---|---|
| `score` | the raw vendor export, always (`cli.run` → `score --array`) | array data fed to `compute_prs_batch` loses LD-proxy recovery; a sequenced VCF has no raw export and is graded on the same two floors (#28, #292) |
| ancestry (inside `score`) | densest current VCF (`cli._ancestry_source`) | model-site coverage is what the 0.8 gate measures, and imputation is the only thing that lifts an array over it (archive #60, #83) |
| `pharmaco` | **measured** | star alleles are defined by specific observed positions |
| `annotate` | both, as separate tiers | imputed clinical calls are inherently weaker; imputed pass gated on `stale_imputed_reason(out, clinical=True)` and de-duped against all assayed positions; optionally consumes ClinGen gene-disease validity table to annotate mode of inheritance |
| `haplogroups` | **measured** MT from the GRCh38 VCF; Y from the raw GRCh37 export only | yhaplo's SNP table is GRCh37-only; MT (rCRS) is the same in both builds. Ancestry labels only, never clinical (#108) |

**#46 (archive) is fixed, and verified on real data (archive #83, 2026-08-11) — and moot for
array scoring since #28.** The regression it described — imputed match rates
collapsed to ~32%, every score below both floors — is gone, but nothing scores
an array from the imputed VCF anymore: `cli.run` always hands a vendor export
to the array scorer. just-prs 0.7.7's `compute_prs_batch` does emit
`weight_mass_coverage` and the fill counts; what used to keep a sequenced
genome silent was `measured_fraction` subtracting assumed-hom-ref under array
semantics (#292). The 48–100% match rates and 40–100% weight-mass
coverage from that run were the **array scorer's** figures, so the honest
causal chain for "8 of 16 scores now clear both floors where none did" is
**imputation → ancestry-model coverage over the 0.8 gate → matched
percentiles → the four otherwise-good scores the missing percentile had
withheld now reach the page**. The scores themselves were unchanged. The
original run's exact invocation is unrecoverable (the git history was
recreated for the #52 (archive) scrub, and `results/` must not be read), so
this attribution is derived from the code rather than re-measured. The pre-fix
numbers survive only in the gitignored `results/bart/prs.before-83.json`.

**`reportable_prs` has a third condition** that is easy to miss next to the two
documented floors: `percentile is not None`. It withheld four otherwise-good
scores until #86 (archive) landed, so a score could be fully trustworthy and never reach
the page. When the shown count is lower than the floors predict, check the
percentiles before re-deriving the coverage maths.

Two things that run did *not* fix, so this is not a clean bill of health:

- Genome-wide scores (1M+ variants) still reach only 40–59% weight-mass coverage
  and stay withheld. That is inherent to scoring a 650K chip against a
  million-variant model, not a bug — the curated scores are where this input
  can support an answer.
- ~~Percentiles are still unmatched (archive #86).~~ Fixed. `prs.apply_ancestry_percentiles`
  now re-derives each percentile against the sample's own superpopulation, so
  all 16 scores are matched and the report shows 8 rather than 4. Neither
  scorer can do this itself — `compute_prs_batch` and `compute_array_prs` take
  no ancestry argument — so it is a separate pass in `cli.score` after both the
  scores and the inference exist. A score absent from the reference
  distributions keeps its theoretical percentile and its empty `ancestry_used`,
  which is what still badges it "unmatched"; never fill that field from an
  inference that was not looked up.

**The cache does not invalidate itself.** `_cache_is_stale` only rejects a
chromosome whose sidecar records a *different* fingerprint, so a cache written
before sidecars existed is reused rather than rebuilt — a plain re-run after a
filtering change like #60 (archive) silently replays the old output. #83 (archive) needed
`impute --force` to get a genuine re-impute. Every chromosome now carries a
fingerprint sidecar, so this trap applies to caches predating 2026-08-11 only.
Clinical consumers gate on `models.FILTER_RULE_ID`: bump `FILTER_RULE_ID` when
`filter_by_dr2`'s retention rule changes (floor moves, exemption changes, new
drop reasons), because clinical consumers treat unstamped or differing-stamp
chromosomes as stale.

`score` routes a vendor export to `prs.score_array` **always** — whether
imputation ran, failed, or was never attempted. It scores the **raw vendor
file** through `compute_array_prs` with LD-proxy substitution and MAF filling.
That recovery is the whole reason the array path is viable — never route array
data to `score_vcf`/`compute_prs_batch` instead. Since #28 `cli.run` enforces
this rather than merely stating it: the VCF branch exists for genuine WGS/VCF
input only. Both scorers emit the coverage numbers `reportable_prs` grades on
(just-prs ≥ 0.7.7); a sequenced genome is shown or withheld on those floors,
not silenced for want of diagnostics (#292).

A merged ingest of two vendor files writes a denser raw-array export
(`<sample>.merged.txt`) that `score` reads through the array scorer, so
extra assayed sites can lift a withheld score onto the page. Both coverage
floors still apply unchanged. A score the merge covers worse — typically
because two chips together exceed the 800k-marker gate that turns LD-proxy
recovery off — is re-scored against the first file and the better-covered
finding is kept, whole. `--covered` still preranks on the catalogue's
`gsa_v3_coverage` column, so a model that *only* a merged chip could cover
may never be selected; there is no merged-chip coverage column to select
on. A sequenced (`wgs`) variant-only VCF is graded on both floors: absent
loci count as reference observations, so scores that clear are shown and
scores that fail are withheld with a reason. Exome and unlabelled VCF keep
the array reading of absence and usually fail the measured-fraction floor
visibly — that is intended. Do not route an array through the VCF scorer to
"use the merge", and do not lower the array floors to make WGS scores
reportable.


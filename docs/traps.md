# Traps

Moved out of CLAUDE.md on 2026-09-03; read when the task touches this area.

**The catalogue YAML is the source of truth, and nothing about it was true
until it was checked.** The generator was deleted in #61 because its seed had
drifted from the #54/#58/#60 hand-corrections; the per-entry curation record now
lives in `src/gene_analyser/catalogue/PROVENANCE.md`, which a test keeps in step
with the YAML. When the whole catalogue was verified in 2026-08-15 (#54, #48):
91 of 210 checkable coordinates named a different variant than the rsID, 21 of
23 cited ClinVar accessions pointed at an unrelated variant, and 31 entries had
REF/ALT that did not match the genome. Four rules came out of it:

- **Run `scripts/verify_catalogue_coords.py` after touching the catalogue.** It
  checks positions, alleles across *every* ClinVar record at a site, cited
  `VCV` accessions, and each entry's REF against the GRCh38 base in
  `resources/fasta/GRCh38/` — the reference covers all 225 rsID entries where
  ClinVar knows only 137, and takes about 40 seconds. A REF that is not the
  reference base fails the run (#63), and `ref_checked == 0` is a failed verify.
  `.\scripts\test.ps1 -Verify` mounts the FASTA directory and ClinVar
  automatically (exiting 1 if the host FASTA directory is missing).
  `--vcf results/<sample>/genotyped.grch38.vcf.gz` adds the chip's own ALTs.
- **A coordinate is not the thing to trust — the variant name is.** Correcting a
  position so it matches its rsID is wrong when the *rsID* is the error: it
  moves the entry away from the variant it names. CFTR G542X was catalogued
  under rs121909046 with G542X's real coordinate, and "fixing" the coordinate
  pointed it at an unrelated A>G. Check the name against ClinVar or VEP first.
- **REF is not the wild type.** For CFH Y402H, SLC24A5 A111T, PTPN22 R620W and
  six others the reference genome carries the named variant, so the ALT the
  entry counts is the *other* form. Genotype text must say which allele it is
  describing; the alleles stay in genome orientation, because `_align`'s
  hom-ref branch only matches when catalogue REF equals the reference base.
- **Composite keys are literal bases.** Rewriting a member onto the other strand
  orphans every key that named the old letters and the composite silently reads
  as "unresolved" for everyone. `tests/test_catalogue.py` now guards this and
  duplicate positions.

**`conform.py` is the highest-risk code.** Arrays do not record which strand was
assayed, so an unresolved strand flip does not error — it silently drops or
miscodes sites and yields a plausible-looking wrong genome. It resolves
match/swap/flip/flip+swap and refuses to guess at palindromic (A/T, C/G) sites,
where complementing maps the pair onto itself. Exact match is tested *before*
any flip. `check_stats` warns on a mixed flip rate; near-0% or near-100% is
normal, in-between means mixed strand conventions.

**Homozygous-reference sites go through `resolve_homref`, and are stricter.**
`ingest` writes an assayed hom-ref call as `ALT='.'`. That is an observation —
two copies of the reference base — and it constrains Beagle's haplotype matching
exactly as a het or hom-alt call does. Treating it as ineligible discarded 52% of
a real 677K array before imputation (349,504 of 676,735 rows); restoring it took
chr21 from 48.0% to 91.3% conformed.

They are harder to resolve, not easier. One observed base means a palindromic
**panel** site is ambiguous even on an exact REF match — panel REF read forward
and panel ALT read reverse are the same base, so 0/0 and 1/1 are equally
supported. Those are refused, where the polymorphic path would keep an exact
match. Note the ambiguity test is on the panel's alleles; the sample has no pair.

That refusal is the only failure mode for ACGT SNVs, which is what bounds the
risk: every non-palindromic panel pair holds one base from {A,T} and one from
{C,G}, and a base plus its complement spans exactly one pair, so a resolution
always applies. Only a non-ACGT ambiguity code can mismatch.

Restore only unambiguous diploid hom-ref genotypes. `compute_dosage_expr` maps a
no-call to dosage 0 rather than to missing, so accepting `./.` would assert
hom-ref where the array read nothing.

**Every drop reason must reach the log.** `dropped_multiallelic` and
`dropped_no_call` were computed and never printed, which hid 5,034 of 5,289
dropped chr21 sites and made the hom-ref bug read as an assembly problem. Keep
`kept + dropped == total` reconcilable from the summary line alone.

**`conform_chromosome` had no tests at all** while `conform.py`'s pure functions
were thoroughly covered — and the bug was in the caller. Eligibility filtering,
panel lookup and stats accounting only exist there. Prefer testing the stage
entry point over testing only its helpers.

**The genetic map lives in a subdirectory, and a missing one is only a warning.**
`plink.GRCh38.map.zip` extracts into `no_chr_in_chrom_field/` and
`chr_in_chrom_field/`, one per chromosome-naming convention, and puts nothing at
the top level. `settings.genetic_map` therefore takes a *contig* — as the file
Beagle reads names it — not a chromosome number, and `impute._conformed_contig`
reads that from the conformed VCF, which inherits the **panel's** naming rather
than the sample's. Reading it off `maps_dir` directly finds nothing, and
`_run_beagle` then imputes on a constant recombination rate while logging a
warning nobody sees. Do not "simplify" it back to a flat path.

**pysam raises on undeclared INFO keys.** `rec.info.get("DR2")` throws
`ValueError('Invalid header')` when the header lacks the key, rather than
returning a default. Always use `vcfio.info_get/info_str/info_float`. This
crashed ClinVar annotation on every measured VCF before it was caught.

**Jinja autoescape is forced on deliberately** (`report.py:_environment`).
`select_autoescape` decides by extension and does not treat `.j2` as HTML, so
`report.html.j2` rendered unescaped. Trait names come from the PGS Catalog and
condition names from ClinVar — external text in the page. Do not "simplify" it
back to `select_autoescape`.

**Markdown needs the opposite.** `_environment(autoescape=False)` is correct for
`report.md.j2`: HTML-escaping a Markdown document fills it with `&#39;`. The
`md` filter does the equivalent job, escaping the metacharacters that let
external text restructure a table or smuggle raw HTML into whatever renders the
Markdown later. Any new field carrying catalogue or ClinVar text needs `|md`.

**`run` must not swallow programming errors.** `cli._try` catches `STAGE_ERRORS`
and `typer.Exit` so a missing panel degrades to a warning, but lets everything
else propagate. Broadening it to bare `except Exception` is what hid an earlier
`NameError` for an entire release. The same reasoning bounds `STAGE_ERRORS`
itself (archive #65): it named `FileNotFoundError` and `URLError` rather than bare
`OSError`, because bare `OSError` also subsumes disk-full errors and pysam's
truncated-bgzf reads, and degrading those to a skipped-stage warning let `run`
render a complete-looking report over corrupt artifacts. A stage failing for
any other `OSError` must propagate and abort `run` before `report` is called.

**Stage JSON goes through `atomicio`, never `write_text`.** An interrupted
stage that wrote straight to the final path left truncated JSON there, and the
next run discarded it -- for `prs.json` that meant losing every score from
every previous run (archive #66). The temp file must sit beside the destination: a
system temp directory is a different filesystem and turns the rename into a
copy. `pgx.json` additionally records nothing about what produced it, so
`cli._stale_pgx_reason` drops one older than the VCF `pharmaco` would read
today rather than folding a previous run's diplotypes into a fresh report.

**A merge is not always a refresh (#55).** `cli._merge_prs` keys on PGS ID,
which is idempotent within one scoring path and a downgrade across them: a
VCF-path rerun carries no coverage diagnostics, so it used to overwrite a
gradeable array-path entry, the report then withheld the new score, and the
finding disappeared with nothing on disk to recover it from. An incoming
score with no `has_coverage_diagnostics` no longer displaces one that has
them — it is discarded and the discard is logged at WARNING, since INFO is
suppressed without `--verbose`. `--replace` still overwrites, and now logs
that it did.

**Never commit genomic data.** `.gitignore` covers `data/`, `results/`,
`resources/` (the `snps` download cache) and VCF/PLINK extensions. These files
are both large and personally identifying. See "Personal data is local-only"
below for the full rule.

`results/mva/` is the MVA hackathon child's genome, not a product fixture.
Do not analyse it in this repo or mix it with Bart's sample. Kit and spec:
`Projects\hackathons\rare-disease` (`CLAUDE.md`, then `SPEC.md`).

**`AGENTS.md` and `GEMINI.md` were removed, and stay removed.** If either
reappears at the repo root, an agent tool's `/init` wrote it, not you -- delete
rather than fix. Both were byte-identical 427-byte stubs that said nothing but
"read CLAUDE.md", and the template those tools write links this repo at the
private `C:\claudeOS` layout it was generated beside. This file is the single
working agreement. Both names are now in `.gitignore`, so a regenerated stub
cannot be committed by accident; a real one would need `git add -f`.

## Windows PowerShell traps

`scripts/*.ps1` are the only entry points on Windows and pytest cannot run them,
so two failure modes are guarded by `tests/test_scripts.py` and comments rather
than by execution:

**Keep them ASCII.** Windows PowerShell 5.1 reads a UTF-8 file with no BOM as
ANSI. An em dash is three UTF-8 bytes whose third, 0x94, is a right double
quotation mark in CP1252, which PowerShell honours as a string terminator. One
em dash inside a double-quoted string made `analyse.ps1` unparseable, with the
error pointing 20 lines away.

**`$ErrorActionPreference` must not be 'Stop', in either script.** Every stage
is a native command that logs to stderr while succeeding. Under 'Stop', 5.1
wraps each stderr line in an ErrorRecord and aborts, so piping or redirecting
the script's output killed it after the first log line while every command
exited 0. Check `$LASTEXITCODE` explicitly instead.

`run.ps1` kept this bug long after `analyse.ps1` was fixed, because the guarding
test named `analyse.ps1` rather than covering both runners (archive #88). The symptom is
nastier than a crash: the stage runs to completion, writes its artifacts, and
then reports an empty error and a failure exit code — so a script, a CI step or
an ADW phase concludes it never ran and does the work again. `test_scripts.py`
now parametrises over both runners; keep it that way rather than asserting
against one filename. And since #28 `analyse.ps1` is a thin wrapper around
`gene-analyser run`, so new stage logic belongs in `cli.run`, not in either
script.

The same encoding trap applies to editing the Markdown files here: `Get-Content
-Raw` reads them as ANSI and writing back re-encodes the mojibake. Edit them
with a UTF-8-aware tool, not a PowerShell round-trip.

**A bare `a,b,c` argument is an array, not a string.** PowerShell parses it that
way before the script sees it, and binding it to `[string]` or `[string[]]`
casts it with `$OFS` — so `--pgs PGS000125,PGS004225` reached the CLI as the
single space-joined string `"PGS000125 PGS004225"`. The CLI split on commas,
found none, and requested one unresolvable ID. Every score then "failed", and
`score --replace` wrote the empty result over a good `prs.json` while exiting 0.
`run.ps1` now takes `$Rest` as `[object[]]` and rejoins array elements with
commas; `analyse.ps1` takes `-Pgs` as `[string[]]` and joins at the call site.
Any new comma-separated parameter needs the same treatment.

`PositionalBinding = $false` is load-bearing in both scripts, for the reason
given in `run.ps1`.

**Runner safety constraints.** `-Impute` on `analyse.ps1` requires `-Detach
-Name <name>` so hours-long imputation outlives the terminal window. On both
`run.ps1` and `analyse.ps1`, `-Detach` requires an explicit `-Name` and will
throw rather than `rm -f` a running `ga-$Name` container. `run.ps1 serve`
defaults to port 8001 (leaving 8000 for mediahub), parses `--port=N` / `--port N`
/ `-p N`, and probes loopback with `TcpListener` before `docker run` to refuse a
bound port and name the occupant.

## Running on Windows

`pysam` publishes no Windows wheel and does not build there, so the pipeline
cannot run natively on Windows — every stage imports it transitively. Use the
container:

```powershell
.\scripts\run.ps1 --help                       # any CLI subcommand
.\scripts\run.ps1 run data/raw/AncestryDNA.txt --sample me --skip-pharmaco
.\scripts\analyse.ps1 -File data/raw/AncestryDNA.txt -Sample me -Trait "type 2 diabetes"
```

`analyse.ps1` is the one-command path: it delegates to `run` and then runs
PharmCAT on the host (see below), so it is the only Windows path that produces
the PGx card (`run.ps1 run` refuses without `--skip-pharmaco` because the
container cannot run PharmCAT).

`scripts/run.ps1` builds the image on first use and bind-mounts `data/`,
`results/`, `resources/`, `src/` and `scripts/` from the host. `data/` and
`results/` land on the host filesystem so the raw export never enters an image
layer; `src/` and `scripts/` are mounted over the copies baked in at build
time (archive issue #64), so a source edit is live immediately without `-Rebuild` — a
dependency change still needs it, and the script warns when the image
predates `pyproject.toml`/`uv.lock`. Do not add `COPY data/` to the
Dockerfile — that would bake a genome into an image that might later be
pushed.

PharmCAT is the exception: `pgx.py` shells out to `docker run`, which does not
work from inside the container, so a bare `run` skips `pharmaco`. `analyse.ps1`
is the way around that on Windows — it runs PharmCAT on the host and passes the
report back in through `pharmaco --report-json`. Otherwise run `pharmaco` on a
Linux host or invoke the PharmCAT image directly.


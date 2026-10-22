# Domain invariants

Moved out of CLAUDE.md on 2026-09-03; read when the task touches this area.

These encode the ways this class of tool misleads people. Changing any of them
changes what a reader is told, not just how it is computed.

**Genotype awareness.** `clinvar.annotate` reports a variant only when the sample
carries the alt allele (`_zygosity` returns `None` for hom-ref). Matching on
position alone tells a homozygous-reference person they carry a pathogenic
variant.

**Mode of inheritance routes clinical recommendations.** A heterozygous call in
a gene recorded as autosomal recessive is carrier status, not a genetics
referral, wherever the recessive gene came from. A second measured heterozygous
call in the same gene is a compound heterozygote and stays on the loud
confirmatory path. `unknown` inheritance is loud, never quiet — silence is not
evidence that inheritance does not matter here.

**Carrying the alt allele is not enough; the call must also be plausible.**
`clinvar.implausible_homozygote` rejects homozygous calls for variants too rare
to have homozygotes. Under Hardy-Weinberg a variant at frequency *af* produces
homozygotes at *af squared*, which below `MIN_PLAUSIBLE_HOMOZYGOTE_AF` (1e-3) is
far under an array's per-call error rate. This is not defensive coding: the
first real run returned seven pathogenic findings, six of them homozygous calls
for variants absent from every population database — five nuclear genes (one
hit twice) and one mitochondrial — every one a `supported` finding telling the
reader to see a geneticist. (The gene names are scrubbed per the #52 (archive) rule.)

**The check fires only on an *annotated* frequency, never on a missing one
(archive #59).** `AF_EXAC`, `AF_TGP` and `AF_ESP` are legacy, sparsely populated
annotations — no gnomAD field exists, ESP is exomes-only, and 1000 Genomes
cannot resolve frequencies below roughly 2e-4 — so a record carrying none of
them usually means *nobody recorded a frequency*, not *this variant is
vanishingly rare*. Reading absence as rarity was the original bug: it
silently deleted five of the six no-frequency calls above (the mitochondrial
one was already exempted by #58 (archive)) as probable artifacts. Such a call is now reported instead,
carrying `ClinicalFinding.frequency_caveat` and capped below `high` confidence
— it stays a genuine finding, just flagged as one whose plausibility could not
be checked.

**Issue #4 adds a fourth, optional source that closes most of that gap: a
local gnomAD v4.1 exomes table (`gnomad.GnomadAF`), restricted to the
positions ClinVar's pathogenic/likely-pathogenic records can ever occupy.**
Measured against a real ClinVar GRCh38 VCF (4,461,717 records), the three
legacy fields carry an AF on only 6.1% of P/LP records — **93.9% carry none**
— which is what makes the check effectively switched off without gnomAD. The
table is gitignored and built offline by `scripts/build_gnomad_af.py` (both
halves of #4 have now landed: the lookup path and the build path). The build
joins ClinVar and gnomAD rather than downloading a single file — it costs
hours and tens to hundreds of GB of transfer even though the table itself
lands around ~5 MB, because gnomAD has nothing indexed by "positions ClinVar
cares about". Region-merged ranged reads are the default, and the genome-wide
build has now been run: **354 GB transferred over 4h 17m to produce a 3.7 MB
table** (344,260 keys → 342,587 rows; 5,963 regions spanning 147.2 Mb). That
settles a question the plan could not: merging removes enough redundant bgzf
re-fetching to win on wall clock (4h 17m against `--stream`'s projected ~17h)
but not on bytes — it moved ~1.8× what one sequential 198 GB pass would have.
If you are rebuilding and bandwidth matters more than time, `--stream`
(download-and-discard, one pass, no index) is the better trade; if time
matters more, the default is. Cost tracked the blended rate of ~1.04 MB per
ClinVar key from the third chromosome onward and landed within 1% of it, so
that figure — not region count, span, or gene density, all of which
mispredicted badly — is what to extrapolate from. `--chromosomes 21` still
exists to re-measure if a future gnomAD release changes the shape.
Per-chromosome part files under `<out>.parts/` make the
build resumable; a part file already on disk is skipped unless `--force`. Only
`FILTER == PASS` gnomAD records ever supply an AF; a non-PASS record can still
count as coverage evidence for the AN window. Whenever the table has not been
built or is skipped, it is simply absent, and `clinvar.annotate` behaves
exactly as described above and logs once at INFO saying so —
`Settings.gnomad_af_table` and `gnomad.GnomadAF` do not care how the table was
produced, only that `.exists()` is checked rather than `require_file`, so the
stage never fails for a missing one.

**Verified on the real 677K export on 2026-08-13, which is what closed #4.**
`annotate` was run twice over the same VCFs on the same code, once with the
table hidden and once with it in place. Aggregate counts only, per the #52 (archive) rule
— the findings themselves live in `results/bart/clinical.json` and
`clinical.no-gnomad.json`:

| | without the table | with it |
|---|---|---|
| findings reported | 9 | 9 |
| carrying a population frequency | 4 | **8** (7 of them gnomAD's) |
| plausibility check fired | 1 | **5** (3 on gnomAD absence, 2 on a below-floor AF gnomAD supplied) |
| left `frequency_caveat`'d as frequency-unknown | 4 | **0** |

The finding *count* does not move, and that is the design: gnomAD changes how
well each call can be judged, never whether the person carries it. What moves
is the evidence — every frequency-unknown caveat on this export was replaced by
a real number, and the check went from firing once to firing five times. Three
of those five are the state that did not exist before #4: gnomAD surveyed the
position across a large allele number and never saw the allele. The report's
frequency cell now names its source (`population_af_source`), so a reader can
tell a gnomAD number from a legacy ClinVar one.

`GnomadAF.lookup` returns one of three states, and the middle one is new:

- a row with `af > 0` — gnomAD observed the variant at that frequency;
  folded into the existing floor comparison via `clinvar._best_frequency`
  (which takes the *maximum* across ClinVar's legacy fields and gnomAD — the
  conservative direction, since the check fires on a *low* number, so a
  source disagreement should resolve toward reporting a finding, not
  suppressing one).
- a row with `af == 0.0` — gnomAD surveyed the position and never saw the alt
  allele. This fires `implausible_homozygote` directly, with no
  Hardy-Weinberg step needed, and this is genuinely new evidence, not a
  relabelled absence: a zero row is only ever written (by the build script)
  when a nearby gnomAD record proves the region was actually surveyed at
  `AN >= 20,000` — otherwise the key gets no row at all. That floor is
  derived from `MIN_PLAUSIBLE_HOMOZYGOTE_AF` (1e-3): the chance of seeing
  zero copies of a variant that common across 20,000 surveyed chromosomes is
  about 2e-9, so absence is decisive at that AN. Never treat a bare "no exact
  match" as this state — that is a coverage gap, not evidence.
- no row at all — gnomAD has nothing to say here, same as today: the finding
  is reported with `frequency_caveat`, now naming gnomAD as one of the
  surveys consulted when a table is installed (`gnomad_consulted`).

**A counted homozygote outranks a predicted one (#21).** When the gnomAD row
carries a positive `nhomalt`, `_decisive_homozygote_rate` divides it by `an/2`
to get the homozygote rate gnomAD actually *measured*, and
`implausible_homozygote` judges by that instead of by af^2. The prediction is
the weak link it replaces: af^2 assumes random mating, which is precisely what
a founder or population-specific pathogenic allele violates — the same reason
`AF_grpmax` is preferred over global `AF` when the table is built. A variant at
global frequency 5e-4 that runs at 2% in one ancestry group has real
homozygotes, and the af^2 rule deleted them. The measurement decides in both
directions, so it can clear a call the frequency floor rejects; the frequency
is consulted only when there is no count.

The rate floor is `MIN_PLAUSIBLE_HOMOZYGOTE_RATE`, **derived** as
`MIN_PLAUSIBLE_HOMOZYGOTE_AF**2` and never written as its own literal, for the
reason #25 (archive) exists — two thresholds meant to agree drift apart silently. The
squaring happens once there, translating an allele-frequency floor into the
homozygote-rate floor it always implied; it is no longer applied to any
individual variant.

**`nhomalt == 0` is deliberately not acted on, and this is the part that will
look like a bug.** It is what #21 asked for, and it resembles the
zero-versus-absent confusion this module warns about everywhere else, so the
arithmetic is in `_decisive_homozygote_rate`'s docstring rather than left to be
rediscovered. gnomAD v4.1 exomes is 730,947 people; a variant sitting exactly
at the plausible rate yields 0.73 expected homozygotes among them, so observing
none happens **48%** of the time to calls the check already considers fine.
Read the other way, the rule of three bounds the rate of anything never seen in
two copies at 4.1e-6 — above the 1e-6 floor, not below it. Zero corroborates
the frequency floor where that already fires and is not grounds to start firing
where it does not; acting on it would re-create archive #59's bug (a survey's silence
read as evidence of rarity) with a better survey behind it.

**No bigger table fixes this, so do not go looking for one.** For zero
homozygotes to be decisive you need enough people that a variant at the floor
rate would have produced some — about **3 million**, against gnomAD's 730,947.
The *rejecting* direction of the positive-count branch is out of reach for the
same reason: it needs a rate under 1e-6, so it needs `an > 2M`, over a million
people. The joint exomes+genomes file adds ~76,000 genomes for ~807,000 total,
which is 10% more people, not the 40% the rejecting branch needs or the 4x the
zero case needs — and no public dataset is close (UK Biobank ~500,000, All of
Us smaller). So this is not a branch lying dormant until a bigger table exists:
**against any table that can actually be built, the measured-rate path only
ever moves a call from flagged to reported.** Do not spend the ~350 GB rebuild
expecting the joint file to switch anything on. It is still written as a rate
comparison rather than `if nhomalt > 0` because the comparison is what the rule
means — a shortcut would be right by coincidence at one survey size and
silently wrong at another.

The hemizygous branch is untouched: `nhomalt` counts homozygotes and says
nothing about a single-copy call.

The same table also records per-group frequencies for the five continental
groups the pipeline's inferred ancestry can map onto (`afr`, `amr`, `eas`,
`nfe`, `sas`), packed into one extra column. They are display evidence only:
the plausibility check still judges on grpmax/global. A continental AF sits
below grpmax, so gating on it would reject more homozygous calls as artifacts
— reversing the conservative direction #4 chose. A v1 seven-column table
loads with empty groups; annotate still never queries gnomAD live.

**A live remote lookup at annotate time was considered and rejected on
privacy, not on cost or complexity.** It would have been the smallest
possible fix — on the order of 10-50 ranged reads per run, under two minutes,
no build step, no table to maintain. But a ranged read into a sorted VCF is a
byte-offset request, and the request pattern *is* the set of pathogenic loci
this person carries, sent to a third party that logs it. That breaks this
README's promise that reference hosts "receive queries; they never receive
your genotypes." A prebuilt table sends nothing at lookup time and its build
fetch pattern is driven by ClinVar, not by any one person's genome — byte
identical for every user of this pipeline. See
`specs/bd522de1_gnomad-frequency-lookup_v2.md` for the full evidence and the
other rejected options (whole-genome gnomAD, GATK's AF-only extract, dbNSFP,
dbSNP, UCSC bigBed/Hail).

The hemizygous branch (archive #58, below) improves for free from this: an
unrecorded frequency there was already flagged as evidence of rarity, and a
gnomAD AF above `MIN_PLAUSIBLE_HEMIZYGOTE_AF` now turns a wrongly-flagged
hemizygous call into a reported one. MT stays exempt from all of this — MT
keys are not built into the table at all.

Heterozygous calls are deliberately untouched: at *af* they are orders of
magnitude likelier, and most are real. ClinVar review stars must never override
this. The stars describe the variant's pathogenicity, not whether the array read
this person correctly, and conflating those is what made the noise look
authoritative. Flagged calls leave both evidence tiers (`report.build_context`)
and become "no action" data-quality items, never confirmatory-testing ones.

**A single-copy call is not a Hardy-Weinberg homozygote (archive #58).** An all-alt
call on a chromosome with only one copy — a male's X, or Y, or mitochondrial
DNA — is classified as `hemizygous` or `homoplasmic`, not `homozygous_alt`,
and judged against the frequency itself rather than its square: with one copy
the expected carrier rate is *af*, not *af²*. MT is exempt from the check
entirely, not just re-thresholded — there is no Hardy-Weinberg expectation for
a genome with no pairs, and AF_EXAC/AF_TGP/AF_ESP are nuclear surveys that
barely cover it, so an unrecorded MT frequency is a database gap, not evidence
of rarity. One consequence of this: the mitochondrial call among the six
original artifacts is now reported rather than set aside — that is the
correct outcome under this reasoning, not a regression.

**A homoplasmic mitochondrial call absent from the mother is an artefact
(#248).** Mitochondrial DNA is inherited unchanged from mother to child. When
a second local sample is supplied as `--relative` with `--relation mother`, a
measured homoplasmic call that the mother was assayed for and does not carry
is set aside with that reason, which precedes the sample-level noisy-MT reason
(#229) and the gnomAD-mtDNA frequency reason (#244). If the two haplogroups
are not the same branch (or one a sub-branch of the other), the comparison is
unusable and **no** call is set aside by it — fail closed, because a
mislabelled file must not silently discard real calls. Absence in the mother
is still applied when the haplogroup stage did not run: the haplogroup check
is a guard against a mislabelled file, not a prerequisite for the inheritance
rule. The relative's imputed VCF is never consulted. The report names the
relation only, never the relative's sample id or haplogroup label.

**Evidence tiers never blend.** `GenotypeOrigin` (measured/imputed) propagates
from stage to report. `ClinicalFinding.confidence` caps imputed calls below HIGH
regardless of ClinVar's star rating, because imputation is least accurate for
exactly the rare variants clinical annotation concerns. `report.py` renders the
tiers as separate sections.

**Coverage gates scores, and the metric matters.** `PRSFinding.confidence` grades
on *weight-mass coverage* — the share of total absolute effect-weight observed —
not variant match rate. A score can match 95% of variants while missing the few
carrying most of the signal. Scores below `settings.min_weight_mass_coverage`
(0.8) are **withheld and counted** by `AnalysisResult.reportable_prs`, not shown
with a caveat.

**There are two floors, and they catch different failures.** Weight-mass
coverage asks how much of the score's predictive signal was observed;
`settings.min_measured_fraction` (0.8, via `PRSFinding.measured_fraction`) asks
how much of it came from this person rather than from a population average. A
score must clear both. Weight-mass coverage alone cannot see the difference:
just-prs counts a MAF-filled variant as matched and gives it full effect weight,
so PGS003333 reported 100% weight-mass coverage with 58% of its variants filled
and reached the report as a `high`-confidence score anyway.

`measured_fraction` subtracts **two** categories by default, because
`variants_matched = observed_called + variants_assumed_hom_ref +
variants_maf_filled`:

- `variants_maf_filled` — the population mean substituted where the chip assayed
  nothing. Always subtracted, every input.
- `variants_assumed_hom_ref` — sites absent from the file entirely, resolved to
  two reference copies because the reference allele was known. **This is the
  `ALT='.'` family again** (see archive #6 and #11): on an array absent means untyped,
  not homozygous reference. `infer_ancestry` passes `assume_homref_absent=False`
  for exactly this reason, but the scoring path has no such switch, so
  subtracting here is the only correction available.

The exception is a whole-genome, variant-only callset (`PRSFinding.absent_is_homref`):
an absent scoring locus really was called and matched the reference, so it
counts as measured. That flag is set only when provenance `source_kind` is
`wgs` **and** just-prs resolved `genotype_input_mode=variant_only`. An exome's
off-target absence is not an observation, and an unlabelled `vcf` cannot claim
whole-genome callability, so both keep the array subtraction. Do not widen the
flag to make those pass.

LD-proxied variants are deliberately **not** subtracted: a proxy is read off
this person's own DNA at a site in high LD (`ld_proxy_min_r2`, 0.8) with the one
the score wanted, so it carries their genotype. A fill does not, and neither
does an assumed hom-ref call on anything but the WGS exception above.

Do not blend these into a single "discounted coverage" number.
`weight_mass_coverage` is printed in the report and must keep meaning what
just-prs computed, or a reader cannot tell the figure has been redefined.

**The floor is one constant, deliberately.** `models.MIN_MEASURED_FRACTION`
(0.8) is both what `Settings.min_measured_fraction` defaults to and what
`PRSFinding.confidence` caps on. It lives in `models.py` rather than `config.py`
because a pydantic property receives no `Settings` — which is exactly why the cap
was once a separate literal (0.5) that disagreed with the gate (0.8) and went
unnoticed, since at defaults the gate withheld those scores anyway (archive issue #25).

The cap reads the constant, not the live setting, and that asymmetry is the
point: lowering `min_measured_fraction` is meant to show more scores, never to
raise their confidence.

**Ancestry determines interpretation.** A raw score is meaningless; percentiles
are computed against a matched reference population and record which one
(`PRSFinding.ancestry_used`). When inference fails, label the percentile
unmatched — never silently fall back to a European reference.

**Absolute risk is shown, never derived (#45).** `report.build_context` renders
`PRSFinding.absolute_risk_pct` beside a percentile whenever it is set, through
one shared `risk` Jinja filter so both formats print the same text, and prints
nothing otherwise. The PGS Catalog has no absolute-risk field — only effect
sizes (OR/HR/AUROC/C-index) — so every absolute-risk number a scoring library
can produce is *modelled*: an effect size times a population prevalence times
the person's z-score, and the prevalence tables that feed that model are
network-dependent and mostly cohort case-fraction proxies, and the OR itself is
European-biased by `best_performance_per_score`'s hardcoded ranking bonus. This
project does not wire that model up; it only ever displays a figure the
catalogue already supplied. `apply_ancestry_percentiles` clears
`absolute_risk_pct` for the same reason it already clears `z_score`: a risk
figure is derived from the z-score of the percentile it was computed for, so a
rewritten percentile leaves a stale figure behind it, and empty beats wrong.

**Ancestry is gated on coverage, never on the posterior.** Model sites the
sample does not observe are mean-imputed before projection, so a sparse input
collapses toward the reference centroid — which lies inside AMR, the most
diffuse of the five clusters. The real 677K export projects 14.9 from the global
centroid where the average reference sample sits at 62.4, falls outside *every*
superpopulation cluster, and still returns the centroid's cluster at posterior
1.00. A confident
answer from a sparse chip is the failure mode, not the success case, so
`settings.min_ancestry_coverage` (0.8) decides and `confidence` does not. That
floor is measured, not provisional: `scripts/calibrate_ancestry_coverage.py`
(archive issue #8) masked 200 reference samples to ten coverage levels and found label
recovery at 0.98 down to observed coverage 0.78, 1.00 from 0.88 up, and 0.595
at 0.29 — with EUR and EAS recovering at 0.00 while the mean posterior read
0.88. The gate's value predates the evidence but is confirmed by it; the full
numbers live in the field's description in `config.py`. The self-match-bias
caveat those figures carried (archive #61) is retired: the leave-one-out re-run
(archive #84, 2026-08-11) measured the inflation at 0.005 at the gate-relevant
coverage level and zero everywhere else, so the figures stand as unbiased.
Imputation *used to* not rescue coverage:
the DR2 floor dropped most model sites, so the real 677K array reached only
31% imputed (26% measured) and its ancestry call was rightly discarded.
`impute` now keeps an ancestry-model position regardless of DR2 (archive #60), since
the floor is right for scoring and clinical calls but was making the coverage
gate arithmetically unreachable for ancestry. Re-imputing the real export under
that fix measured the result (archive #83, 2026-08-11): 33,294 exempted sites lifted
coverage from 0.31 to **0.977** — 52,276 of the model's 53,526 sites — and the
call changed superpopulation (the labels live in `results/bart/ancestry.json`,
not here — #52 (archive) rule). The gate opens, and #9 (archive) is unblocked.

Note what that change of answer means. The old call was not a finding that the
new one has now overturned: it was the centroid collapse described above, a
sparse input landing in the most diffuse cluster and reporting posterior 1.00
about it.
The gate discarding it was correct. This is the clearest real-data evidence that
gating on coverage rather than on the posterior is the right design.

Three things follow, and all three are load-bearing:

- Call just-prs's **lower-level** `just_prs.ancestry.infer_ancestry`, not
  `PRSCatalog.infer_sample_ancestry`. The latter returns a `SampleAncestry`
  carrying no coverage diagnostics, and cannot be passed `assume_homref_absent`.
- Pass `assume_homref_absent=False`. The default suits a variant-only WGS VCF,
  where an absent common site really is hom-ref. On an array absent means
  untyped, and the default fabricated ~39,500 observations out of 53,526.
- `prs._restore_homref_sites` exists because a hom-ref array call writes
  `ALT='.'`, which fails just-prs's ALT-based allele match — silently discarding
  5,365 assayed sites. Restore only unambiguous diploid hom-ref genotypes:
  `compute_dosage_expr` maps a no-call to dosage 0 rather than to missing, so
  restoring `./.` would assert hom-ref where the array read nothing.

**Fine-population resolution is a second, gated call (archive #9).**
`AncestryResult.fine_population` comes from a **second** call to
`just_prs.ancestry.infer_ancestry`, with `resolution="population"` instead of
`"superpop"`, made only after the broad call has already cleared
`min_ancestry_coverage`. The ordering is a domain rule, not a preference: a
fine label splits the same evidence across 26 clusters instead of 5, so data
too thin to support the broad call cannot support a narrower one. If the gate
refuses the broad call, the fine call is never made. A fine call that fails,
returns nothing, returns a broad-population label, or disagrees in
super-population with the broad call leaves `fine_population` unset and never
degrades the broad result — the super-population call is the product, the
fine label only a refinement. The label is informational only: it reaches
`ancestry.json` and the report's ancestry section, but percentiles stay keyed
to the super-population and `PRSFinding.ancestry_used` never carries it.

Verified on the real export on 2026-08-12: the fine call populates. Both
halves of #9 (archive) hold — the code path and the run-time result — so treat "this has
never produced a label" as out of date. What a populated label proves is only
that the second call ran, cleared the broad gate first, and agreed with the
broad call at super-population level. It is not evidence the label is right,
and nothing measures that; the reasoning above is why it stays informational
regardless.

**A second panel votes only if it clears the same gate (archive #98).** When
`settings.ancestry_consensus_panels` names panels beyond `reference_panel`
(default: `hgdp_1kg`), each is inferred separately by `prs._panel_inference` and
the posteriors of those that clear `min_ancestry_coverage` are fused by
just-prs's `bayesian_consensus` — a Laplace-smoothed product-of-experts over the
canonical five super-populations. Five things are load-bearing:

- **`PRSCatalog.infer_ancestry_consensus` is the wrong entry point**, for
  exactly the reason `infer_sample_ancestry` was: it takes no
  `assume_homref_absent` and does no hom-ref restoration, so it re-creates the
  #6 (archive) bug once per panel. Only the fusion maths is reused.
- **The restoration is redone per panel, from the raw genotypes.**
  `_restore_homref_sites` rewrites an assayed hom-ref row's `ALT='.'` to the ALT
  *that model* names, so chaining one panel's restored frame into the next hands
  the second panel the first one's allele and it scores those sites missing —
  silently, as a coverage drop.
- **Per-panel gating, same floor, before any vote.** An ungated second panel is
  the centroid collapse again, once per model: confident, wrong, and outvoting a
  call that was properly covered.
- **The floor itself is calibrated on 1000g only.** `min_ancestry_coverage` was
  measured against the 1000g model's 53,526 sites
  (`scripts/calibrate_ancestry_coverage.py`); applying the same 0.8 to
  hgdp_1kg's 51,802 is an unmeasured carry-over, decided 2026-08-14 (#26).
  Do not present 0.8 as a measured value for this panel. A floor that is too
  high drops the panel from consensus; that is safe. Revisit only if #27
  shows it matters. The harness masks reference samples read from the 1000
  Genomes imputation panel VCFs, so it cannot calibrate a panel whose
  references are largely not in them.
- **Panels disagree about names before they disagree about answers.** hgdp_1kg
  labels its 3,330 references AFR/AMR/CSA/EAS/EUR/MID: `_canonical_vote` folds
  CSA to SAS so a synonym is not reported as a disagreement, and drops a call
  sitting entirely in MID rather than letting smoothing turn it into a flat vote
  that reads like agreement.

The fused posterior is **not** a coverage claim: a product of experts sharpens
on agreement, so `confidence` rises simply for having asked twice. Nothing gates
on it. `coverage` and `n_variants_used` stay the primary panel's — they are
per-model diagnostics — and `panel_superpopulations` records what each panel
said so agreement is legible rather than implied. Percentiles are unaffected in
mechanism: `apply_ancestry_percentiles` still reads `reference_panel`'s
distributions, keyed by whatever super-population is reported.

With only the `reference_panel` model on disk — the state of any machine that
has not run `fetch_reference_data.py --what ancestry` — every one of these paths
is skipped and the call is the single-panel call it always was.

**`prs._require` guards the bug class that caused all of this.** `_attr`'s
tolerance of missing fields is right for optional ones and wrong for the
coverage diagnostics: defaulting `coverage` to 0.0 made a good inference
indistinguishable from no inference, and the warning blamed the data rather than
the wiring. Read anything the gate depends on through `_require`.

**Recommendations cannot exist without a source.** `Recommendation.source` and
`.citation` are required fields, so an unsourced one is unrepresentable rather
than discouraged. `EvidenceGrade` separates a CPIC practice guideline
(ESTABLISHED) from a polygenic association (PRELIMINARY at best — the ceiling is
applied in `from_prs`, not left to whoever writes the text). An unmatched
percentile drops to INSUFFICIENT. Actions are confirmatory tests and
conversations, never treatment: the input is a consumer array read outside an
accredited lab, so "confirm it" is the honest action for a pathogenic call.
Diet, supplement and optimisation advice keyed to single variants is
deliberately absent — it is the staple of consumer genomics and unsupported by
this input.

Two orderings matter. `CATEGORY_RANK` puts data quality above every genuine
finding, because acting on results from a contaminated sample is worse than
acting on none. Uncallable genes produce a recommendation rather than silence,
since an absent result read as a normal one is exactly what CYP2D6 suppression
exists to prevent.

**Some genes are refused, not estimated.** `pgx.STRUCTURALLY_UNCALLABLE` (CYP2D6,
HLA-A, HLA-B) yields an `uncallable_reason` instead of a diplotype, even when
PharmCAT emits one, because their alleles depend on copy number and polymorphism
an array cannot resolve. A confident `*1/*1` would mean "no evidence of variants
we can see", not "normal metabolizer". Such genes still list affected drugs but
carry no dosing advice.

**A regulator label flag is a fact about a drug label, never a finding about
the person.** It renders only beside a gene the report already shows, and never
without the regulator caveat. The table is the shipped YAML
`pgx_fda_labels.yaml`; nothing looks up openFDA at report time. TGA is the
local regulator — FDA wording can overclaim here. (#291)

**#30 letters, shipped 2026-08-14 in PR #39.** Do not re-litigate and do not
"fix" the tagged exceptions back to a blanket HLA/MT-RNR1 refusal. A tagged
call is refused unless the SNP was measured, not imputed
(`pgx.measured_tag` / `lookup_tag_in_vcf`).

- **MT-RNR1 = B.** Assayed m.1555A>G is a tagged call (`tagged_mt_rnr1`).
  Negative wording is "this SNP not detected; other variants not tested",
  never "not at risk".
- **HLA-B\*57:01 = B.** Assayed rs2395029 is a tagged proxy
  (`tagged_hla_b_5701`), European (~99%) accuracy stated, gene row
  `HLA-B*57:01`. Rest of HLA stays refused. Negative is not "HLA-B clear".
- **Imputed P/LP = C.** Low-confidence clinical rows stay.
  `from_clinical` emits no confirmatory-testing or family recs when
  `origin=imputed`. Measured P/LP still do.

**#36, shipped.** Heterozygous pathogenic calls in **HFE, CFTR, HBB,
SERPINA1** get the quieter action ("carrier, mention if planning a
family") from `recommend.from_clinical`. Everything else stays loud. F2
is personal thrombotic risk, not just carrier status. F5 stays excluded
(ClinVar drug-response). A compound het (HFE C282Y/H63D) is two het
rows — do not quiet the genotype that actually matters. Do not grow the
list by inferring inheritance from ClinVar text.

**#44, shipped: an optional `profile.json` (age, sex at birth, current
medications) ranks pharmacogenomic findings against what the person actually
takes.** No database, no new pipeline stage; the file is written by the user
and read at report time. `results.load_profile` returns `None` for an absent
default file — a supported state, and the report renders byte-identical to a
result with no profile at all — but raises `ResultError` for anything that
exists and does not parse, because `Profile` uses `extra="forbid"` and a
silently-dropped mistyped key (`medicaions:` for `medications:`) would disable
medication ranking while the report still looked complete. Three rules a
future change must not break:

- **A medication match re-ranks a recommendation; it never re-grades one.**
  `recommend.from_pgx` computes `grade` exactly as it did before #44 regardless
  of `taken`, and only moves the finding into `Category.CURRENT_MEDICATIONS`
  (ranked directly below data quality, above `PHARMACOGENOMIC`) and renames its
  title to lead with the drug. `tests/test_recommend.py` builds the same
  `PgxFinding` with and without a matching profile and asserts identical grades
  — that test is the guard against the evidence ceiling creeping.
- **An unmatched medication is reported, never silently dropped.**
  `recommend.from_profile` emits an `INSUFFICIENT` item naming any medication
  `medications.unmatched` could not match against the pgx stage's drug lists
  (or, when the pgx stage produced nothing at all, an item saying the
  medication list was never checked). Silence here would read as "no
  pharmacogenomic issue", which for most medicines is the *usual* correct
  outcome and therefore exactly the thing a real gap could hide behind.
- **`medications.AU_SYNONYMS` is a spelling table, not an ontology, and must
  not grow into one.** Every entry is a pair of names for one substance whose
  Australian Approved Name differs from what PharmCAT/CPIC print (e.g. "sodium
  valproate" → "valproic acid"). No brand names, no drug classes, no
  therapeutic equivalences — getting a false match wrong is worse than the
  honest "not matched" outcome the unmatched-item above already covers. Brand
  names (e.g. "Panadol") are deliberately unmatched and stay that way; this is
  documented behaviour, pinned by a test, not a gap to close.

`Profile.age` and `.sex_at_birth` are optional. When present they feed
curated lists, never invented advice:

- **`age` keys `recommend.from_guidelines`** against the Australian
  preventive screening YAML (#47). Those items are
  `provenance=DEMOGRAPHIC`, `gene=None`, `category=SCREENING` —
  population programmes, not genome findings. A missing age produces one
  `INSUFFICIENT` gap item rather than silence.
- **`sex_at_birth` does three things.** The same screening match; polygenic
  sex-applicability via `sex_applicability` (#231: profile wins over
  inferred sex; `intersex`/`undisclosed` resolve to unknown and withhold
  nothing); and exactly one `Category.DATA_QUALITY` item when it
  unambiguously disagrees with `Provenance.inferred_sex` (both must be
  `female`/`male`; `intersex`/`undisclosed`/absent never fires it),
  worded as a possible mislabelled or swapped export rather than an
  assertion of error, since array-based sex inference is not reliable
  for everyone.

Neither field invents genome-based screening-age or sex-based clinical
advice. The screening list is curated YAML; growing it is a curation
change, not a place to improvise.

**Assembly is detected, never assumed.** The array path reads the raw vendor
export, so it calls `ingest.detect_assembly`. Most exports are GRCh37, but
LivingDNA and some MyHeritage exports are GRCh38 and old 23andMe data is NCBI36.
A score and its scoring file must share one assembly.

Ancestry is the exception, and deliberately so: `prs.infer_ancestry` requires a
VCF, because just-prs reads genotypes through `scan_vcf`. Handing it a raw
export aborts the process with a `pyo3_runtime.PanicException` — a
BaseException, so `except Exception` does not catch it and `score` dies after
the scores were already computed. `prs.VCF_SUFFIXES` rejects non-VCF input
before it reaches the library. On the array path `score` therefore infers
ancestry from the ingested GRCh38 VCF while scoring the GRCh37 array, and skips
ancestry entirely when nothing has been ingested. The assemblies differing is
sound: ancestry resolves to a population label, not to coordinates.

**Actionability is a second axis, independent of `EvidenceGrade` (#46).**
`actionability.classify` answers "can anything be done about this?", not "how
strong is the evidence?" — a `preliminary` polygenic score is never
actionable, and an `insufficient` uncallable CYP2D6 is. It is anchored to
three curated, versioned, cited lists: `actionability/cpic_level_a.yaml`,
`actionability/acmg_sf.yaml`, and the panel catalogue's `carrier_family`
category (`catalogue.validate()` filtered to `Category.CARRIER_FAMILY`, not
`categories.CLINICAL_GENE_CATEGORY` — that map *defaults* an unrecognised
clinical gene to carrier, which would make almost everything "actionable").
The curated CPIC file never feeds `PgxFinding.cpic_level_a_drugs` or
`recommend._pgx_grade`; issue #29 already established that a Level A table
must not be invented from PharmCAT's reporter JSON, and this list only moves
a row up the report, never a grade. `recommend._apply_actionability` sets it
once, in `build`, after every builder has run — never per-builder, so a path
cannot forget it. A gene on none of the three lists is `NOT_ACTIONABLE`; there
is no inference and no keyword matching. `report.build_context` partitions
`recommend.build`'s output into `worth_acting_on` and the grouped remainder by
this field alone, then splits `worth_acting_on` again into `quality_actions`,
`medication_actions` and `other_actions` (#70) — a partition of the existing
order, never a re-sort, and the three must concatenate back to it. `classify`
takes the category as its *string* value, and "current medications" must be
treated exactly like "pharmacogenomic": before #70 only the latter was, so a
CPIC gene lost its actionability the moment a medication matched. Any new
category that `from_pgx` can produce belongs in that same tuple. The two
curated YAML files live in their own package,
`actionability/`, and must never move into `catalogue/`: `catalogue._yaml_files`
globs every `*.yaml` there and validates it as a `CatalogueEntry`, so dropping
either file in `catalogue/` raises `CatalogueError` on import and breaks
`panel.score`.


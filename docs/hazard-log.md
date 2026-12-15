# Clinical hazard log

This is a hazard log for geneanalysis, laid out the way NHS standard DCB0129
asks a manufacturer of health IT to record clinical risk. I wrote it myself. No
independent Clinical Safety Officer has reviewed it, and geneanalysis is not a
medical device or an accredited test. Treat it as a self-assessment that shows
where the risks are, which ones the code controls and which ones it does not.

Every control links to the code at commit
[`66939fc`](https://github.com/bartholomewtj/geneanalysis/tree/66939fc222ed904d68381392298f242c6100a076),
so the line numbers stay true as the code moves on. Last reviewed 15 December
2026.

## Scope and intended use

geneanalysis reads a consumer DNA export (23andMe, AncestryDNA and similar) on
the person's own computer. It writes a report on how their genes may affect
medicines (PharmCAT), known disease variants (ClinVar) and polygenic risk
scores (PGS Catalog), with optional imputation (Beagle). It prints a card for a
pharmacist and one for a GP.

- **Intended user:** an adult reading their own data, out of personal interest.
- **Intended use:** knowing what to ask a GP, pharmacist or genetic counsellor,
  and whether a confirmatory test is worth asking for.
- **Not intended for:** diagnosis, prescribing, dosing, screening decisions or
  filing in a clinical record. Every report and card says so.

## How risk is scored

Each hazard gets a severity and a likelihood, and the DCB0129 matrix turns them
into a risk rating from 1 to 5.

| Likelihood ↓ / Severity → | Minor | Significant | Considerable | Major | Catastrophic |
|---|---|---|---|---|---|
| Very high | 3 | 4 | 4 | 5 | 5 |
| High | 2 | 3 | 3 | 4 | 5 |
| Medium | 2 | 2 | 3 | 3 | 4 |
| Low | 1 | 2 | 2 | 3 | 4 |
| Very low | 1 | 1 | 2 | 2 | 3 |

1 and 2 are acceptable. 3 is undesirable and needs a reason to accept it and a
plan. 4 and 5 are unacceptable.

Severity assumes the worst realistic case: the person or a clinician acts on a
result without a confirmatory test. Initial risk is the risk with no controls.
Residual risk is the risk with the controls below in place.

## Summary

| ID | Hazard | Initial | Residual | Status |
|---|---|---|---|---|
| G1 | A genotype misread and reported as fact | 4 | 3 | Partly controlled, **open** |
| G2 | An imputed genotype presented as measured | 3 | 2 | Controlled |
| G3 | A gene the chip cannot read reported as normal | 4 | 3 | Controlled, one gap **open** |
| G4 | A medicine changed without a clinician | 3 | 3 | Accepted |
| G5 | A false pathogenic finding, or false reassurance | 3 | 3 | Accepted |
| G6 | A polygenic score misread | 2 | 2 | Controlled |
| G7 | Out-of-date reference data | 3 | 2 | Partly controlled |
| G8 | Genomic data leaves the machine or is committed | 3 | 2 | Controlled, two gaps **open** |
| G9 | Results from the wrong sample or an earlier run | 3 | 2 | Partly controlled, **open** |
| G10 | A software error gives a wrong report quietly | 3 | 2 | Controlled |
| G11 | An unwanted finding, or a report about a child | 3 | 3 | **Open** |
| G12 | An exported FHIR result is filed or shown without its context | 4 | 2 | Controlled |

## Hazards

### G1. A genotype misread and reported as fact

- **Cause:** strand flips, A/T and C/G sites that read the same on both strands,
  the wrong genome build, no-calls and chip errors.
- **Effect:** a medicine or disease result built on a genotype the person does
  not have.
- **Severity / likelihood:** Major. High without controls, Low with them.
- **Controls:**
  - Before imputation, alleles are matched exactly before any flip, and an A/T
    or C/G site is never flipped
    ([`conform.py:127`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/conform.py#L127-L196)).
  - A GRCh37 or unrecognised VCF is refused
    ([`ingest.py:193`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/ingest.py#L193-L204)).
    Array exports are remapped to GRCh38, and a guessed build is flagged in the
    report
    ([`recommend.py:1843`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L1843-L1872)).
  - No-calls and reference genotypes are never reported as findings
    ([`clinvar.py:642`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/clinvar.py#L642-L671)).
  - Implausible homozygous, hemizygous and mitochondrial calls are set aside as
    likely chip errors
    ([`clinvar.py:334`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/clinvar.py#L334-L525)).
- **Tests:** `test_conform.py::TestResolveAlleles::test_palindromic_site_is_never_flipped`;
  `test_ingest.py::TestVcfIngest::test_grch37_vcf_is_refused`;
  `test_clinvar.py::TestGenotypeAwareness::test_no_call_is_not_reported`;
  `test_artifacts.py::TestImplausibleHomozygote`.
- **Gaps:** strand checks cover the imputation input only. The measured data
  that ClinVar, PharmCAT and the panel read relies on the vendor's strand. The
  strand warnings go to the log, not the report, and the per-SNP quality flags
  from the `snps` library are recorded but not used.
- **Residual:** 3.
- **Action:** put the strand and keep-rate summary in the report's data quality
  section, and use the low-quality flags on the measured path.

### G2. An imputed genotype presented as measured

- **Cause:** imputation fills in genotypes the chip never read. They are
  statistical guesses.
- **Effect:** a guess is treated with the confidence of a reading.
- **Severity / likelihood:** Major. Medium without controls, Very low with them.
- **Controls:**
  - Every genotype carries its origin
    ([`models.py:52`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/models.py#L52-L62)),
    and imputed calls below an R² of 0.8 are dropped
    ([`impute.py:416`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/impute.py#L416-L437)).
  - Pharmacogenomics reads measured data only
    ([`results.py:98`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/results.py#L98-L107)).
  - An imputed finding is graded at most preliminary and never produces a
    confirmatory or family recommendation
    ([`recommend.py:1004`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L1004-L1009)).
  - Imputed findings sit in their own "lower confidence" section with the R²
    shown, and the disclaimer says filled-in genotypes are guesses.
- **Tests:** `test_clinvar.py::TestOriginAndConfidence::test_imputed_finding_is_downgraded`;
  `test_recommend.py::TestClinical::test_imputed_finding_emits_no_confirmatory_or_family_rec`;
  `test_panel.py::test_imputed_pgx_and_carrier_snps_are_refused`;
  `test_report_layout.py::TestEvidenceSeparation`.
- **Residual:** 2. The R² floor is a setting a user can lower.

### G3. A gene the chip cannot read reported as normal

- **Cause:** some pharmacogenes depend on deletions, duplications or hybrid
  genes that a chip cannot see (CYP2D6), or need typing a chip does not do
  (HLA-A, HLA-B). Star-allele callers also assume the reference allele when
  nothing contradicts it.
- **Effect:** "normal metaboliser" printed for someone who is not, and a dose
  chosen on it.
- **Severity / likelihood:** Major. High without controls, Low with them.
- **Controls:**
  - CYP2D6, HLA-A and HLA-B are always refused, even when PharmCAT calls them,
    and always listed as untested
    ([`pgx.py:64`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/pgx.py#L64-L101)).
  - If any position that defines a gene's star alleles was not measured, the
    diplotype, phenotype and advice are cleared
    ([`pgx.py:767`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/pgx.py#L767-L814)).
  - A normal *1/*1 result is never graded as established, and an uncallable
    gene says "Treat this as no result, not as a normal result"
    ([`recommend.py:1312`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L1312-L1351)).
- **Tests:** `test_pgx.py::TestStructurallyUncallableGenes::test_cyp2d6_is_never_given_a_diplotype`;
  `test_pgx_coverage.py::TestRefusal::test_missing_position_refuses_gene`;
  `test_recommend.py::TestPharmacogenomics::test_measured_star1_is_not_established`;
  `test_report_cards.py::TestPharmacogenomicCard::test_uncallable_gene_appears_with_its_reason`.
- **Gap:** if PharmCAT's match data is missing, the coverage audit is skipped
  with a log warning only
  ([`pgx.py:820`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/pgx.py#L820-L827)),
  and an unaudited diplotype looks the same as an audited one on the card.
  Genes PharmCAT does not report at all (CYP2A6, for example) get no row.
  The FHIR export (G12) does not carry this gap: it withholds any call whose
  coverage was not audited as complete (`fhir.exportable`).
- **Residual:** 3.
- **Action:** refuse every diplotype when the audit cannot run, or mark it "not
  audited" on the card.

### G4. A medicine changed without a clinician

- **Cause:** a person reads a pharmacogenomic result and stops, starts or
  changes a medicine on their own.
- **Effect:** loss of treatment effect or an adverse drug reaction.
- **Severity / likelihood:** Major. Medium without controls, Low with them.
- **Controls:**
  - A recommendation is "a conversation or a test, never a dose"
    ([`recommend.py:203`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L194-L221)).
    Every pharmacogenomic item says to raise it with a prescriber or pharmacist
    and ask whether confirmatory testing is warranted first.
  - The pharmacist card says it is not a medical test, gives no dosing advice
    and must not be filed in a clinical record
    ([`card.html.j2:88`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/templates/card.html.j2#L88-L97)).
  - Pharmacogenomic confidence never goes above moderate.
- **Tests:** `test_recommend.py::TestPharmacogenomics::test_advice_defers_to_a_prescriber`;
  `test_recommend.py::TestMedicationRanking::test_matched_action_carries_no_dose_or_change_language`;
  `test_report_cards.py::TestPharmacogenomicCard::test_card_states_no_dose`.
- **Residual:** 3. Accepted. Wording is the only control, and no software can
  stop a person acting on what they read. The wording is tested, repeated on
  every card and points to the safe next step.

### G5. A false pathogenic finding, or false reassurance

- **Cause:** consumer chips misread rare variants often, and ClinVar entries
  vary in strength. A negative result covers only the sites the chip tested.
- **Effect:** anxiety and needless tests from a false positive. Missed
  screening from a false negative read as "all clear".
- **Severity / likelihood:** Considerable. High without controls, Medium with
  them.
- **Controls:**
  - Only pathogenic or likely pathogenic entries with at least two review stars
    are reported by default. Conflicting entries are excluded
    ([`config.py:168`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/config.py#L168-L174)).
  - A very rare heterozygous call carries a note that a misread is more likely
    than a real carrier
    ([`recommend.py:674`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L674-L711)).
  - Every measured finding's action is confirmatory testing in an accredited
    laboratory, with "Do not change anything on the basis of this result alone"
    ([`recommend.py:905`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L905-L909)).
  - A clean result says it "is not a clean bill of health", and carrier
    coverage of zero is never shown as clear.
- **Tests:** `test_clinvar.py::TestFiltering::test_low_star_variant_excluded_by_default`;
  `test_recommend.py::TestClinical::test_confirmation_is_the_action`;
  `test_report_layout.py::TestDisclaimer::test_disclaimer_present_even_with_no_findings`.
- **Residual:** 3. Accepted. Heterozygous calls cannot be checked for
  plausibility from one sample, so the control is the note and the
  confirmatory test.

### G6. A polygenic score misread

- **Cause:** a score built on another ancestry, a score with too few measured
  variants, or a percentile read as an absolute risk.
- **Effect:** false worry or false comfort about a common disease.
- **Severity / likelihood:** Significant. Medium without controls, Low with
  them.
- **Controls:**
  - A score is withheld unless 80% of its weight is covered and 80% was
    actually measured
    ([`models.py:567`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/models.py#L567-L661)).
  - Percentiles are re-derived against the inferred ancestry. A mismatched
    score is capped at moderate confidence, and an unmatched percentile is
    graded "Do not act on this rank"
    ([`recommend.py:1693`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L1693-L1787)).
  - Scores are never graded above preliminary, and the report notes that a
    tail percentile is often a small absolute difference.
- **Tests:** `test_prs.py::TestMafFilledVariantsAreNotCoverage::test_majority_filled_score_is_withheld`;
  `test_prs.py::TestAncestryMismatchConfidence`;
  `test_recommend.py::TestPolygenicCeiling`.
- **Residual:** 2. Unmatched percentiles are still drawn, with a badge.

### G7. Out-of-date reference data

- **Cause:** ClinVar classifications and guidance change.
- **Effect:** a variant reclassified as benign is still reported, or the
  reverse.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:** the PharmCAT image is pinned and the ClinVar file date, PharmCAT
  version and just-prs version are printed on every report and card
  ([`report.html.j2:1056`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/templates/report.html.j2#L1056-L1060)).
  Results older than their input are dropped.
- **Tests:** `test_report_layout.py::TestProvenanceVersions::test_set_versions_appear_on_html_markdown_and_card`;
  `test_clinvar.py::TestClinvarFileDate`.
- **Gaps:** ClinVar is fetched from the rolling file with no checksum
  ([`fetch_reference_data.py:57`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/scripts/fetch_reference_data.py#L57)),
  there is no warning when it is old, and the PGS Catalog release is not
  recorded.
- **Residual:** 2.
- **Action:** warn in the report when ClinVar is more than six months old, and
  record the PGS release.

### G8. Genomic data leaves the machine or is committed

- **Cause:** raw exports, VCFs or reports end up in git, a container image or a
  network request.
- **Effect:** permanent loss of privacy for the person and their relatives.
- **Severity / likelihood:** Major. Medium without controls, Very low with
  them.
- **Controls:**
  - `data/`, `results/`, `profile.json` and genomic file types are gitignored
    and excluded from the Docker build.
  - A pre-commit hook refuses genomic content by what it contains, not only by
    file name
    ([`scripts/hooks/pre-commit`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/scripts/hooks/pre-commit)).
  - Reports make no external requests, and drug label and frequency data are
    bundled, so nothing is looked up per variant.
  - The viewer binds to this machine only. LAN access needs a one-time token
    and serves HTML only
    ([`viewer.py:117`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/viewer.py#L117-L137)).
  - PharmCAT reads the input read-only.
  - The FHIR export carries no name, sample id or file name for real input,
    and the hook refuses a bundle by its content under any file name.
- **Tests:** `test_privacy_hygiene.py::TestPrivacyHygiene`;
  `test_scripts.py::test_hook_blocks_vcf_body`, `test_hook_blocks_findings_json`,
  `test_hook_blocks_a_renamed_fhir_bundle`;
  `test_fhir.py::TestPrivacy`;
  `test_report_layout.py::TestRendering::test_makes_no_external_requests`;
  `test_viewer.py::test_lan_without_token_is_refused`.
- **Gaps:** the content hook is opt-in and CI does not run it. The containers
  keep network access, because remapping and score files are downloaded on
  first use. No genotype is sent, but nothing enforces that at the network
  level.
- **Residual:** 2.
- **Action:** run the content check in CI on every change, including docs-only
  ones. Run PharmCAT with no network.

### G9. Results from the wrong sample or an earlier run

- **Cause:** a swapped file, a relative's export under the wrong name, or a
  re-run that skips a stage and leaves the last run's output in place.
- **Effect:** someone reads another person's findings, or old ones, as their
  own.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:**
  - A recorded sex that disagrees with the genotype is reported as a possibly
    swapped file
    ([`recommend.py:1919`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/recommend.py#L1919-L1974)).
  - Relative comparisons check sex and maternal line and fail closed on a
    mismatch
    ([`relatives.py:35`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/relatives.py#L35-L60)).
  - Pharmacogenomic and imputed results older than the input are dropped
    ([`results.py:110`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/results.py#L110-L187)).
  - The header shows the sample, vendor, file names and analysis date.
- **Tests:** `test_recommend.py::TestSexMismatch`;
  `test_report_ancestry.py::TestFamilyCrossChecks`;
  `test_atomic_writes.py::TestStalePgx::test_pgx_older_than_the_genotyped_vcf_is_dropped`.
- **Gap:** the ClinVar, polygenic, panel, carrier and ancestry outputs are not
  checked for staleness the same way.
- **Residual:** 2.
- **Action:** fingerprint every stage's output against the input it came from.

### G10. A software error gives a wrong report quietly

- **Cause:** a bug that produces plausible output instead of an error.
- **Effect:** any of the above, with no sign that something went wrong.
- **Severity / likelihood:** Considerable. Medium without controls, Low with
  them.
- **Controls:**
  - Only expected stage errors are caught. Programming errors stop the run
    ([`cli.py:175`](https://github.com/bartholomewtj/geneanalysis/blob/66939fc222ed904d68381392298f242c6100a076/src/gene_analyser/cli.py#L175-L184)).
  - Required values raise when missing rather than defaulting to zero, and an
    empty result never overwrites a good one.
  - Writes are atomic. HTML and Markdown reports are tested to agree, and
    rendered reports are linted.
  - About 2,100 tests run in CI with ruff and mypy.
- **Tests:** `test_cli.py::TestTryHelper::test_does_not_swallow_programming_errors`;
  `test_prs.py::TestMissingCoverageFieldsAreLoud`;
  `test_report_markdown.py::TestFormatsAgree`.
- **Gap:** PharmCAT, Beagle and just-prs are faked in tests, so no test runs
  the real tools end to end.
- **Residual:** 2.

### G11. An unwanted finding, or a report about a child

- **Cause:** the report includes APOE and the ACMG secondary-findings genes
  (such as BRCA1) for everyone. Age is checked only to be between 0 and 120.
- **Effect:** distress from a finding the person did not choose to learn, and
  adult-onset results about a child who cannot consent.
- **Severity / likelihood:** Considerable. Medium, with or without controls.
- **Controls:** none specific. The report is run by the person on their own
  data, and the findings come with confirmatory-test advice (G5).
- **Residual:** 3.
- **Action:** make APOE and ACMG secondary findings opt-in, with a plain
  explanation before they are shown. Withhold adult-onset findings when the
  profile age is under 18.

### G12. An exported FHIR result is filed or shown without its context

- **Cause:** `pgx.fhir.json` is machine-readable. A receiving system can import
  it, and can show one Observation on its own, away from the report and its
  disclaimer.
- **Effect:** a consumer-array call is filed or read as an accredited
  laboratory result, or an absent call is read as normal.
- **Severity / likelihood:** Major. High without controls, Very low with them.
- **Controls** (`src/gene_analyser/fhir.py`):
  - Every resource is `preliminary`, never `final`, and the placeholder
    patient says the bundle must not be filed in a clinical record.
  - Every Observation carries its own note: its origin (measured, imputed or
    mixed) and "Not a medical test … Do not file as a laboratory result". The
    report carries the full disclaimer in `conclusion` and a coded note.
  - Refused genes, genes with no diplotype and calls whose star-allele
    coverage was not audited as complete are never exported as results. They
    are named with their reason in a methodology note.
  - Tag SNPs export as a genotype only, never as a therapeutic implication,
    and the value says the gene was not typed.
  - Synthetic input is tagged as test data.
- **Tests:** `test_fhir.py`, including
  `test_an_unaudited_call_is_never_a_result`,
  `test_a_refused_gene_is_never_a_result`,
  `test_every_observation_carries_the_caution_on_its_own`,
  `test_a_tag_snp_is_a_genotype_without_a_therapeutic_implication`. The demo
  bundle validates with 0 errors against Genomics Reporting 3.0.0.
- **Residual:** 2. A receiving system can still strip the notes. Nothing in a
  file can stop that.

## Open actions

| Hazard | Action |
|---|---|
| G11 | Opt-in for APOE and ACMG secondary findings; withhold adult-onset findings for under-18s |
| G3 | Refuse or mark diplotypes when the coverage audit cannot run |
| G1 | Show strand and keep-rate summary in the report; use the low-quality flags on the measured path |
| G8 | Run the content check in CI; run PharmCAT with no network |
| G9 | Fingerprint every stage's output against its input |
| G7 | Warn when ClinVar is over six months old; record the PGS release |

When an action is done, the hazard's controls, tests and residual risk are
updated here in the same pull request.

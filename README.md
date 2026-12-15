# gene-analyser

[![tests](https://github.com/bartholomewtj/geneanalysis/actions/workflows/tests.yml/badge.svg)](https://github.com/bartholomewtj/geneanalysis/actions/workflows/tests.yml)

A local pipeline that turns a consumer DNA export (23andMe, AncestryDNA,
MyHeritage, and similar) into a report: pharmacogenomics, ClinVar-annotated
variants, polygenic scores with ancestry-matched percentiles, and a curated
variant panel. Everything runs on the machine that holds the export. Your
genotypes are never uploaded.

**Live interactive overview:** [Architecture maps and synthetic demo](https://bartholomewtj.github.io/geneanalysis/)

> **This is not a medical test.** Arrays measure a small fraction of the
> genome. Imputed genotypes are statistical guesses, not observations. Do not
> use any finding here to make a health decision without confirmation by an
> accredited laboratory and interpretation by a clinician.

Where the data cannot support an answer, the tool says so: some genes are
refused rather than guessed, uncallable genes are listed as untested, polygenic
scores below coverage floors are withheld rather than footnoted, and ancestry
is gated on coverage rather than a confident-looking posterior.

## How it fits together

Open any map directly in your browser to pan, zoom, and step through guided views (or browse the [live overview](https://bartholomewtj.github.io/geneanalysis/)).

[Runtime (interactive)](https://bartholomewtj.github.io/geneanalysis/archify/runtime.html) — Windows host, Docker, `cli.run`, host PharmCAT, Beagle, just-prs.

![Runtime](docs/archify/runtime.png)

[Pipeline (interactive)](https://bartholomewtj.github.io/geneanalysis/archify/pipeline.html) — ingest → score → annotate → panel → report, then PharmCAT. Scores below the floors are withheld; genes the array cannot see are refused.

![Pipeline](docs/archify/pipeline.png)

[Two genotype artifacts (interactive)](https://bartholomewtj.github.io/geneanalysis/archify/genotypes.html) — raw export vs genotyped VCF vs imputed VCF, and which stage reads which.

![Two genotype artifacts](docs/archify/genotypes.png)

## Look at a demo first

These outputs are built from fake DNA and hosted live on GitHub Pages (with the source files committed under `docs/demo/`):

- **[Live HTML report](https://bartholomewtj.github.io/geneanalysis/demo/report.html)** — the full self-contained report page
- **[Pharmacogenomic card](https://bartholomewtj.github.io/geneanalysis/demo/pgx-card.html)** — printable pharmacogenomic card for a GP or pharmacist
- **[GP summary card](https://bartholomewtj.github.io/geneanalysis/demo/gp-card.html)** — printable carrier / confirmatory card for a GP
- **[Landing-page preview](https://bartholomewtj.github.io/geneanalysis/demo/display-preview.html)** — filled landing-page preview (constructed fixture, not a pipeline run)
- **[Pharmacogenomic FHIR bundle](https://bartholomewtj.github.io/geneanalysis/demo/pgx.fhir.json)** — the same constructed fixture's pharmacogenomic results as an HL7 FHIR R4 Genomics Reporting bundle (see [FHIR export](#fhir-export))
- **[docs/demo/report.md](docs/demo/report.md)** — the same report in GitHub-rendered Markdown

Each carries a synthetic banner. Half the demo report is empty on purpose:
invented rsIDs cannot support scores or ancestry, and five seeded rows are not
enough for PharmCAT to call a diplotype, so those sections withhold rather than
invent results.

## What you get

Output lands in `results/<sample>/`:

| File | What it is |
|---|---|
| `report.html` | Self-contained report. No network requests. |
| `report.md` | Same content, for a terminal or a diff. |
| `pgx-card.html` | Printable medicines card for a GP or pharmacist. |
| `pgx.fhir.json` | The same pharmacogenomic results as an HL7 FHIR R4 bundle ([FHIR export](#fhir-export)). |
| `gp-card.html` | Printable carrier / confirmatory card, when there is something to hand over. |

A section with nothing to say is omitted. HTML folds; markdown is the same
order, flat.

## FHIR export

Whenever the PGx card is written, `report` also writes `pgx.fhir.json`: an HL7
FHIR R4 (4.0.1) `collection` Bundle following the
[HL7 Genomics Reporting Implementation Guide](https://hl7.org/fhir/uv/genomics-reporting/STU3/)
**3.0.0 (STU3)**, package `hl7.fhir.uv.genomics-reporting#3.0.0`.

- One **GenomicReport** (`DiagnosticReport`, LOINC 51969-4) with the
  not-a-medical-test disclaimer in `conclusion` and in a `test-disclaimer`
  coded note.
- Per called gene, a **Genotype** Observation (LOINC 84413-4; the diplotype in
  CPIC/PharmVar star-allele nomenclature; the gene as an HGNC id) and a
  **TherapeuticImplication** Observation carrying the CPIC phenotype (coded to
  the IG's LOINC answers where one matches exactly, such as LA10317-8
  "Intermediate metabolizer", and kept as text where none does) and the
  medicines PharmCAT relates to it.
- Every Observation says in `method.text` whether its genotype was measured
  or imputed. Imputed ones also carry a note.

The card's refusals carry over. Genes the input cannot call (CYP2D6, HLA
typing, incomplete coverage) are **not emitted as results**, even when PharmCAT
printed a diplotype. They are listed by name and reason in a
`test-methodology` note, since the IG has no "not tested" genotype. Chip-tag
proxies (HLA-B\*57:01, MT-RNR1) are exported as a Genotype only, never as a
therapeutic implication. Everything is `preliminary`, not `final`. The patient
is a placeholder: no name, identifier or sample id is exported, and the
receiving system binds the report to its own Patient. UUIDs are derived from
the result, so the same result always gives the same file.

**Scope.** This is an export format, not a clinical integration. It does not
emit dosing recommendations (`MedicationRecommendation` tasks), variant-level
Observations, RxNorm codes for medicines, or a performing organisation, because
no accredited laboratory performed the test. It has been validated with the
official HL7 FHIR Validator on synthetic data only:

```bash
java -jar validator_cli.jar docs/demo/pgx.fhir.json -version 4.0.1 \
    -ig hl7.fhir.uv.genomics-reporting#3.0.0
```

That run gives 0 errors. It gives three kinds of warning, all accepted:
there is no `performer`, the validator's terminology service cannot check
HGNC codes, and a CPIC phenotype with no exact LOINC answer is sent as text
only. `scripts/render_fhir_demo.py` regenerates the demo.

## Setup

### Windows

Docker Desktop is required (`pysam` has no Windows build). The scripts build
the image on first use.

```powershell
.\scripts\install-hooks.ps1
.\scripts\run.ps1 -Fetch jars
.\scripts\run.ps1 -Fetch clinvar
.\scripts\run.ps1 -Fetch maps
.\scripts\run.ps1 -Fetch ancestry
```

`-Fetch panel` is only needed if you will impute (30–50 GB, slow).
`-Fetch clingen` and `-Fetch gnomad-mt` are optional: missing files make the
report say less, never something wrong.

### Linux / macOS

Python 3.13+, [uv](https://docs.astral.sh/uv/), a JRE (Beagle), and Docker
(PharmCAT).

```bash
uv sync
uv run scripts/fetch_reference_data.py --what jars
uv run scripts/fetch_reference_data.py --what clinvar
uv run scripts/fetch_reference_data.py --what maps
uv run scripts/fetch_reference_data.py --what ancestry
export GENE_ANALYSER_BEAGLE_JAR=data/jars/beagle.jar
export GENE_ANALYSER_BREF3_JAR=data/jars/bref3.jar
```

Same optional fetches as above (`clingen`, `gnomad-mt`, `panel`). Reference
data is cached under `data/`.

## Run it

Put your export in `data/raw/` (gitignored). The vendor and assembly are
detected from the file.

**Windows** — one command, including the pharmacogenomic card:

```powershell
.\scripts\analyse.ps1 -File data/raw/AncestryDNA.txt -Sample me `
    -Trait "type 2 diabetes","coronary artery disease"
```

If PowerShell refuses to run scripts:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\analyse.ps1 `
    -File data/raw/AncestryDNA.txt -Sample me -Trait "type 2 diabetes"
```

Try the synthetic file first: `-File examples/demo-sample.txt -Sample demo`.

**Linux / macOS:**

```bash
uv run gene-analyser run genome.txt --sample me --trait "type 2 diabetes"
uv run gene-analyser pharmaco --sample me
uv run gene-analyser report --sample me
```

On Windows, `analyse.ps1` is the path that produces the PGx card. The
container cannot run PharmCAT (no Docker socket inside Docker). `run.ps1 run`
without `analyse.ps1` skips that step unless you pass `--skip-pharmaco` on
purpose.

Useful flags:

- `-Covered` / `--covered` — score the best array-coverable model for every
  PGS Catalog trait, ranked by how far it sits from the median
- `-Pgs PGS000018` / `--pgs` — named score IDs
- `-Impute` / `--impute` — hours, needs the 30–50 GB panel. Scores still come
  from the raw chip; imputation is what lets ancestry-matched percentiles work,
  and adds a weaker clinical tier. On Windows, `-Impute` needs `-Detach -Name …`
- `--clinvar-limited` — also list 1-star ClinVar records in a collapsed block

Stages are resumable on their own (`ingest`, `impute`, `score`, `annotate`,
`pharmaco`, `panel`, `haplogroups`, `report`). `gene-analyser --help` lists them.

## Your DNA stays on this machine

The raw export is never committed or uploaded. Put it in `data/raw/`.
`results/` is gitignored too — the VCFs, JSON, reports and `profile.json` are
as identifying as the input. Genomic data cannot be rotated. It identifies you
permanently, and partially identifies relatives who were never asked.

A pre-commit hook refuses vendor DNA by content, not just by filename:

```powershell
.\scripts\install-hooks.ps1
```

The pipeline does use the network, but only to fetch reference data (ClinVar,
PGS Catalog, assembly maps). Those hosts never receive your genotypes.

**Hand over the PGx or GP card, not the full report.** Print it and give it in
person. `report.html` includes information about relatives who did not consent;
if a clinician needs to see it, keep the printout yourself. Do not send either
file as an unencrypted email attachment, through a consumer chat app, or to a
website that offers to “interpret” it. If you must send a file, encrypt it and
give the password by a different route. The same applies to `pgx.fhir.json`:
it is the PGx card in machine-readable form.

`--relative` compares this sample with another already analysed on the same
machine. Only do that with their agreement; the report then belongs to both of
you.

The clinical risks, which ones the code controls and which are still open, are in the
[hazard log](docs/hazard-log.md).

## Optional

**Profile** — copy `examples/profile.example.json` to
`results/<sample>/profile.json` and add age, sex at birth, and current
medications. All three fields are optional. Medications that match a
pharmacogenomic result are grouped as “current medications”. This file is
health data and is gitignored.

**Lookup** — ask what a finished run says at an rsID, without re-running
stages:

```bash
uv run gene-analyser lookup rs429358 --sample me
```

**Local viewer:**

```powershell
.\scripts\run.ps1 serve --sample demo --port 8001
# http://127.0.0.1:8001
```

Binds loopback. It serves the rendered page only — not VCFs, JSON, or
`profile.json`. `--lan --token <secret>` shares once on a trusted network;
the token is single-use.

**Haplogroups** (ancestry labels only, no health meaning):

```bash
uv run scripts/fetch_reference_data.py --what haplogrep
uv sync --extra yhaplo
uv run gene-analyser haplogroups --sample me
```

## Tests

```bash
uv run pytest                 # Linux / macOS
.\scripts\test.ps1            # Windows (runs in the container)
```

## What it uses

| Stage | Component |
|---|---|
| Ingest | [snps](https://github.com/apriha/snps) |
| Imputation | [Beagle 5.4](https://faculty.washington.edu/browning/beagle/) + 1000 Genomes |
| Scores and ancestry | [just-prs](https://github.com/dna-seq/just-prs) |
| Pharmacogenomics | [PharmCAT](https://github.com/PharmGKB/PharmCAT) |
| Clinical variants | [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) |

Not implemented: lab-test integration, chat/coaching, supplement advice, or
any hosted multi-user deployment. This is a local tool.

## Development history

Built in a private repository from August 2026 and published here as a clean,
public-safe extract on 23 October 2026. That is why this history starts with
one large commit. All changes since then are made here, through pull
requests.

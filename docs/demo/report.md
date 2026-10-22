# Genetic analysis — demo

> **Synthetic demo data: not a real genome.** This report was generated from
> `demo-sample.txt`.
> It is not anybody's DNA, and no finding below is a result about a real person.
> It exists so the pipeline can be demonstrated without a real genome.

> **This is not a medical test.** It reads a consumer genotyping array outside
> an accredited laboratory. Genotyping arrays measure a small fraction of the genome.
> Nothing here should change a health decision without
> confirmation by an accredited clinical laboratory and interpretation by a
> qualified clinician.

| | |
|---|---|
| Sample | `demo` |
| Source | 23andMe |
| Data analysed | 2026-08-31 01:33 UTC |
| Report rendered | 2026-09-04 05:16 UTC |
| Data quality | No sample-quality problems found |

No profile supplied. Add `results/\<sample\>/profile.json` (age, sex at birth, medicines) for medication matching and age-based screening.


> **Only the variants the chip measured were used.** Nothing was filled in from neighbouring DNA. Every clinical finding below was read directly off the chip.

---

## In brief

- 2 carrier findings worth mentioning if you plan a family.

Nothing here is a diagnosis or a reason to start, stop, or change a medicine on your own.

## Look into this

Things to mention — a conversation or a confirmatory test. Not a dose, a supplement, or a scan booked from this report. Quieter results are under Worth knowing.

> Applies to every card in this section: This came from a consumer genotyping array analysed outside an accredited laboratory. It is not a diagnostic result. Carrying a variant classified as pathogenic is not the same as having, or going on to develop, the condition. Penetrance varies widely and is often much lower than the classification suggests.

#### To discuss with a prescriber or clinician

Print the one-page GP card (`gp-card.html`) and take that to a GP — not this whole report.

**Carrier: a haemoglobin disorder** — *curated*

One copy of A, the sickle-cell allele (HbS). Sickle cell trait: a carrier state, relevant to relatives and usually not a personal disease state.

**What to do:** This is carrier status. Mention it if you are planning a family. It does not, on its own, need confirmatory testing or a genetics appointment.

**How sure:** curated · ClinVar 2 stars · 0.057 (gnomAD v4.1 exomes)

<details>
<summary>Details</summary>

Carrier: one copy of a variant in HBB

**Why:** This chip called rs334 as one copy. ClinVar classifies it as Pathogenic (HBB (heterozygous, ClinVar 15333)), with 2 review stars. One copy in HBB is carrier status, not the disease genotype.

**Sources:** ClinVar, NCBI. Review status is ClinVar's own star rating for how well the classification is supported. ncbi.nlm.nih.gov/clinvar
**Record:** `ClinVar 15333`
*On: measured pathogenic call*

</details>

**Carrier: haemochromatosis (iron overload)** — *curated*

You carry one copy of C282Y. About the same chance of iron overload as most people — one copy almost never makes you ill. Mention it if you plan a family. Not a diagnosis.

**What to do:** This is carrier status. Mention it if you are planning a family. It does not, on its own, need confirmatory testing or a genetics appointment.

**How sure:** curated · ClinVar 2 stars · 0.071 (gnomAD v4.1 exomes)

<details>
<summary>Details</summary>

Carrier: one copy of a variant in HFE

**Why:** This chip called rs1800562 as one copy. ClinVar classifies it as Pathogenic/Pathogenic, low penetrance (HFE (heterozygous, ClinVar 9)), with 2 review stars. One copy in HFE is carrier status, not the disease genotype.

**Sources:** ClinVar, NCBI. Review status is ClinVar's own star rating for how well the classification is supported. ncbi.nlm.nih.gov/clinvar
**Record:** `ClinVar 9`
*On: measured pathogenic call*

</details>


## Worth knowing

Labels: **guideline** — A practice guideline covers this. **curated** — Expert database consensus, not a practice guideline. **association** — A population association. Real, but weak for one person. **not a finding** — A gap or a QC note. Not a result to act on.

Real associations, no specific next step this week. Stronger evidence first.
Full tables by topic are further down.

Every recommendation is in the list above.

## Heart, blood and circulation
### HFE — HFE C282Y/H63D compound status

A compound genotype needs blood-test context.

- What the gene does: HFE variants alter iron handling; compound C282Y/H63D status is one genotype combination clinicians may interpret.
- Your genotype: `unresolved`
- What this means for you: HFE compound status could not be determined: rs1799945 not on this chip.
- What the paper found: Adams 2005 reported elevated-ferritin proportions of 37% in men and 20% in women with C282Y/H63D, and a liver-disease OR of 1.65 (1.00–2.73) in men versus no HFE mutation. Non-homozygote genotypes were below the upper reference range except C282Y homozygotes.
- Source: Feder 1996, Nat Genet; Adams 2005, NEJM

*An association, not an instruction.*


### Directly genotyped

Variants the array measured directly, filtered to ClinVar review status of 2 stars or better. Only variants the sample actually carries are listed — matching on position alone would tell a homozygous-reference person they carry a pathogenic variant.

| Variant | Gene | Zygosity | Significance | Inheritance | Population frequency | Stars | Conditions |
|---|---|---|---|---|---|---:|---|
| rs1800562 | HFE | heterozygous | Pathogenic/Pathogenic, low penetrance | not recorded | 0.071 (gnomAD v4.1 exomes) | 2 | Haemochromatosis C282Y |
| | | | | | One copy of C282Y. Carriers rarely develop iron overload; relevant to relatives. | | |

Catalogue: 1 measured, 0 imputed, 26 not on this chip. 1 of the measured ones differed from typical.

| Gene | Finding | Genotype | What it means | Evidence |
|---|---|---|---|---|
| F5 | Factor V Leiden | `0/1` | One copy of factor V Leiden. Associated with higher venous thrombosis risk. | supported |

Catalogue rows describe associations, not actions. They are not recommendations.


## Brain and nervous system
### APOE — APOE haplotype

A well-studied association, not a personal diagnosis.

- What the gene does: APOE helps transport lipids between cells and influences how the brain handles cholesterol and other fats.
- Your genotype: `unresolved`
- What this means for you: APOE could not be determined: rs429358, rs7412 not on this chip.
- What the paper found: Reiman’s 2020 analysis compared APOE haplotypes with e3/e3 in a neuropathologically confirmed group of 5,007 non-Hispanic White participants. The odds ratios were 0.13 (95% CI 0.05–0.36) for e2/e2, 6.13 (5.08–7.41) for e3/e4, and 31.22 (16.59–58.75) for e4/e4; the paper also reported 0.39 for e2/e3 and 2.68 for e2/e4. These were group odds ratios from an autopsy series, not a personal risk or a diagnosis.
- Source: Reiman 2020, Nat Commun; Corder 1993, Science

*An association, not an instruction.*


Catalogue: 0 measured, 0 imputed, 11 not on this chip. 0 of the measured ones differed from typical.

Catalogue rows describe associations, not actions. They are not recommendations.

### For interest only — not health information

| Gene | Finding | Genotype | What it means |
|---|---|---|---|
| BDNF | BDNF Val66Met | `not\_on\_chip` | BDNF Val66Met was not on this chip. |
| COMT | COMT Val158Met | `not\_on\_chip` | COMT Val158Met was not on this chip. |
| OXTR | OXTR rs53576 | `not\_on\_chip` | OXTR rs53576 was not on this chip. |
| HTR2A | HTR2A T102C | `not\_on\_chip` | HTR2A T102C was not on this chip. |
| ANKK1 | DRD2/ANKK1 Taq1A | `not\_on\_chip` | DRD2/ANKK1 Taq1A was not on this chip. |


## Nutrition
### MTHFR — MTHFR C677T/A1298C compound status

A compound result does not change the professional position.

- What the gene does: MTHFR helps process folate-related one-carbon reactions.
- Your genotype: `unresolved`
- What this means for you: MTHFR compound status could not be determined: rs1801133, rs1801131 not on this chip.
- What the paper found: The ACMG practice guideline considered the common MTHFR polymorphisms in the context of homocysteine and thrombophilia testing. It concluded that MTHFR testing should not be ordered for thrombophilia or recurrent pregnancy loss, and that genotype should not change management; a compound result does not turn that guidance into a diagnosis.
- Source: ACMG 2013 practice guideline

*An association, not an instruction.*


Catalogue: 0 measured, 0 imputed, 22 not on this chip. 0 of the measured ones differed from typical.

Catalogue rows describe associations, not actions. They are not recommendations.


## Medicines

### Untested genes

| Gene | Why | Positions on chip | Drugs |
|---|---|---|---|
| ABCG2 | Not enough of this gene was on the chip | — | allopurinol, rosuvastatin |
| CACNA1S | Not enough of this gene was on the chip | — | desflurane, enflurane, halothane, isoflurane, methoxyflurane, sevoflurane and 1 more |
| CFTR | Not enough of this gene was on the chip | — | ivacaftor |
| CYP2B6 | Not enough of this gene was on the chip | — | efavirenz, sertraline |
| CYP2C19 | Not enough of this gene was on the chip | 0 of 33 | abrocitinib, amitriptyline, belzutifan, brivaracetam, carisoprodol, citalopram and 18 more |
| CYP2C9 | Not enough of this gene was on the chip | — | avatrombopag, celecoxib, deuruxolitinib, dronabinol, erdafitinib, flurbiprofen and 13 more |
| CYP2D6 | Needs a dedicated gene test, not this chip | — | acetaminophen / caffeine / dihydrocodeine, amitriptyline, amoxapine, amphetamine, aripiprazole, aripiprazole lauroxil and 57 more |
| CYP3A4 | Not enough of this gene was on the chip | — | quetiapine |
| CYP3A5 | Not enough of this gene was on the chip | — | tacrolimus |
| CYP4F2 | Not enough of this gene was on the chip | — | warfarin |
| DPYD | Not enough of this gene was on the chip | — | capecitabine, flucytosine, fluorouracil, tegafur |
| G6PD | Not enough of this gene was on the chip | — | Ascorbic acid (vitamin C), combinations, Ascorbic acid (vitamin C), plain, articaine / epinephrine, bupivacaine, chloroquine, chlorpropamide and 26 more |
| HLA-A | Needs specialised HLA typing | — | carbamazepine |
| HLA-B | Needs specialised HLA typing | — | abacavir, allopurinol, carbamazepine, flucloxacillin, fosphenytoin, lamotrigine and 3 more |
| IFNL3 | Not enough of this gene was on the chip | — | peginterferon alfa-2a, peginterferon alfa-2b, ribavirin |
| MT-RNR1 | Not enough of this gene was on the chip | — | amikacin, dibekacin, gentamicin, kanamycin, neomycin, netilmicin and 5 more |
| NAT2 | Not enough of this gene was on the chip | — | amifampridine, amifampridine phosphate, hydralazine, isoniazid, procainamide, sulfamethoxazole / trimethoprim and 1 more |
| NUDT15 | Not enough of this gene was on the chip | — | azathioprine, mercaptopurine, thioguanine |
| RYR1 | Not enough of this gene was on the chip | — | desflurane, enflurane, halothane, isoflurane, methoxyflurane, sevoflurane and 1 more |
| SLCO1B1 | Not enough of this gene was on the chip | — | atorvastatin, elagolix, fluvastatin, lovastatin, pitavastatin, pravastatin and 2 more |
| TPMT | Not enough of this gene was on the chip | — | azathioprine, mercaptopurine, thioguanine |
| UGT1A1 | Not enough of this gene was on the chip | — | atazanavir, belinostat, dolutegravir, irinotecan, nilotinib, pazopanib and 2 more |
| VKORC1 | Not enough of this gene was on the chip | — | acenocoumarol, phenprocoumon, warfarin |

A star allele is assigned the reference form when nothing contradicts it, so a diplotype built from the remaining positions would report positions that were never assayed as normal.

<details>
<summary>ABCG2</summary>

PharmCAT returned no call for ABCG2 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CACNA1S</summary>

PharmCAT returned no call for CACNA1S from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CFTR</summary>

PharmCAT returned no call for CFTR from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP2B6</summary>

PharmCAT returned no call for CYP2B6 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP2C19</summary>

33 of the 33 positions that define CYP2C19's star alleles were not observed in this input (rs113934938, rs118203756, rs118203757, and 30 more). The diplotype is withheld. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP2C9</summary>

PharmCAT returned no call for CYP2C9 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP2D6</summary>

CYP2D6 activity depends on gene deletions, duplications and CYP2D7 hybrid alleles. Copy number is not measurable from a genotyping array and cannot be recovered by imputation, so no diplotype is reported. Dedicated CYP2D6 genotyping (long-read or copy-number aware) is required.
</details>

<details>
<summary>CYP3A4</summary>

PharmCAT returned no call for CYP3A4 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP3A5</summary>

PharmCAT returned no call for CYP3A5 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>CYP4F2</summary>

PharmCAT returned no call for CYP4F2 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>DPYD</summary>

PharmCAT returned no call for DPYD from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>G6PD</summary>

PharmCAT returned no call for G6PD from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>HLA-A</summary>

HLA typing requires resolution of a highly polymorphic region that array genotyping does not cover at allele level.
</details>

<details>
<summary>HLA-B</summary>

HLA typing requires resolution of a highly polymorphic region that array genotyping does not cover at allele level. This includes HLA-B\*57:01 (abacavir), HLA-B\*58:01 (allopurinol) and HLA-B\*15:02 (carbamazepine).
</details>

<details>
<summary>IFNL3</summary>

PharmCAT returned no call for IFNL3 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>MT-RNR1</summary>

PharmCAT returned no call for MT-RNR1 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>NAT2</summary>

PharmCAT returned no call for NAT2 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>NUDT15</summary>

PharmCAT returned no call for NUDT15 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>RYR1</summary>

PharmCAT returned no call for RYR1 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>SLCO1B1</summary>

PharmCAT returned no call for SLCO1B1 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>TPMT</summary>

PharmCAT returned no call for TPMT from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>UGT1A1</summary>

PharmCAT returned no call for UGT1A1 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

<details>
<summary>VKORC1</summary>

PharmCAT returned no call for VKORC1 from this input. The positions defining its alleles were not all covered by the array, so no diplotype can be reported. This is an absence of evidence, not evidence of a normal result.
</details>

Catalogue: 0 measured, 0 imputed, 15 not on this chip. 0 of the measured ones differed from typical.

Catalogue rows describe associations, not actions. They are not recommendations.


## Carrier screening
### What this array could see

These are the pathogenic variants ClinVar lists in each gene, and how many of them this array assayed, imputed, or did not cover. Most of them it could not assay. Finding nothing at the **assayed** sites says only that those sites were checked — it says nothing about the rest of the gene. Imputed counts are inferred, not tested. This is not carrier screening.

| Condition | Gene | Inheritance | Assayed / imputed / not covered | Findings |
|---|---|---|---|---:|
| Cystic fibrosis | CFTR | AR | 0 assayed / 0 imputed / 674 not covered (of 674) | 0 |
| Sickle cell disease and beta-thalassaemia | HBB | AR | 1 assayed / 0 imputed / 125 not covered (of 126) | 1 |
| Tay-Sachs disease | HEXA | AR | 0 assayed / 0 imputed / 123 not covered (of 123) | 0 |
| Non-syndromic hearing loss | GJB2 | AR | 0 assayed / 0 imputed / 112 not covered (of 112) | 0 |
| Phenylketonuria | PAH | AR | 0 assayed / 0 imputed / 535 not covered (of 535) | 0 |
| Wilson disease | ATP7B | AR | 0 assayed / 0 imputed / 356 not covered (of 356) | 0 |
| Hereditary haemochromatosis | HFE | AR | 1 assayed / 0 imputed / 10 not covered (of 11) | 1 |
| Spinal muscular atrophy | SMN1 | AR | cannot be called from an array | 0 |
| Gaucher disease | GBA | AR | no variants catalogued at this evidence level | 0 |
| Canavan disease | ASPA | AR | 0 assayed / 0 imputed / 76 not covered (of 76) | 0 |
| Mucolipidosis type IV | MCOLN1 | AR | 0 assayed / 0 imputed / 39 not covered (of 39) | 0 |
| Bloom syndrome | BLM | AR | cannot be called from an array | 0 |
| Fanconi anaemia, group C | FANCC | AR | 0 assayed / 0 imputed / 105 not covered (of 105) | 0 |
| Smith-Lemli-Opitz syndrome | DHCR7 | AR | 0 assayed / 0 imputed / 115 not covered (of 115) | 0 |
| G6PD deficiency | G6PD | XL | 0 assayed / 0 imputed / 81 not covered (of 81) | 0 |
| Alpha-1 antitrypsin deficiency | SERPINA1 | AR | 0 assayed / 0 imputed / 25 not covered (of 25) | 0 |

- **CFTR** — The array carries only a small subset of the pathogenic variants catalogued in this gene.
- **HBB** — The array carries only a small subset of the variants catalogued in this gene.
- **HEXA** — Only variants present on the array can be read in this gene.
- **GJB2** — Only variants present on the array can be read in this gene.
- **PAH** — The array carries very few of the variants catalogued in this gene.
- **ATP7B** — Array coverage of this gene is limited to variants present on the chip.
- **HFE** — Commonly typed HFE variants are covered in the genotype catalogue; other variants are not read here.
- **SMN1** — Carrier status depends on copy number, which an array does not measure.
- **GBA** — Array coverage of this gene is limited and only variants present on the chip can be read.
- **ASPA** — Only variants present on the array can be read in this gene.
- **MCOLN1** — Only variants present on the array can be read in this gene.
- **BLM** — The commonly typed structural variant is generally not assayed by arrays.
- **FANCC** — The array carries only a small subset of the variants catalogued in this gene.
- **DHCR7** — Only variants present on the array can be read in this gene.
- **G6PD** — The array carries only some of the variants reported in this gene.
- **SERPINA1** — Commonly typed variants are often on a chip; rarer variants are not.

### Directly genotyped

Variants the array measured directly, filtered to ClinVar review status of 2 stars or better. Only variants the sample actually carries are listed — matching on position alone would tell a homozygous-reference person they carry a pathogenic variant.

| Variant | Gene | Zygosity | Significance | Inheritance | Population frequency | Stars | Conditions |
|---|---|---|---|---|---|---:|---|
| rs334 | HBB | heterozygous | Pathogenic | not recorded | 0.057 (gnomAD v4.1 exomes) | 2 | Sickle cell (HbS) |
| | | | | | One copy of A, the sickle-cell allele (HbS). Sickle cell trait: a carrier state, relevant to relatives and usually not a personal disease state. | | |

Catalogue: 0 measured, 0 imputed, 15 not on this chip. 0 of the measured ones differed from typical.

Catalogue rows describe associations, not actions. They are not recommendations.


## Ancestry and haplogroups
### Haplogroups — for interest only

A haplogroup is a branch of the human family tree: mitochondrial DNA traces
your mother's mother's line, and the Y chromosome traces your father's
father's line. They are ancestry labels. They say nothing about your health,
and nothing here is a medical finding.

Maternal line (mtDNA): **H2a2a1**, from 15 mitochondrial site(s).

Paternal line (Y): not determined — The inferred sex for this sample is not male, so there is no Y chromosome to type.

*Consumer arrays assay very few mitochondrial and Y positions, so these labels
are broad branches rather than precise ones; a deeper branch would need
sequencing. Called with Haplogrep 3.3.2 (phylotree-rcrs@17.2) and yhaplo 2.1.18.*

## Appendix

<details>
<summary>Data quality</summary>

| | |
|---|---|
| Variants in the export | 5,020 |
| Filled-in DNA | not run — only chip-measured variants |
| Genome build | GRCh38 (guessed from variant positions) |
| Inferred sex | Female |

Mitochondrial calls could not be quality-checked because the haplogroups stage did not run.

### Genetic ancestry

Ancestry could not be inferred. Percentiles below fall back to each score's own reference distribution and are not matched to this sample's ancestry.


No polygenic scores are reportable.

### Scores withheld

**7** scores were computed but withheld. Each is named here with the reason it was withheld, because a gate you cannot see looks like an absence of findings. Reasons include failed coverage floors, a trait that does not apply to the sample's sex, and no reference distribution for the inferred ancestry. No percentile is shown for these: a percentile from a fraction of a score's weight, from mostly population averages, or from a score nobody can grade, is not a percentile.

| Score | Trait | Why withheld |
|---|---|---|
| PGS000125 | Type 2 diabetes (T2D) | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS004225 | Type 2 diabetes | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS000853 | Type 2 diabetes (based on SNPs associated with insulin secretion) | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS000032 | Type 2 diabetes (based on SNPs involved in β-cell function) | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS000033 | Type 2 diabetes (based on SNPs involved in insulin resistance) | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS000852 | Type 2 diabetes (based on SNPs associated with insulin secretion) | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
| PGS000011 | Coronary artery disease | only 0% of its variants were read from this sample rather than filled from population averages (floor 80%) |
#### About this file

QC notes, not findings. Nothing here is a reason to book a test or change a medicine. No action from anything here. Listed so this is not silent.

Mitochondrial calls could not be quality-checked because the haplogroups stage did not run.

- **The file did not label its genome map** — The export did not say which genome map it used, so that was guessed from variant positions (build 37). Everything after that depends on the guess being right.
186 catalogue entries not measured on this chip.
</details>

<details>
<summary>Look up a drug</summary>

This chip called 0 genes, tagged 0, and left 23 untested. Never start, stop or change a dose based on this report.

| Drug | Gene | Status | What this chip showed |
|---|---|---|---|
| abacavir | HLA-B | untested | not called from this array |
| abrocitinib | CYP2C19 | untested | not called from this array |
| acenocoumarol | VKORC1 | untested | not called from this array |
| acetaminophen / caffeine / dihydrocodeine | CYP2D6 | untested | not called from this array |
| allopurinol | ABCG2 | untested | not called from this array |
| allopurinol | HLA-B | untested | not called from this array |
| amifampridine | NAT2 | untested | not called from this array |
| amifampridine phosphate | NAT2 | untested | not called from this array |
| amikacin | MT-RNR1 | untested | not called from this array |
| amitriptyline | CYP2C19 | untested | not called from this array |
| amitriptyline | CYP2D6 | untested | not called from this array |
| amoxapine | CYP2D6 | untested | not called from this array |
| amphetamine | CYP2D6 | untested | not called from this array |
| aripiprazole | CYP2D6 | untested | not called from this array |
| aripiprazole lauroxil | CYP2D6 | untested | not called from this array |
| articaine / epinephrine | G6PD | untested | not called from this array |
| Ascorbic acid (vitamin C), combinations | G6PD | untested | not called from this array |
| Ascorbic acid (vitamin C), plain | G6PD | untested | not called from this array |
| atazanavir | UGT1A1 | untested | not called from this array |
| atomoxetine | CYP2D6 | untested | not called from this array |
| atorvastatin | SLCO1B1 | untested | not called from this array |
| avatrombopag | CYP2C9 | untested | not called from this array |
| azathioprine | NUDT15 | untested | not called from this array |
| azathioprine | TPMT | untested | not called from this array |
| belinostat | UGT1A1 | untested | not called from this array |
| belzutifan | CYP2C19 | untested | not called from this array |
| brexpiprazole | CYP2D6 | untested | not called from this array |
| brivaracetam | CYP2C19 | untested | not called from this array |
| bupivacaine | G6PD | untested | not called from this array |
| capecitabine | DPYD | untested | not called from this array |
| carbamazepine | HLA-A | untested | not called from this array |
| carbamazepine | HLA-B | untested | not called from this array |
| carisoprodol | CYP2C19 | untested | not called from this array |
| carvedilol | CYP2D6 | untested | not called from this array |
| celecoxib | CYP2C9 | untested | not called from this array |
| cevimeline | CYP2D6 | untested | not called from this array |
| chloroquine | G6PD | untested | not called from this array |
| chlorpropamide | G6PD | untested | not called from this array |
| citalopram | CYP2C19 | untested | not called from this array |
| clobazam | CYP2C19 | untested | not called from this array |
| clomipramine | CYP2C19 | untested | not called from this array |
| clomipramine | CYP2D6 | untested | not called from this array |
| clopidogrel | CYP2C19 | untested | not called from this array |
| clozapine | CYP2D6 | untested | not called from this array |
| codeine | CYP2D6 | untested | not called from this array |
| dabrafenib | G6PD | untested | not called from this array |
| dapsone | G6PD | untested | not called from this array |
| darifenacin | CYP2D6 | untested | not called from this array |
| desflurane | CACNA1S | untested | not called from this array |
| desflurane | RYR1 | untested | not called from this array |
| desipramine | CYP2D6 | untested | not called from this array |
| deuruxolitinib | CYP2C9 | untested | not called from this array |
| deutetrabenazine | CYP2D6 | untested | not called from this array |
| dexlansoprazole | CYP2C19 | untested | not called from this array |
| dextromethorphan / quinidine | CYP2D6 | untested | not called from this array |
| dextromethorphan hydrobromide / bupropion hydrochloride | CYP2D6 | untested | not called from this array |
| diazepam | CYP2C19 | untested | not called from this array |
| dibekacin | MT-RNR1 | untested | not called from this array |
| dolutegravir | UGT1A1 | untested | not called from this array |
| donepezil | CYP2D6 | untested | not called from this array |
| doxepin | CYP2C19 | untested | not called from this array |
| doxepin | CYP2D6 | untested | not called from this array |
| dronabinol | CYP2C9 | untested | not called from this array |
| efavirenz | CYP2B6 | untested | not called from this array |
| elagolix | SLCO1B1 | untested | not called from this array |
| eliglustat | CYP2D6 | untested | not called from this array |
| enflurane | CACNA1S | untested | not called from this array |
| enflurane | RYR1 | untested | not called from this array |
| erdafitinib | CYP2C9 | untested | not called from this array |
| escitalopram | CYP2C19 | untested | not called from this array |
| esomeprazole | CYP2C19 | untested | not called from this array |
| fesoterodine | CYP2D6 | untested | not called from this array |
| flecainide | CYP2D6 | untested | not called from this array |
| flibanserin | CYP2C19 | untested | not called from this array |
| flucloxacillin | HLA-B | untested | not called from this array |
| flucytosine | DPYD | untested | not called from this array |
| fluorouracil | DPYD | untested | not called from this array |
| fluoxetine | CYP2D6 | untested | not called from this array |
| fluoxetine / olanzapine | CYP2D6 | untested | not called from this array |
| flurbiprofen | CYP2C9 | untested | not called from this array |
| flutamide | G6PD | untested | not called from this array |
| fluvastatin | CYP2C9 | untested | not called from this array |
| fluvastatin | SLCO1B1 | untested | not called from this array |
| fluvoxamine | CYP2D6 | untested | not called from this array |
| fosphenytoin | CYP2C9 | untested | not called from this array |
| fosphenytoin | HLA-B | untested | not called from this array |
| galantamine | CYP2D6 | untested | not called from this array |
| gefitinib | CYP2D6 | untested | not called from this array |
| gentamicin | MT-RNR1 | untested | not called from this array |
| glimepiride | G6PD | untested | not called from this array |
| glipizide | G6PD | untested | not called from this array |
| glyburide | G6PD | untested | not called from this array |
| haloperidol | CYP2D6 | untested | not called from this array |
| halothane | CACNA1S | untested | not called from this array |
| halothane | RYR1 | untested | not called from this array |
| hydralazine | NAT2 | untested | not called from this array |
| hydrocodone | CYP2D6 | untested | not called from this array |
| hydroxychloroquine | G6PD | untested | not called from this array |
| ibuprofen | CYP2C9 | untested | not called from this array |
| iloperidone | CYP2D6 | untested | not called from this array |
| imipramine | CYP2C19 | untested | not called from this array |
| imipramine | CYP2D6 | untested | not called from this array |
| irinotecan | UGT1A1 | untested | not called from this array |
| isoflurane | CACNA1S | untested | not called from this array |
| isoflurane | RYR1 | untested | not called from this array |
| isoniazid | NAT2 | untested | not called from this array |
| ivacaftor | CFTR | untested | not called from this array |
| kanamycin | MT-RNR1 | untested | not called from this array |
| lamotrigine | HLA-B | untested | not called from this array |
| lansoprazole | CYP2C19 | untested | not called from this array |
| lesinurad | CYP2C9 | untested | not called from this array |
| lidocaine / prilocaine | G6PD | untested | not called from this array |
| lidocaine and tetracaine | G6PD | untested | not called from this array |
| lofexidine | CYP2D6 | untested | not called from this array |
| lornoxicam | CYP2C9 | untested | not called from this array |
| lovastatin | SLCO1B1 | untested | not called from this array |
| mavacamten | CYP2C19 | untested | not called from this array |
| meclizine | CYP2D6 | untested | not called from this array |
| meloxicam | CYP2C9 | untested | not called from this array |
| mepivacaine | G6PD | untested | not called from this array |
| mercaptopurine | NUDT15 | untested | not called from this array |
| mercaptopurine | TPMT | untested | not called from this array |
| methoxyflurane | CACNA1S | untested | not called from this array |
| methoxyflurane | RYR1 | untested | not called from this array |
| methylene blue | G6PD | untested | not called from this array |
| metoclopramide | CYP2D6 | untested | not called from this array |
| metoprolol | CYP2D6 | untested | not called from this array |
| mirabegron | CYP2D6 | untested | not called from this array |
| moviprep | G6PD | untested | not called from this array |
| nalidixic acid | G6PD | untested | not called from this array |
| nateglinide | CYP2C9 | untested | not called from this array |
| nebivolol | CYP2D6 | untested | not called from this array |
| neomycin | MT-RNR1 | untested | not called from this array |
| netilmicin | MT-RNR1 | untested | not called from this array |
| nilotinib | UGT1A1 | untested | not called from this array |
| nitrofurantoin | G6PD | untested | not called from this array |
| nortriptyline | CYP2D6 | untested | not called from this array |
| oliceridine | CYP2D6 | untested | not called from this array |
| omeprazole | CYP2C19 | untested | not called from this array |
| ondansetron | CYP2D6 | untested | not called from this array |
| oxcarbazepine | HLA-B | untested | not called from this array |
| oxymetazoline and tetracaine | G6PD | untested | not called from this array |
| pantoprazole | CYP2C19 | untested | not called from this array |
| paromomycin | MT-RNR1 | untested | not called from this array |
| paroxetine | CYP2D6 | untested | not called from this array |
| pazopanib | HLA-B | untested | not called from this array |
| pazopanib | UGT1A1 | untested | not called from this array |
| peginterferon alfa-2a | IFNL3 | untested | not called from this array |
| peginterferon alfa-2b | IFNL3 | untested | not called from this array |
| pegloticase | G6PD | untested | not called from this array |
| perphenazine | CYP2D6 | untested | not called from this array |
| phenprocoumon | VKORC1 | untested | not called from this array |
| phenytoin | CYP2C9 | untested | not called from this array |
| phenytoin | HLA-B | untested | not called from this array |
| pimozide | CYP2D6 | untested | not called from this array |
| piroxicam | CYP2C9 | untested | not called from this array |
| pitavastatin | SLCO1B1 | untested | not called from this array |
| pitolisant | CYP2D6 | untested | not called from this array |
| plazomicin | MT-RNR1 | untested | not called from this array |
| pravastatin | SLCO1B1 | untested | not called from this array |
| primaquine | CYP2D6 | untested | not called from this array |
| primaquine | G6PD | untested | not called from this array |
| procainamide | NAT2 | untested | not called from this array |
| propafenone | CYP2D6 | untested | not called from this array |
| propranolol | CYP2D6 | untested | not called from this array |
| protriptyline | CYP2D6 | untested | not called from this array |
| quetiapine | CYP3A4 | untested | not called from this array |
| rabeprazole | CYP2C19 | untested | not called from this array |
| raltegravir | UGT1A1 | untested | not called from this array |
| rasburicase | G6PD | untested | not called from this array |
| ribavirin | IFNL3 | untested | not called from this array |
| ribostamycin | MT-RNR1 | untested | not called from this array |
| risperidone | CYP2D6 | untested | not called from this array |
| ropivacaine | G6PD | untested | not called from this array |
| rosuvastatin | ABCG2 | untested | not called from this array |
| rosuvastatin | SLCO1B1 | untested | not called from this array |
| sacituzumab govitecan | UGT1A1 | untested | not called from this array |
| seladelpar | CYP2C9 | untested | not called from this array |
| sertraline | CYP2B6 | untested | not called from this array |
| sertraline | CYP2C19 | untested | not called from this array |
| sevoflurane | CACNA1S | untested | not called from this array |
| sevoflurane | RYR1 | untested | not called from this array |
| simvastatin | SLCO1B1 | untested | not called from this array |
| siponimod | CYP2C9 | untested | not called from this array |
| sodium ascorbate | G6PD | untested | not called from this array |
| sodium nitrite | G6PD | untested | not called from this array |
| streptomycin | MT-RNR1 | untested | not called from this array |
| succinylcholine | CACNA1S | untested | not called from this array |
| succinylcholine | RYR1 | untested | not called from this array |
| sulfamethoxazole / trimethoprim | NAT2 | untested | not called from this array |
| sulfasalazine | G6PD | untested | not called from this array |
| sulfasalazine | NAT2 | untested | not called from this array |
| tacrolimus | CYP3A5 | untested | not called from this array |
| tafenoquine | G6PD | untested | not called from this array |
| tamoxifen | CYP2D6 | untested | not called from this array |
| tamsulosin | CYP2D6 | untested | not called from this array |
| tegafur | DPYD | untested | not called from this array |
| tenoxicam | CYP2C9 | untested | not called from this array |
| tetrabenazine | CYP2D6 | untested | not called from this array |
| thioguanine | NUDT15 | untested | not called from this array |
| thioguanine | TPMT | untested | not called from this array |
| thioridazine | CYP2D6 | untested | not called from this array |
| tobramycin | MT-RNR1 | untested | not called from this array |
| tolazamide | G6PD | untested | not called from this array |
| tolbutamide | G6PD | untested | not called from this array |
| tolterodine | CYP2D6 | untested | not called from this array |
| toluidine blue | G6PD | untested | not called from this array |
| tramadol | CYP2D6 | untested | not called from this array |
| trimipramine | CYP2C19 | untested | not called from this array |
| trimipramine | CYP2D6 | untested | not called from this array |
| tropisetron | CYP2D6 | untested | not called from this array |
| valbenazine | CYP2D6 | untested | not called from this array |
| venlafaxine | CYP2D6 | untested | not called from this array |
| viloxazine | CYP2D6 | untested | not called from this array |
| voriconazole | CYP2C19 | untested | not called from this array |
| vortioxetine | CYP2D6 | untested | not called from this array |
| warfarin | CYP2C9 | untested | not called from this array |
| warfarin | CYP4F2 | untested | not called from this array |
| warfarin | VKORC1 | untested | not called from this array |
| zuclopenthixol | CYP2D6 | untested | not called from this array |

</details>

<details>
<summary>How this report was made</summary>

- Genome build: GRCh38 (guessed from variant positions, not labelled in the file)
- Variants in the export: 5,020
- Filled-in DNA: not run, so no DR2 floor was applied — every finding was read off the chip.
- Ancestry could not be inferred.

```bash
gene-analyser run <export.txt> --sample <name> --skip-imputation --trait "<trait>"
```

Every stage writes a JSON artifact to `results/<sample>/`, so each can be re-run
independently and this document regenerated from them. The same command works
for 23andMe, AncestryDNA, MyHeritage, FamilyTreeDNA, LivingDNA and the other
formats the `snps` library recognises.
</details>

*Polygenic scores: PGS Catalog via just-prs. Clinical variants: ClinVar.
Pharmacogenomics: PharmCAT/CPIC. Catalogue: in-repo panel. Versions: just-prs 0.7.7. ClinVar 2026-07-28. PharmCAT 3.4.0. This report is for personal education and is not medical advice.*
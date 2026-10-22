"""Runtime configuration: filesystem layout, external tool locations, QC thresholds."""

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .models import MIN_ANCESTRY_COVERAGE, MIN_MEASURED_FRACTION

# Autosomes only. Beagle handles X separately (ploidy differs) and the consumer-array
# PRS/ClinVar/PGx surfaces we report on are autosomal, so X/Y/MT are carried through
# ingest for provenance but excluded from imputation.
AUTOSOMES: tuple[str, ...] = tuple(str(i) for i in range(1, 23))

# Mitochondrial sample-level QC floors (issue #229). Literature-derived
# defaults, not tuned on any analysed sample: relative to PhyloTree a true
# genome carries roughly zero to three private mutations, so more than 3 (or
# more than 1 amino-acid changing one) reads as platform noise rather than a
# finding. Named constants so the parser defaults and `Settings` cannot drift.
DEFAULT_MT_PRIVATE_MUTATION_FLOOR = 3
DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR = 1

# Report-side calibration for measured heterozygous calls at very rare allele
# frequencies (issue #230). One order above the approximate array per-call
# error rate the plausibility check documents — below it, a misread is more
# likely than a real carrier call, so the report says so. This is a display
# and ordering threshold only; it never alters annotation, artifact
# classification, evidence grade, or retention.
DEFAULT_RARE_HET_AF = 1e-4


class Settings(BaseSettings):
    """Configuration, overridable by `GENE_ANALYSER_*` env vars or a local `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="GENE_ANALYSER_", env_file=".env", extra="ignore"
    )

    # --- Filesystem layout -------------------------------------------------
    data_dir: Path = Field(
        default=Path("data"),
        description="Reference data: panels, ClinVar, genetic maps, JARs. Gitignored.",
    )
    results_dir: Path = Field(
        default=Path("results"),
        description="Per-sample analysis artifacts. Gitignored.",
    )

    # --- External tools ----------------------------------------------------
    java_bin: str = "java"
    bcftools_bin: str = "bcftools"
    docker_bin: str = "docker"
    pharmcat_image: str = "pgkb/pharmcat:3.4.0"
    beagle_jar: Path | None = None
    bref3_jar: Path | None = None
    haplogrep_jar: Path | None = None
    haplogrep_tree: str = Field(
        default="phylotree-rcrs@17.2",
        description=(
            "Installed Haplogrep tree id. rCRS because every artifact this "
            "pipeline produces is rCRS-based (GRCh38 chrM is rCRS, and so is "
            "GRCh37 MT). The tree is a plugin fetched once by "
            "scripts/fetch_reference_data.py; classify reads it from disk and "
            "makes no network call."
        ),
    )
    haplogrep_memory_gb: int = 4
    yhaplo_bin: str = "yhaplo"

    # --- Imputation --------------------------------------------------------
    beagle_memory_gb: int = Field(
        default=8, description="-Xmx for Beagle. Below ~8G, large chromosomes thrash."
    )
    impute_threads: int = 4
    min_dr2: float = Field(
        default=0.8,
        description=(
            "Minimum Beagle dosage-r2 to retain an imputed site. 0.8 is the "
            "conventional floor; lowering it inflates variant counts with noise."
        ),
    )
    reference_panel: str = Field(
        default="1000g", description="Reference panel id passed to just-prs."
    )
    ancestry_consensus_panels: tuple[str, ...] = Field(
        default=(),
        description=(
            "Extra ancestry panels fused with `reference_panel` into one "
            "consensus super-population (issue #98). Extra panels are opt-in "
            "and default to empty until a panel is measured to vote on this chip "
            "(#27, #191). Each panel is inferred separately and gated on its own "
            "coverage; the posteriors of those that clear the gate are fused by "
            "just-prs's product-of-experts. A configured panel that cannot clear "
            "`min_ancestry_coverage` is named as dropped rather than left silent. "
            "Percentiles and imputation still use `reference_panel` alone: this "
            "changes which super-population is inferred, never which reference "
            "distribution a percentile is read from."
        ),
    )

    # --- Polygenic scores --------------------------------------------------
    min_weight_mass_coverage: float = Field(
        default=0.8,
        description=(
            "Minimum fraction of a score's total absolute effect-weight mass that "
            "must be covered by matched variants. Preferred over raw variant match "
            "rate: a score can match 95% of variants yet miss the few that carry "
            "most of the signal."
        ),
    )
    min_measured_fraction: float = Field(
        default=MIN_MEASURED_FRACTION,
        description=(
            "Minimum fraction of a score's variants that must be read from the "
            "sample rather than filled from population frequency. Separate from "
            "weight-mass coverage on purpose: a MAF-filled variant is counted as "
            "matched and carries its full weight, so PGS003333 reported 100% "
            "weight-mass coverage on a real 677K array with 633,255 of its "
            "1,088,415 variants (58%) filled. Filled variants contribute the "
            "average person's genotype, so a majority-filled score is closer to "
            "a population mean than to this person. Lowering this shows more "
            "scores; it does not raise their confidence, which is capped "
            "independently at the same default (`PRSFinding.confidence`)."
        ),
    )
    ld_proxy_min_r2: float = 0.8
    prs_disagreement_percentiles: float = Field(
        default=20.0,
        description="Percentile gap required to show two models for one trait.",
    )
    min_ancestry_coverage: float = Field(
        default=MIN_ANCESTRY_COVERAGE,
        description=(
            "Minimum fraction of the ancestry model's sites that must be observed "
            "before a call is used. Deliberately far above just-prs's own 0.2 "
            "floor: unobserved sites are mean-imputed, which shrinks the "
            "projection toward the reference centroid, and the centroid sits "
            "inside the most diffuse cluster. A 677K array covers 26% of the "
            "1000g model and lands outside every superpopulation cluster while "
            "reporting posterior 1.00, so the posterior cannot be the gate. "
            "Calibrated 2026-08-07 by scripts/calibrate_ancestry_coverage.py "
            "(200 reference samples, 40 per superpopulation, masked to ten "
            "coverage levels): label recovery is 0.98 at observed coverage "
            "0.78 (EUR the weak point at 0.90) and 1.00 from 0.88 up, but "
            "0.895 at 0.68 and 0.595 at 0.29 — where EUR and EAS recover at "
            "0.00 while the mean posterior reads 0.88. The first level a 0.8 "
            "gate admits measured 1.00 across every superpopulation, so the "
            "provisional value survived measurement unchanged. Lowering it "
            "below 0.78 is contradicted by evidence, not merely unmeasured. "
            "The self-match caveat those figures carried (the masked samples "
            "are the KNN model's own training set, so a sample's own "
            "reference point can vote for itself — issue #61) was measured "
            "directly by the leave-one-out re-run of 2026-08-11 (issue #84, "
            "same 200 samples): inflation is 0.005 at observed coverage 0.78 "
            "(raw 0.980 vs leave-one-out 0.975) and 0.000 at every other "
            "level, with the harness reproducing just-prs's own answers at "
            "1.00 throughout. Both columns hold 1.00 from observed coverage "
            "0.88 up. The gate is therefore confirmed by unbiased "
            "measurement, and lowering it below 0.78 remains contradicted by "
            "evidence."
        ),
    )

    # --- ClinVar -----------------------------------------------------------
    clinvar_min_review_stars: int = Field(
        default=2,
        description=(
            "Minimum ClinVar review status, in stars. 2 = 'criteria provided, "
            "multiple submitters, no conflicts' or better."
        ),
    )
    clinvar_limited: bool = Field(
        default=False,
        description="Also collect 1-star pathogenic ClinVar records as limited evidence.",
    )
    rare_het_af: float = Field(
        default=DEFAULT_RARE_HET_AF,
        description=(
            "Report-side calibration for a measured heterozygous call whose "
            "population allele frequency falls below this: the report states "
            "that at such a frequency a misread is more likely than a real "
            "carrier call, and confirmatory items sort common-before-rare. "
            "One order above the array per-call error rate the plausibility "
            "check documents. Purely a reporting threshold — it does not "
            "alter annotation, artifact classification, evidence grade, or "
            "retention. Strict comparison: exactly this frequency counts as "
            "common."
        ),
    )

    # --- Mitochondrial QC --------------------------------------------------
    mt_private_mutation_floor: int = Field(
        default=DEFAULT_MT_PRIVATE_MUTATION_FLOOR,
        description=(
            "A sample whose mitochondrial reads carry more unexplained (private) "
            "mutations against its called haplogroup than this is flagged noisy, "
            "and its measured MT clinical calls are set aside as probable "
            "artifacts (issue #229). Literature-derived default — a true genome "
            "carries roughly zero to three — not tuned on any analysed sample. "
            "Strict comparison: exactly this many stays 'ok'."
        ),
    )
    mt_private_nonsynonymous_floor: int = Field(
        default=DEFAULT_MT_PRIVATE_NONSYNONYMOUS_FLOOR,
        description=(
            "A sample carrying more amino-acid changing private mitochondrial "
            "mutations than this is flagged noisy (issue #229). Literature-derived "
            "default, not tuned on any analysed sample. Strict comparison: "
            "exactly this many stays 'ok'."
        ),
    )

    # --- Derived paths -----------------------------------------------------
    @property
    def panel_dir(self) -> Path:
        return self.data_dir / "panels" / self.reference_panel

    @property
    def maps_dir(self) -> Path:
        return self.data_dir / "maps"

    @property
    def clinvar_vcf(self) -> Path:
        return self.data_dir / "clinvar" / "clinvar.grch38.vcf.gz"

    @property
    def clingen_table(self) -> Path:
        """ClinGen gene-disease validity CSV. Optional: when the file is
        absent, inheritance is 'unknown' everywhere and every stage behaves
        exactly as it did before issue #243."""
        return self.data_dir / "clingen" / "clingen.gene-validity.csv"

    @property
    def gnomad_af_table(self) -> Path:
        return self.data_dir / "gnomad" / "gnomad.af.clinvar.grch38.tsv.gz"

    @property
    def gnomad_mt_vcf(self) -> Path:
        """gnomAD v3.1 mitochondrial sites VCF. Optional: when the file is
        absent there is no MT frequency evidence and homoplasmic calls behave
        exactly as they did before issue #244."""
        return self.data_dir / "gnomad" / "gnomad.mt.grch38.vcf.gz"

    def sample_dir(self, sample_id: str) -> Path:
        return self.results_dir / sample_id

    def panel_bref3(self, chrom: str) -> Path:
        return self.panel_dir / f"chr{chrom}.bref3"

    def panel_vcf(self, chrom: str) -> Path:
        return self.panel_dir / f"chr{chrom}.vcf.gz"

    def genetic_map(self, contig: str) -> Path:
        """Locate the PLINK map for a contig, named as the input VCF names it.

        Takes the contig as it appears in the file Beagle will read, not a bare
        chromosome number, because Beagle requires the map's chrom field to match
        the VCF's. The upstream archive ships both conventions in sibling
        directories, each file named for the chrom field it carries:

            no_chr_in_chrom_field/plink.chr21.GRCh38.map      chrom field "21"
            chr_in_chrom_field/plink.chrchr21.GRCh38.map      chrom field "chr21"

        Reading `plink.chr{contig}.GRCh38.map` off the *contig* rather than the
        chromosome number is what makes one template cover both. This previously
        pointed at `maps_dir` directly, where `extractall` never puts anything,
        so the map was silently never found and every imputation ran on a
        constant recombination rate.
        """
        subdir = (
            "chr_in_chrom_field"
            if contig.startswith("chr")
            else "no_chr_in_chrom_field"
        )
        return self.maps_dir / subdir / f"plink.chr{contig}.GRCh38.map"


class MissingToolError(RuntimeError):
    """An external binary or JAR required for a stage is not available."""


def require_binary(name: str, hint: str) -> str:
    """Resolve an external binary, failing with an actionable message."""
    resolved = shutil.which(name)
    if resolved is None:
        raise MissingToolError(f"Required tool {name!r} not found on PATH. {hint}")
    return resolved


def require_file(path: Path | None, what: str, hint: str) -> Path:
    """Resolve a required reference file, failing with an actionable message."""
    if path is None or not path.exists():
        raise MissingToolError(
            f"{what} not found"
            + (f" at {path}" if path is not None else "")
            + f". {hint}"
        )
    return path


settings = Settings()

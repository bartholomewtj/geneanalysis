"""Tests for `_concat`, which merges per-chromosome imputation output, and for
which parts `impute()` feeds it.

Every per-chromosome filtered VCF declares exactly one contig — its own — so
in each part every record's contig index (rid) is 0. The old `_concat` copied
the header from the first part and wrote the other parts' records without
translating them, so rid 0 was reinterpreted against the first part's header
and all 22 chromosomes' records came out labelled chr1.

The first full-genome merge caught it only by luck: chr2's first position was
lower than chr1's last, so tabix refused the index. Had the positions happened
to ascend, the file would have indexed cleanly and scored a genome whose
variants were all on the wrong chromosomes. The tests below use the
ascending-position shape for exactly that reason.

`TestASubsetRunKeepsTheGenomeWideArtifact` covers issue #63: a subset
`impute()` run (`--chromosomes 21`) must not shrink `imputed.grch38.vcf.gz`
and `imputation_qc.json` to only the chromosomes it was asked for. Every
downstream consumer (`cli._ancestry_source`, `annotate`, `load_result`) reads
those two paths and has no way to tell they became partial.
"""

from __future__ import annotations

from pathlib import Path

import pysam
import pytest

from gene_analyser import impute as impute_stage
from gene_analyser.config import Settings
from gene_analyser.impute import _concat
from gene_analyser.models import ChromosomeImputationQC, ImputationQC
from tests.conftest import write_vcf


def part(tmp_path: Path, contig: str, positions: list[int]) -> Path:
    """A per-chromosome filtered VCF as `filter_by_dr2` writes it: one contig."""
    return write_vcf(
        tmp_path / f"{contig}.filtered.vcf.gz",
        [
            {"chrom": contig, "pos": pos, "ref": "C", "alt": "T", "gt": (0, 1)}
            for pos in positions
        ],
        contigs=(contig,),
    )


def read_sites(vcf: Path) -> list[tuple[str, int]]:
    with pysam.VariantFile(str(vcf)) as vin:
        return [(rec.contig, rec.pos) for rec in vin]


def test_concat_keeps_each_parts_contig(tmp_path: Path) -> None:
    # Positions ascend across parts on purpose: with the rid bug this merges
    # into a tabix-valid file where every record claims the first contig.
    parts = [
        part(tmp_path, "chr21", [100, 200]),
        part(tmp_path, "chr22", [300]),
    ]
    out = tmp_path / "merged.vcf.gz"
    _concat(parts, out)

    assert read_sites(out) == [("chr21", 100), ("chr21", 200), ("chr22", 300)]


def test_concat_output_header_declares_all_contigs(tmp_path: Path) -> None:
    parts = [
        part(tmp_path, "chr21", [100]),
        part(tmp_path, "chr22", [300]),
    ]
    out = tmp_path / "merged.vcf.gz"
    _concat(parts, out)

    with pysam.VariantFile(str(out)) as vin:
        assert set(vin.header.contigs) == {"chr21", "chr22"}


def test_concat_is_indexed_and_queryable(tmp_path: Path) -> None:
    parts = [
        part(tmp_path, "chr21", [100]),
        part(tmp_path, "chr22", [300]),
    ]
    out = tmp_path / "merged.vcf.gz"
    _concat(parts, out)

    assert out.with_name(out.name + ".tbi").exists()
    with pysam.VariantFile(str(out)) as vin:
        assert [rec.pos for rec in vin.fetch("chr22")] == [300]


def test_failed_concat_leaves_nothing_at_the_final_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The recurring bug class (#39): an artifact written in place survives a
    # failure and later runs treat it as complete. A merge that dies must not
    # leave anything at the path `score` prefers.
    parts = [part(tmp_path, "chr21", [100])]
    out = tmp_path / "merged.vcf.gz"

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("simulated index failure")

    monkeypatch.setattr(pysam, "tabix_index", boom)
    with pytest.raises(OSError):
        _concat(parts, out)

    assert not out.exists()
    assert not out.with_name(out.name + ".tbi").exists()


def cached_chrom(
    work: Path, chrom: str, positions: list[int], retained: int | None = None
) -> Path:
    """A completed chromosome as a previous run left it: filtered VCF + sidecar."""
    filtered = write_vcf(
        work / f"chr{chrom}.filtered.vcf.gz",
        [
            {"chrom": f"chr{chrom}", "pos": p, "ref": "C", "alt": "T", "gt": (0, 1)}
            for p in positions
        ],
        contigs=(f"chr{chrom}",),
    )
    (work / f"chr{chrom}.qc.json").write_text(
        ChromosomeImputationQC(
            chrom=chrom,
            sites_input=10,
            sites_conformed=7,
            sites_dropped_conform=3,
            sites_imputed=len(positions) + 1,
            sites_retained=retained if retained is not None else len(positions),
            dropped_low_dr2=1,
            dropped_no_dr2=0,
            dropped_symbolic=0,
        ).model_dump_json()
    )
    return filtered


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


@pytest.fixture
def work(settings: Settings) -> Path:
    w = settings.sample_dir("s") / "imputation"
    w.mkdir(parents=True, exist_ok=True)
    return w


@pytest.fixture
def genotyped(tmp_path: Path) -> Path:
    return write_vcf(tmp_path / "genotyped.grch38.vcf.gz", [])


class TestASubsetRunKeepsTheGenomeWideArtifact:
    """Issue #63: a subset `impute()` run must not shrink the genome-wide
    artifact to only the chromosomes it was asked for. Left unfixed, a
    one-chromosome `imputed.grch38.vcf.gz` is indistinguishable from a
    genome-wide one to every downstream consumer, which then presents a
    single chromosome's worth of data as the whole imputed genome.
    """

    def test_chromosomes_outside_the_request_stay_in_the_merge(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "21", [100, 200])
        cached_chrom(work, "22", [300])

        merged, _ = impute_stage.impute(
            genotyped, "s", settings, chromosomes=("21",)
        )

        with pysam.VariantFile(str(merged)) as vin:
            assert set(vin.header.contigs) == {"chr21", "chr22"}
            sites = [(rec.contig, rec.pos) for rec in vin]
        assert sites == [("chr21", 100), ("chr21", 200), ("chr22", 300)]

    def test_the_qc_artifact_still_covers_every_cached_chromosome(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "21", [100, 200])
        cached_chrom(work, "22", [300])

        impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        qc_path = settings.sample_dir("s") / "imputation_qc.json"
        qc = ImputationQC.model_validate_json(qc_path.read_text())
        assert {c.chrom for c in qc.chromosomes} == {"21", "22"}
        assert qc.total_retained == 3

    def test_a_carried_chromosome_is_marked_as_cached(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "21", [100, 200])
        cached_chrom(work, "22", [300])

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        chr22 = next(c for c in qc.chromosomes if c.chrom == "22")
        assert chr22.from_cache is True
        assert chr22.reconciles is True

    def test_the_merge_is_in_genomic_order_not_glob_order(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "1", [100])
        cached_chrom(work, "2", [200])
        cached_chrom(work, "10", [300])

        merged, _ = impute_stage.impute(genotyped, "s", settings, chromosomes=("1",))

        with pysam.VariantFile(str(merged)) as vin:
            seen: list[str] = []
            for rec in vin:
                if rec.contig not in seen:
                    seen.append(rec.contig)
        assert seen == ["chr1", "chr2", "chr10"]

    def test_a_carried_chromosome_without_a_sidecar_reports_unknown_not_zero(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "21", [100])
        cached_chrom(work, "22", [200])
        (work / "chr22.qc.json").unlink()

        _, qc = impute_stage.impute(genotyped, "s", settings, chromosomes=("21",))

        chr22 = next(c for c in qc.chromosomes if c.chrom == "22")
        assert chr22.sites_input is None
        assert chr22.reconciles is None
        assert chr22.sites_retained == 1

    def test_a_partial_filtered_file_is_not_carried_in(
        self, genotyped: Path, settings: Settings, work: Path
    ) -> None:
        cached_chrom(work, "21", [100])
        (work / "chr22.filtered.partial.vcf.gz").write_bytes(b"not a real vcf")

        merged, qc = impute_stage.impute(
            genotyped, "s", settings, chromosomes=("21",)
        )

        with pysam.VariantFile(str(merged)) as vin:
            assert set(vin.header.contigs) == {"chr21"}
        assert "22" not in {c.chrom for c in qc.chromosomes}

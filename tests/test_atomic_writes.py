"""Tests for issue #66: atomic stage JSON writes, and stale `pgx.json`.

Part A: every stage JSON write goes through `atomicio`, which lands the
content under a `.partial` sibling and renames it over the destination, so a
process killed mid-write never leaves a truncated file at the real path.

Part C: `pgx.json` records no provenance of its own, so `cli.load_result`
falls back to mtime ordering against the VCF `pharmaco` would read today, and
drops it as stale rather than folding a previous run's diplotypes into a
fresh report.
"""

from __future__ import annotations

import builtins
import io
import json
import os
from pathlib import Path

import pytest

from gene_analyser import atomicio, cli
from gene_analyser import report as report_stage
from gene_analyser.models import PgxFinding, Provenance


class Killed(RuntimeError):
    """Stands in for the process dying mid-write."""


@pytest.fixture
def kill_writing(monkeypatch):
    """Kill the process part-way through writing files whose name matches.

    Deliberately implementation-agnostic: it patches `open` itself, so it
    fires whether the code under test calls `Path.write_text` (which resolves
    through `io.open`) or opens a temp file by hand (`builtins.open`). That is
    what makes the mutation test meaningful -- reintroducing the bug must make
    these tests fail, not skip.
    """
    real_open = builtins.open
    targets: list[str] = []

    def fake_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if any(t in str(file) for t in targets) and "w" in mode:

            class _Half:
                def __init__(self, fh):
                    self._fh = fh

                def write(self, text):
                    self._fh.write(text[: len(text) // 2])
                    self._fh.flush()
                    raise Killed(f"killed while writing {file}")

                def __getattr__(self, name):
                    return getattr(self._fh, name)

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self._fh.close()
                    return False

            return _Half(handle)
        return handle

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(io, "open", fake_open)
    return targets


@pytest.fixture
def sample_dir(tmp_path: Path, monkeypatch) -> Path:
    """Point the CLI's module-level settings at a temporary results directory."""
    monkeypatch.setattr(cli.settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(cli.settings, "results_dir", tmp_path / "results")
    out = cli.settings.sample_dir("s")
    out.mkdir(parents=True)
    return out


def touch_vcf(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_bytes(b"")
    return path


def write_provenance(directory: Path) -> None:
    (directory / "provenance.json").write_text(
        Provenance(sample_id="s", source="23andMe", snp_count=1000).model_dump_json()
    )


# --- (a) interrupted writes never leave a truncated file at the final path ---


class TestInterruptedWrites:
    def test_interrupted_write_leaves_the_destination_untouched(
        self, tmp_path, kill_writing
    ):
        p = tmp_path / "prs.json"
        p.write_text("original")
        kill_writing.append("prs.json")

        with pytest.raises(Killed):
            atomicio.write_text(p, "brand new content")

        assert p.read_text() == "original"

    def test_interrupted_write_creates_no_destination_when_there_was_none(
        self, tmp_path, kill_writing
    ):
        p = tmp_path / "prs.json"
        kill_writing.append("prs.json")

        with pytest.raises(Killed):
            atomicio.write_text(p, "brand new content")

        assert not p.exists()

    def test_a_partial_file_may_be_left_behind_but_is_not_the_artifact(
        self, tmp_path, kill_writing
    ):
        p = tmp_path / "prs.json"
        kill_writing.append("prs.json")

        with pytest.raises(Killed):
            atomicio.write_text(p, "brand new content")

        partial = p.with_name(p.name + ".partial")
        assert partial.exists()
        assert len(partial.read_text()) > 0
        assert not p.exists()

    def test_a_successful_write_replaces_the_old_content(self, tmp_path):
        p = tmp_path / "prs.json"
        p.write_text("old")

        atomicio.write_text(p, "new")

        assert p.read_text() == "new"

    def test_no_partial_file_survives_a_successful_write(self, tmp_path):
        p = tmp_path / "prs.json"

        atomicio.write_text(p, "new")

        assert not p.with_name(p.name + ".partial").exists()

    def test_write_models_round_trips(self, tmp_path):
        p = tmp_path / "pgx.json"
        findings = [
            PgxFinding(gene="CYP2D6"),
            PgxFinding(gene="CYP2C19", diplotype="*1/*2"),
        ]

        atomicio.write_models(p, findings)

        stored = json.loads(p.read_text())
        assert stored == [f.model_dump(mode="json") for f in findings]

    def test_the_temp_file_sits_beside_the_destination(self, tmp_path, kill_writing):
        nested = tmp_path / "results" / "s"
        nested.mkdir(parents=True)
        p = nested / "prs.json"
        kill_writing.append("prs.json")

        with pytest.raises(Killed):
            atomicio.write_text(p, "new")

        partial = p.with_name(p.name + ".partial")
        assert partial.exists()
        assert partial.parent == p.parent


# --- (c) a stale pgx.json is treated as absent ------------------------------


class TestStalePgx:
    def _write_pgx(self, out: Path) -> None:
        atomicio.write_models(
            out / "pgx.json", [PgxFinding(gene="CYP2D6", diplotype="*1/*1")]
        )

    def test_pgx_older_than_the_genotyped_vcf_is_dropped(self, sample_dir):
        write_provenance(sample_dir)
        self._write_pgx(sample_dir)
        vcf = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(pgx_path, ns=(now, now))
        os.utime(vcf, ns=(now + 1_000_000_000, now + 1_000_000_000))

        result = cli.load_result("s", cli.settings)
        assert result.pgx == []

    def test_the_drop_is_logged(self, sample_dir, caplog):
        write_provenance(sample_dir)
        self._write_pgx(sample_dir)
        vcf = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(pgx_path, ns=(now, now))
        os.utime(vcf, ns=(now + 1_000_000_000, now + 1_000_000_000))

        with caplog.at_level("WARNING"):
            cli.load_result("s", cli.settings)

        assert any(
            "stale" in r.message.lower() and "pgx.json" in r.message
            for r in caplog.records
        )

    def test_fresh_pgx_is_kept(self, sample_dir):
        write_provenance(sample_dir)
        vcf = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")
        self._write_pgx(sample_dir)

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(vcf, ns=(now, now))
        os.utime(pgx_path, ns=(now + 1_000_000_000, now + 1_000_000_000))

        result = cli.load_result("s", cli.settings)
        assert len(result.pgx) == 1
        assert result.pgx[0].gene == "CYP2D6"

    def test_equal_timestamps_count_as_fresh(self, sample_dir):
        write_provenance(sample_dir)
        vcf = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")
        self._write_pgx(sample_dir)

        now = 1_700_000_000_000_000_000
        os.utime(vcf, ns=(now, now))
        os.utime(sample_dir / "pgx.json", ns=(now, now))

        result = cli.load_result("s", cli.settings)
        assert len(result.pgx) == 1

    def test_staleness_ignores_imputed_vcf(self, sample_dir):
        write_provenance(sample_dir)
        self._write_pgx(sample_dir)
        imputed = touch_vcf(sample_dir, "imputed.grch38.vcf.gz")

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(pgx_path, ns=(now, now))
        os.utime(imputed, ns=(now + 1_000_000_000, now + 1_000_000_000))

        result = cli.load_result("s", cli.settings)
        assert len(result.pgx) == 1

    def test_staleness_is_measured_against_the_vcf_pharmaco_would_use(self, sample_dir):
        write_provenance(sample_dir)
        genotyped = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")
        self._write_pgx(sample_dir)
        imputed = touch_vcf(sample_dir, "imputed.grch38.vcf.gz")

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(genotyped, ns=(now, now))
        os.utime(pgx_path, ns=(now + 1_000_000_000, now + 1_000_000_000))
        # Imputed is newer than pgx, but pgx is measured against genotyped (which is older, so fresh).
        os.utime(imputed, ns=(now + 2_000_000_000, now + 2_000_000_000))

        result = cli.load_result("s", cli.settings)
        assert len(result.pgx) == 1

    def test_no_vcf_at_all_leaves_pgx_alone(self, sample_dir):
        write_provenance(sample_dir)
        self._write_pgx(sample_dir)

        result = cli.load_result("s", cli.settings)
        assert len(result.pgx) == 1

    def test_the_report_says_the_stage_did_not_run(
        self, sample_dir, tmp_path, monkeypatch
    ):
        write_provenance(sample_dir)
        self._write_pgx(sample_dir)
        vcf = touch_vcf(sample_dir, "genotyped.grch38.vcf.gz")

        pgx_path = sample_dir / "pgx.json"
        now = 1_700_000_000_000_000_000
        os.utime(pgx_path, ns=(now, now))
        os.utime(vcf, ns=(now + 1_000_000_000, now + 1_000_000_000))

        result = cli.load_result("s", cli.settings)
        markdown = report_stage.render_markdown(result, cli.settings)

        assert "The pharmacogenomics stage did not run." in markdown

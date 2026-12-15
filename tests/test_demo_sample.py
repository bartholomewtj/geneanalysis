"""Tests for the synthetic demo export (issue #68).

Everything here is synthetic: scripts/make_demo_sample.py generates
examples/demo-sample.txt from a fixed seed and a hard-coded table, with no
network and no read of data/ or results/. These tests never read anything but
that generated file and the committed copy under examples/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from make_demo_sample import (  # noqa: E402
    DEMO_MARKER,
    SEEDED_ROWS,
    write_demo_sample,
)

from gene_analyser import ingest  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
COMMITTED = REPO_ROOT / "examples" / "demo-sample.txt"
HOOK = REPO_ROOT / "scripts" / "hooks" / "pre-commit"


def _data_rows(text: str) -> list[tuple[str, str, str, str]]:
    rows = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rsid, chrom, pos, genotype = line.split("\t")
        rows.append((rsid, chrom, pos, genotype))
    return rows


def test_generator_is_deterministic(tmp_path: Path):
    a = write_demo_sample(tmp_path / "a.txt")
    b = write_demo_sample(tmp_path / "b.txt")
    assert a.read_bytes() == b.read_bytes()


def test_committed_file_matches_a_fresh_generation(tmp_path: Path):
    assert COMMITTED.exists(), (
        "examples/demo-sample.txt is missing. Generate it with "
        "`python scripts/make_demo_sample.py`, then rebuild the image "
        "(`docker build -t gene-analyser:local .`) -- the container reads the "
        "baked copy."
    )
    fresh = write_demo_sample(tmp_path / "fresh.txt")
    assert fresh.read_bytes() == COMMITTED.read_bytes(), (
        "examples/demo-sample.txt is stale. Regenerate with "
        "`python scripts/make_demo_sample.py`, then rebuild the image "
        "(`docker build -t gene-analyser:local .`) -- the container reads the "
        "baked copy."
    )


def test_first_line_is_the_marker():
    first_line = COMMITTED.read_text(encoding="ascii").splitlines()[0]
    assert first_line.startswith(DEMO_MARKER)


def test_file_is_ascii_and_lf_only():
    data = COMMITTED.read_bytes()
    assert all(b < 128 for b in data), "demo file must be ASCII-only"
    assert b"\r" not in data, "demo file must use LF line endings only"
    assert data.endswith(b"\n"), "demo file must end with a trailing newline"


def test_hook_and_generator_agree_on_the_marker():
    hook_text = HOOK.read_text(encoding="utf-8")
    assert DEMO_MARKER in hook_text, (
        "scripts/hooks/pre-commit's demo exemption must match "
        "make_demo_sample.DEMO_MARKER verbatim -- they have drifted apart."
    )


def test_ingest_and_generator_agree_on_the_marker():
    """The third copy of the same string.

    make_demo_sample.py is stdlib-only on purpose -- it has to run on the
    Windows host, which has none of the project's dependencies -- so it cannot
    import ingest.SYNTHETIC_MARKER, and ingest cannot import it back without
    src/ depending on scripts/. Three literals, one test holding them together.

    Drift here is silent in the worst direction: ingest would stop setting
    provenance.synthetic, the banner would vanish from the rendered artifacts,
    and the only visible symptom would be the pre-commit hook refusing the
    committed demo files for reasons that look unrelated.
    """
    assert ingest.SYNTHETIC_MARKER == DEMO_MARKER


def test_snps_recognises_the_vendor():
    # ingest.detect_vendor does not exist; _read_snps is the function that
    # raises IngestError on an unrecognized file, so calling it successfully
    # *is* the vendor-detection check.
    result = ingest._read_snps(COMMITTED)
    assert result.source == "23andMe"


def test_assembly_is_grch37(tmp_path: Path):
    # Copy into tmp_path first so `snps` has no chance to scribble a cache
    # directory into the repo.
    copy = tmp_path / "demo-sample.txt"
    shutil.copyfile(COMMITTED, copy)
    assert ingest.detect_assembly(copy) == "GRCh37"


def test_seeded_genotypes_are_present():
    rows = {
        rsid: (chrom, pos, genotype)
        for rsid, chrom, pos, genotype in _data_rows(COMMITTED.read_text())
    }
    for rsid, chrom, pos, genotype in SEEDED_ROWS:
        assert rsid in rows, f"{rsid} missing from the demo file"
        assert rows[rsid] == (chrom, str(pos), genotype)


def test_file_reads_like_an_export():
    text = COMMITTED.read_text(encoding="ascii")
    rows = _data_rows(text)

    assert len(rows) > 1000

    rsids = [r[0] for r in rows]
    assert len(rsids) == len(set(rsids)), "duplicate rsIDs in the demo file"

    positions = [(r[1], r[2]) for r in rows]
    assert len(positions) == len(set(positions)), (
        "duplicate (chrom, pos) in the demo file"
    )

    allowed_chroms = {str(i) for i in range(1, 23)} | {"X", "MT"}
    chroms_seen = {r[1] for r in rows}
    assert chroms_seen <= allowed_chroms
    assert "Y" not in chroms_seen

    by_chrom: dict[str, list[int]] = {}
    for _, chrom, pos, _ in rows:
        by_chrom.setdefault(chrom, []).append(int(pos))
    for chrom, positions_list in by_chrom.items():
        assert positions_list == sorted(positions_list), (
            f"positions not ascending on chr{chrom}"
        )

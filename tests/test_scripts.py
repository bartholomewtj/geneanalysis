"""Guards on the non-Python entry points: the PowerShell scripts and the git
pre-commit hook.

The PowerShell scripts cannot be exercised by pytest — they run on the host,
outside the container the suite runs in — so what is checked there is the
property that broke them silently: encoding.

The pre-commit hook *can* be exercised: it accepts file paths as positional
arguments (see scripts/hooks/pre-commit), which lets it run against synthetic
fixtures without a real git repository or staging area, neither of which the
test container has.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).parent.parent / "scripts").glob("*.ps1"))
REPO_ROOT = Path(__file__).parent.parent
HOOK = REPO_ROOT / "scripts" / "hooks" / "pre-commit"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from make_demo_sample import DEMO_MARKER  # noqa: E402


def test_scripts_exist():
    assert SCRIPTS, "no PowerShell scripts found to check"


def test_test_ps1_checks_stray_mounts_before_docker():
    """Issue #179: the Windows suite runner must fail before docker if a
    previous Git Bash run left *;C directories at the repo root.
    """
    text = (REPO_ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    assert "check_stray_mounts.ps1" in text
    check_at = text.index("check_stray_mounts.ps1")
    docker_at = text.index("docker run")
    assert check_at < docker_at
    assert "$LASTEXITCODE" in text[check_at:docker_at]


def test_stray_mount_check_script_fails_loudly_and_does_not_delete():
    text = (REPO_ROOT / "scripts" / "check_stray_mounts.ps1").read_text(
        encoding="utf-8"
    )
    assert "EndsWith(';C')" in text
    assert "Git Bash" in text
    assert "MSYS_NO_PATHCONV=1" in text
    assert "Remove-Item" not in text
    assert "$ErrorActionPreference = 'Stop'" not in text


def test_operator_env_disables_msys_path_conversion():
    """Factory agents inherit this env; without it a Git Bash docker -v
    run recreates the *;C directories (issue #179).
    """
    path = REPO_ROOT / "adws" / "adw_modules" / "utils.py"
    if not path.exists():
        pytest.skip("adws/ is not mounted into the container")
    text = path.read_text(encoding="utf-8")
    assert 'env["MSYS_NO_PATHCONV"] = "1"' in text


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_powershell_scripts_are_ascii(script: Path):
    """Non-ASCII punctuation makes Windows PowerShell 5.1 misparse the file.

    5.1 reads a UTF-8 file with no BOM as ANSI. An em dash is three UTF-8 bytes,
    and the third (0x94) is a right double quotation mark in CP1252 — which
    PowerShell honours as a string terminator. An em dash inside a double-quoted
    string therefore ends it early, and the script fails to parse with an error
    pointing at a completely unrelated line.

    That is exactly what happened to `analyse.ps1`: one em dash in a progress
    message, and the whole script was unrunnable while looking perfectly fine.
    Writing the file with a BOM would also fix it, but staying ASCII does not
    depend on every future editor preserving one.
    """
    text = script.read_text(encoding="utf-8")
    offenders = {
        (i, line.strip())
        for i, line in enumerate(text.splitlines(), start=1)
        if any(ord(ch) > 127 for ch in line)
    }
    assert not offenders, (
        f"{script.name} contains non-ASCII characters on lines "
        f"{sorted(i for i, _ in offenders)}. Use '--' for an em dash, "
        f"straight quotes for smart quotes."
    )


def test_report_lint_source_is_ascii():
    """The lint script is run on real reports locally; keep the source ASCII
    so a Windows editor cannot smuggle a smart quote into a rule id.
    """
    path = REPO_ROOT / "scripts" / "report_lint.py"
    path.read_bytes().decode("ascii")


def test_report_lint_prints_no_content_on_a_known_violation(tmp_path: Path):
    """A violating line holding a sentinel must not appear in stdout or stderr."""
    script = REPO_ROOT / "scripts" / "report_lint.py"
    report = tmp_path / "report.md"
    report.write_text(
        "\n".join(
            [
                "# Cover",
                "",
                "## Look into this",
                "",
                "### Glued ZZSENTINELZZ",
                "headline on the next line, no blank",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(report)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "R12-HYGIENE" in proc.stdout
    assert "ZZSENTINELZZ" not in proc.stdout
    assert "ZZSENTINELZZ" not in proc.stderr


# --- pre-commit hook -------------------------------------------------------
#
# All fixture data below is synthetic: made-up rsIDs, positions and gene
# names. Never real genotypes.


def run_hook(
    cwd: Path, *names: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    """Run the hook against explicit file paths, relative to cwd.

    Exit 0 means the hook allowed the content; exit 1 means it refused it.
    """
    full_env = None
    if env is not None:
        import os

        full_env = {**os.environ, **env}
    return subprocess.run(
        ["sh", str(HOOK), *names],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=full_env,
    )


def _write(tmp_path: Path, name: str, content: str) -> str:
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return name


def _synthetic_vcf_lines(n: int) -> list[str]:
    """n tab-separated VCF-shaped data lines with made-up positions/rsIDs."""
    lines = []
    for i in range(n):
        pos = 100_000 + i
        rsid = f"rs{900000 + i}"
        lines.append(f"chr1\t{pos}\t{rsid}\tA\tG\t.\tPASS\t.\tGT\t0/1")
    return lines


def _synthetic_vendor_export(*, marked: bool) -> str:
    """A file shaped like a consumer export: header plus 60 genotype rows.

    60 is above the hook's 50-row threshold, so this is refused unless the demo
    exemption applies. Nothing here is real -- every rsID, position and
    genotype is made up.
    """
    lines = []
    if marked:
        # Built from the imported constant, not a copied literal: a hardcoded
        # marker here would silently stop matching if DEMO_MARKER were ever
        # reworded, and the wrong-path refusal tests below would then pass
        # vacuously -- refused for a stale marker rather than for the path.
        lines.append(f"{DEMO_MARKER} -- test copy of the demo header")
    else:
        lines.append("# This data file generated by 23andMe at: some fake time")
    lines.append("# rsid\tchromosome\tposition\tgenotype")
    for i in range(60):
        lines.append(f"rs{800000 + i}\t1\t{100_000 + i}\tAG")
    return "\n".join(lines) + "\n"


def test_hook_exists_and_is_posix_sh():
    text = HOOK.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "#!/bin/sh"
    assert "git diff --cached" in text
    assert '/*";C"' in text
    assert "MSYS_NO_PATHCONV=1" in text
    assert "Git Bash" in text


def test_hook_allows_ordinary_files(tmp_path: Path):
    py = _write(tmp_path, "helper.py", "def add(a, b):\n    return a + b\n")
    md = _write(tmp_path, "README.md", "# Project notes\n\nNothing here.\n")
    result = run_hook(tmp_path, py, md)
    assert result.returncode == 0, result.stderr


def test_hook_blocks_stray_git_bash_mount_dirs(tmp_path: Path):
    """Issue #179: Git Bash rewrites Docker -v mounts into <name>;C dirs.

    Match the pattern, not a hardcoded list of the seven known names. The
    hook must not delete them.
    """
    (tmp_path / "misc;C").mkdir()
    (tmp_path / "src;C").mkdir()
    py = _write(tmp_path, "ok.py", "x = 1\n")
    result = run_hook(tmp_path, py)
    assert result.returncode == 1
    assert "misc;C" in result.stderr
    assert "src;C" in result.stderr
    assert "Git Bash" in result.stderr
    assert "MSYS_NO_PATHCONV=1" in result.stderr
    assert (tmp_path / "misc;C").is_dir()
    assert (tmp_path / "src;C").is_dir()


def test_hook_does_not_treat_a_semicolon_c_file_as_a_mount_dir(tmp_path: Path):
    """Docker creates directories. A file with the same shape is not this bug."""
    (tmp_path / "src;C").write_text("not a directory\n", encoding="utf-8")
    py = _write(tmp_path, "ok.py", "x = 1\n")
    result = run_hook(tmp_path, py)
    assert result.returncode == 0, result.stderr


def test_hook_ignores_nested_semicolon_c_dirs(tmp_path: Path):
    """The accident lands at the repo root, not under src/ or tests/."""
    (tmp_path / "sub" / "src;C").mkdir(parents=True)
    py = _write(tmp_path, "ok.py", "x = 1\n")
    result = run_hook(tmp_path, py)
    assert result.returncode == 0, result.stderr


def test_hook_allows_the_genome_panel_catalogue(tmp_path: Path):
    """Public variant YAML is not a sample. Rule C would refuse 100+ rsIDs."""
    rows = "".join(
        f"- id: rs{1_000_000 + i}\n  name: variant {i}\n" for i in range(120)
    )
    name = _write(tmp_path, "src/gene_analyser/catalogue/heart_blood.yaml", rows)
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


def test_hook_still_blocks_a_dense_rsid_dump_elsewhere(tmp_path: Path):
    rows = "".join(f"see rs{1_000_000 + i} in the notes\n" for i in range(120))
    name = _write(tmp_path, "notes.md", rows)
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_blocks_vcf_body(tmp_path: Path):
    header = "##fileformat=VCFv4.2\n"
    body = "\n".join(_synthetic_vcf_lines(30))
    name = _write(tmp_path, "notes.txt", header + body + "\n")
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_blocks_vcf_body_without_header(tmp_path: Path):
    body = "\n".join(_synthetic_vcf_lines(30))
    name = _write(tmp_path, "notes.txt", body + "\n")
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_allows_a_few_vcf_lines_in_a_doc(tmp_path: Path):
    body = "\n".join(_synthetic_vcf_lines(3))
    content = f"Example VCF lines for the docs:\n\n{body}\n"
    name = _write(tmp_path, "example.md", content)
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "payload",
    [
        dict(pgs_id="PGS000001", percentile=42, weight_mass_coverage=0.91),
        dict(zygosity="het", diplotype="*1/*4", clinical_significance="benign"),
        dict(rsid="rs123456", ancestry_used="AMR", measured_fraction=0.85),
    ],
    ids=["prs-shaped", "pgx-shaped", "clinical-shaped"],
)
def test_hook_blocks_findings_json(tmp_path: Path, payload: dict):
    name = _write(tmp_path, "notes.txt", json.dumps(payload))
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_blocks_a_renamed_fhir_bundle(tmp_path: Path):
    from gene_analyser import fhir

    bundle = {
        "resourceType": "Bundle",
        "entry": [
            {
                "resource": {
                    "meta": {"profile": [fhir.PROFILE_GENOTYPE]},
                    "subject": fhir.PLACEHOLDER_SUBJECT,
                }
            }
        ],
    }
    name = _write(tmp_path, "notes.json", json.dumps(bundle))
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert "FHIR genomics bundle" in result.stderr


def test_hook_allows_a_doc_that_only_cites_the_ig(tmp_path: Path):
    from gene_analyser import fhir

    name = _write(tmp_path, "notes.md", f"Profiled against {fhir.PROFILE_GENOTYPE}.\n")
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


def test_hook_blocks_rendered_report_html(tmp_path: Path):
    content = (
        "<html><body><h1>Genetic analysis</h1>"
        "<p>Confirmation by an accredited clinical laboratory is required.</p>"
        "</body></html>"
    )
    name = _write(tmp_path, "output.html", content)
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_blocks_rendered_report_markdown(tmp_path: Path):
    content = (
        "# Genetic analysis\n\n"
        "Confirm any finding with an accredited clinical laboratory.\n"
    )
    name = _write(tmp_path, "output.md", content)
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_allows_doc_quoting_one_report_signature(tmp_path: Path):
    content = "# Genetic analysis\n\nA discussion of the report format, nothing clinical here.\n"
    name = _write(tmp_path, "design-notes.md", content)
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "filename", ["prs.json", "haplogroups.json", "panel.json", "pgx.fhir.json"]
)
def test_hook_blocks_artifact_filename(tmp_path: Path, filename: str):
    name = _write(tmp_path, filename, "")
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_blocks_profile_json(tmp_path: Path):
    """Issue #44: profile.json is health data (age, sex, medications). Content
    inspection cannot help here -- it looks like ordinary JSON -- so the
    filename rule in Rule A is the whole defence."""
    name = _write(tmp_path, "profile.json", '{"age": 40, "medications": ["metformin"]}')
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_allows_the_example_profile(tmp_path: Path):
    """examples/profile.example.json is a different basename from profile.json,
    so Rule A does not refuse it."""
    name = _write(
        tmp_path,
        "profile.example.json",
        '{"age": 47, "sex_at_birth": "female", "medications": ["escitalopram 10mg"]}',
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 0


def test_hook_blocks_pdf(tmp_path: Path):
    path = tmp_path / "card.pdf"
    path.write_bytes(
        b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\nsome bytes that are not real PDF structure\n"
    )
    result = run_hook(tmp_path, "card.pdf")
    assert result.returncode == 1
    assert "card.pdf" in result.stderr


def test_hook_blocks_gzipped_vcf(tmp_path: Path):
    import gzip

    header = "##fileformat=VCFv4.2\n"
    body = "\n".join(_synthetic_vcf_lines(30))
    raw = (header + body + "\n").encode("utf-8")
    path = tmp_path / "blob.bin"
    path.write_bytes(gzip.compress(raw))
    result = run_hook(tmp_path, "blob.bin")
    assert result.returncode == 1
    assert "blob.bin" in result.stderr


def test_hook_blocks_dense_rsids(tmp_path: Path):
    rsids = " ".join(f"rs{700000 + i}" for i in range(200))
    name = _write(tmp_path, "ids.txt", rsids + "\n")
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_override_env_allows_commit(tmp_path: Path):
    header = "##fileformat=VCFv4.2\n"
    body = "\n".join(_synthetic_vcf_lines(30))
    name = _write(tmp_path, "notes.txt", header + body + "\n")
    result = run_hook(tmp_path, name, env={"ALLOW_GENOMIC_COMMIT": "1"})
    assert result.returncode == 0, result.stderr
    assert "WARNING" in result.stderr


@pytest.mark.parametrize(
    "relpath",
    [
        "tests/conftest.py",
        "src/gene_analyser/templates/report.html.j2",
        "src/gene_analyser/templates/report.md.j2",
        "src/gene_analyser/templates/card.html.j2",
        "scripts/hooks/pre-commit",
        "src/gene_analyser/catalogue/PROVENANCE.md",
    ],
)
def test_hook_allows_repo_files_that_look_genomic(relpath: str):
    path = REPO_ROOT / relpath
    if not path.exists():
        pytest.skip(f"{relpath} not present in this mount")
    result = run_hook(REPO_ROOT, relpath)
    assert result.returncode == 0, result.stderr


def test_hook_allows_the_committed_demo_sample():
    """The one deliberately vendor-shaped file that must get through: exact
    path, marker at the start of line 1.
    """
    result = run_hook(REPO_ROOT, "examples/demo-sample.txt")
    assert result.returncode == 0, result.stderr


def test_hook_refuses_an_unmarked_file_at_the_demo_path(tmp_path: Path):
    """This is the test the marker condition exists for: right path, no
    marker, still refused.
    """
    (tmp_path / "examples").mkdir()
    name = _write(
        tmp_path, "examples/demo-sample.txt", _synthetic_vendor_export(marked=False)
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_marked_file_at_another_path(tmp_path: Path):
    """This is the test the path condition exists for: right marker, wrong
    path, still refused.
    """
    (tmp_path / "examples").mkdir()
    name = _write(
        tmp_path, "examples/other-sample.txt", _synthetic_vendor_export(marked=True)
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_an_oversized_marked_file_at_the_demo_path(tmp_path: Path):
    """The marker alone must never be sufficient. A real export is 600K+ rows
    against the demo's ~5K, so the exemption carries a line ceiling; above it
    the file falls through to the ordinary content rules even with the right
    marker at the right path.
    """
    (tmp_path / "examples").mkdir()
    rows = "\n".join(f"rs{800000 + i}\t1\t{100_000 + i}\tAG" for i in range(12_000))
    content = (
        f"{DEMO_MARKER} -- oversized synthetic fixture\n"
        f"# rsid\tchromosome\tposition\tgenotype\n{rows}\n"
    )
    name = "examples/demo-sample.txt"
    (tmp_path / name).write_text(content, encoding="utf-8")
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_marked_demo_file_in_a_subdirectory(tmp_path: Path):
    """Guards against the exact-path match being loosened into a glob."""
    (tmp_path / "docs" / "examples").mkdir(parents=True)
    name = _write(
        tmp_path, "docs/examples/demo-sample.txt", _synthetic_vendor_export(marked=True)
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


# --- The committed demo artifacts under docs/demo/ -------------------------

DEMO_ARTIFACTS = [
    "docs/demo/report.html",
    "docs/demo/report.md",
    "docs/demo/pgx-card.html",
    "docs/demo/gp-card.html",
    "docs/demo/display-preview.html",
    "docs/demo/pgx.fhir.json",
]

# Exported from the constructed preview result rather than a pipeline run over
# demo-sample.txt, so the hook keys their exemption on the preview label.
PREVIEW_ARTIFACTS = {"docs/demo/display-preview.html", "docs/demo/pgx.fhir.json"}


def _synthetic_report(
    *, banner: bool = True, provenance: bool = True, preview: bool = False
) -> str:
    """A file shaped like a rendered report: heading plus the disclaimer line.

    That pair is what Rule E refuses, and the basename is what Rule A refuses,
    so this is blocked unless the docs/demo/ exemption applies. Nothing here is
    real.
    """
    lines = ["<!doctype html>", "<html><body>"]
    if banner:
        lines.append("<div><strong>Synthetic demo data: not a real genome.</strong>")
        lines.append("This report was generated from a fake export.</div>")
    lines.append("<h1>Genetic analysis</h1>")
    if provenance:
        if preview:
            lines.append("<p>constructed preview (not a pipeline run)</p>")
        else:
            lines.append("<p>Generated by gene-analyser from demo-sample.txt.</p>")
    else:
        lines.append("<p>Generated by gene-analyser from AncestryDNA.txt.</p>")
    lines.append("<p>needs confirmation by an accredited clinical laboratory</p>")
    lines.append("</body></html>")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("relpath", DEMO_ARTIFACTS)
def test_hook_allows_the_committed_demo_artifacts(tmp_path: Path, relpath: str):
    """The exemption doing its job: right path, banner, demo provenance."""
    is_preview = relpath in PREVIEW_ARTIFACTS
    name = _write(tmp_path, relpath, _synthetic_report(preview=is_preview))
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("relpath", DEMO_ARTIFACTS)
def test_hook_allows_the_real_committed_artifacts(relpath: str):
    """The fixtures above are hand-built; this runs the hook on the actual
    committed files.

    Without it a template edit could drop the banner and nothing would fail --
    the fixtures would keep passing while the real artifacts quietly became
    uncommittable, discovered only by whoever next tried to regenerate them.

    Skipped locally: docs/ is not one of the four directories the container
    mounts, so the files are simply absent there. CI checks out the whole
    repository and runs it for real.
    """
    if not (REPO_ROOT / relpath).exists():
        pytest.skip(f"{relpath} not present in this mount")
    result = run_hook(REPO_ROOT, relpath)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("relpath", DEMO_ARTIFACTS)
def test_committed_demo_artifacts_use_lf_endings(relpath: str):
    """The pipeline writes these with LF from inside the container.

    Checked out with CRLF on Windows, regenerating them produces a whole-file
    diff containing no content change -- which trains you to stop reading the
    diff, and hides a real change when one does arrive. `.gitattributes`
    pins `docs/demo/*` to LF for the same reason it pins the demo export; this
    is the test that notices if that rule is dropped or the files are committed
    from a tree it did not cover.

    Skipped locally: docs/ is not mounted into the test container.
    """
    path = REPO_ROOT / relpath
    if not path.exists():
        pytest.skip(f"{relpath} not present in this mount")
    assert b"\r\n" not in path.read_bytes(), (
        f"{relpath} has CRLF line endings; .gitattributes should pin docs/demo/* to LF"
    )


@pytest.mark.parametrize("relpath", DEMO_ARTIFACTS)
def test_hook_refuses_an_unbannered_artifact_at_a_demo_path(
    tmp_path: Path, relpath: str
):
    """This is the test the banner condition exists for: right path, no banner.

    A real report copied to docs/demo/report.html has exactly this shape.
    """
    is_preview = relpath in PREVIEW_ARTIFACTS
    name = _write(
        tmp_path, relpath, _synthetic_report(banner=False, preview=is_preview)
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_bannered_artifact_at_another_path(tmp_path: Path):
    """This is the test the path condition exists for: right banner, wrong path."""
    name = _write(tmp_path, "docs/report.html", _synthetic_report())
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_bannered_artifact_in_a_demo_subdirectory(tmp_path: Path):
    """Guards against the exact-path match being loosened into a glob."""
    name = _write(tmp_path, "docs/demo/old/report.html", _synthetic_report())
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_bannered_artifact_naming_a_real_export(tmp_path: Path):
    """The banner alone is not enough.

    Pasting the banner sentence at the top of a real report would otherwise
    commit it. The second condition is the provenance line, which names
    whatever file was actually ingested -- the half a real report cannot
    satisfy without being edited too.
    """
    name = _write(
        tmp_path, "docs/demo/report.html", _synthetic_report(provenance=False)
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


def test_hook_refuses_a_bannered_preview_without_preview_label(tmp_path: Path):
    """display-preview.html must carry 'constructed preview (not a pipeline run)'.

    A preview carrying only demo-sample.txt or a real export name is refused.
    """
    name = _write(
        tmp_path,
        "docs/demo/display-preview.html",
        _synthetic_report(banner=True, provenance=True, preview=False),
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr

    name_real = _write(
        tmp_path,
        "docs/demo/display-preview.html",
        _synthetic_report(banner=True, provenance=False, preview=False),
    )
    result_real = run_hook(tmp_path, name_real)
    assert result_real.returncode == 1
    assert name_real in result_real.stderr


def test_hook_allows_a_bannered_preview_with_preview_label(tmp_path: Path):
    """display-preview.html is accepted with banner and preview label."""
    name = _write(
        tmp_path,
        "docs/demo/display-preview.html",
        _synthetic_report(banner=True, provenance=True, preview=True),
    )
    result = run_hook(tmp_path, name)
    assert result.returncode == 0, result.stderr


def test_hook_refuses_an_unlisted_artifact_under_docs_demo(tmp_path: Path):
    """Only the three named artifacts are exempt, not the directory.

    ancestry.json and prs.json say more about a person than the report does,
    and neither is committed.
    """
    payload = json.dumps(
        {
            "pgs_id": "PGS000000",
            "percentile": 50.0,
            "ancestry_used": "EUR",
            "note": "Synthetic demo data: not a real genome, demo-sample.txt",
        }
    )
    name = _write(tmp_path, "docs/demo/prs.json", payload)
    result = run_hook(tmp_path, name)
    assert result.returncode == 1
    assert name in result.stderr


# --- Windows runner scripts ------------------------------------------------

RUNNERS = [p for p in SCRIPTS if p.name in {"run.ps1", "analyse.ps1"}]


def test_runner_scripts_found():
    assert {p.name for p in RUNNERS} == {"run.ps1", "analyse.ps1"}


@pytest.mark.parametrize("script", RUNNERS, ids=lambda p: p.name)
@pytest.mark.parametrize("mounted", ["src", "scripts", "examples"])
def test_runner_scripts_mount_the_working_tree(script: Path, mounted: str):
    """src/, scripts/ and examples/ are baked into the image at build time
    (Dockerfile COPY). Without a matching bind mount, editing a file there and
    running the script without -Rebuild silently executes the previous build's
    code while writing artifacts that look like they came from the code now on
    disk (issue #64). Guard the mount line exists rather than trusting the fix
    stays in place on the next edit.

    examples/ is here for the same reason and was missed for longer (issue
    #10): only run.ps1 mounted it, so `analyse.ps1 -File
    examples/demo-sample.txt` analysed whatever demo export the last image
    build contained. Regenerating the file changed nothing the run could see,
    and the run reported success either way. Parametrising over both runners
    and every baked directory is what stops the next one drifting the same way
    -- see the #88 note in CLAUDE.md for the previous instance.
    """
    text = script.read_text(encoding="utf-8")
    assert f"/{mounted}:/app/{mounted}" in text, (
        f"{script.name} does not bind-mount {mounted}/ over the copy baked into "
        f"the image, so an edit there runs the previous build's code."
    )


@pytest.mark.parametrize("script", RUNNERS, ids=lambda p: p.name)
def test_runner_scripts_warn_on_stale_dependencies(script: Path):
    """Mounting src/ fixes code drift but not dependency drift: uv sync runs
    once, at build time, so adding a dependency still needs -Rebuild. Without
    a warning that trap is the same shape as the one this issue fixes, just
    one layer down -- silently running against a stale venv.
    """
    text = script.read_text(encoding="utf-8")
    assert "uv.lock" in text and "pyproject.toml" in text, (
        f"{script.name} does not check whether the image predates a dependency "
        f"change; mounting src/ does not refresh the installed venv."
    )


@pytest.mark.parametrize("script", RUNNERS, ids=lambda p: p.name)
def test_runner_scripts_keep_positional_binding_off(script: Path):
    """PositionalBinding=$false is load-bearing: with the default, a
    pass-through call like `run.ps1 run genome.txt --sample me` binds "run" to
    a named script parameter instead of forwarding it, and quietly does the
    wrong thing.
    """
    text = script.read_text(encoding="utf-8")
    assert "PositionalBinding = $false" in text, (
        f"{script.name} must keep PositionalBinding = $false, or a pass-through "
        f"argument binds to a named parameter and the wrong thing runs."
    )


@pytest.mark.parametrize("script", RUNNERS, ids=lambda p: p.name)
def test_runner_error_action_is_not_stop(script: Path):
    """Every stage in both runners is a native command that logs to stderr while
    succeeding -- docker and the pipeline's own logging. Under 'Stop', Windows
    PowerShell 5.1 wraps each stderr line in a terminating ErrorRecord, so the
    script dies after the first log line even though every command exited 0.

    This originally guarded `analyse.ps1` alone, which is why `run.ps1` kept the
    bug: piping or redirecting its output (`| Select-String`, `> file`) killed it
    on the container's first log line while the stage underneath ran fine and
    exited 0. A stage that succeeds while reporting an empty error and a failure
    exit code is worse than one that simply fails, because a script or an ADW
    phase believes it.
    """
    text = script.read_text(encoding="utf-8")
    assert "$ErrorActionPreference = 'Stop'" not in text, (
        f"{script.name} must not use 'Stop': every stage is a native command "
        f"that logs to stderr while succeeding, and 5.1 turns that into a "
        f"terminating error. Check $LASTEXITCODE explicitly instead."
    )


# --- analyse.ps1 delegates to the CLI orchestrator -------------------------

ANALYSE = REPO_ROOT / "scripts" / "analyse.ps1"


def test_analyse_delegates_to_run():
    """Issue #28: the two end-to-end paths used to run different pipelines, so
    which runner you picked changed the report you got. Stage order, defaults
    and the scoring/ancestry routing now live in `cli.run`; if analyse.ps1
    re-implements a stage the two paths drift apart again.
    """
    text = ANALYSE.read_text(encoding="utf-8")
    assert "Analyser run " in text, (
        "analyse.ps1 no longer delegates to `gene-analyser run`, so the two "
        "end-to-end paths can drift back into running different pipelines."
    )
    assert "--array" not in text, (
        "analyse.ps1 passes --array itself, so it is making the scoring-routing "
        "decision that belongs to cli.run (#28)."
    )
    assert not re.search(r"Analyser\s+(score|annotate|ingest|impute)\b", text), (
        "analyse.ps1 calls a pipeline stage directly; stage order lives in "
        "cli.run now, and duplicating it here is how the two paths diverged "
        "in the first place (#28)."
    )


def test_analyse_forwards_clinvar_limited():
    text = ANALYSE.read_text(encoding="utf-8")
    assert "[switch]$ClinvarLimited" in text
    assert "--clinvar-limited" in text


def test_run_ps1_has_no_clinvar_limited_parameter():
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "[switch]$ClinvarLimited" not in text


def test_analyse_forwards_covered():
    """Issue #134: -Covered must reach cli.run, and must not silently keep the
    per-trait --limit 6 default or the catalogue walk scores six traits."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "[switch]$Covered" in text
    assert "--covered" in text
    assert "ContainsKey('Limit')" in text


def test_analyse_limit_default_matches_the_cli():
    """The 'defaults must match' requirement of #28 made enforceable: a drift
    between analyse.ps1's -Limit and the CLI's limit default means the same
    command scores a different number of models depending on the runner."""
    from gene_analyser.cli import DEFAULT_SCORE_LIMIT

    text = ANALYSE.read_text(encoding="utf-8")
    match = re.search(r"\[int\]\$Limit\s*=\s*(\d+)", text)
    assert match, "analyse.ps1 no longer declares [int]$Limit with a default"
    assert int(match.group(1)) == DEFAULT_SCORE_LIMIT, (
        f"analyse.ps1 defaults -Limit to {match.group(1)} but the CLI uses "
        f"{DEFAULT_SCORE_LIMIT}; a change to the default belongs in cli.py and "
        f"must be mirrored here."
    )


def test_pharmcat_image_is_pinned_not_latest():
    """#31: a rerun next month must not silently pick up a new PharmCAT."""
    analyse = (REPO_ROOT / "scripts" / "analyse.ps1").read_text(encoding="utf-8")
    config = (REPO_ROOT / "src" / "gene_analyser" / "config.py").read_text(
        encoding="utf-8"
    )
    assert "pgkb/pharmcat:latest" not in analyse
    assert "pgkb/pharmcat:latest" not in config
    assert "pgkb/pharmcat:3.4.0" in analyse
    assert "pgkb/pharmcat:3.4.0" in config


def test_analyse_runs_pharmcat_after_the_orchestrator():
    """cli._stale_pgx_reason drops a pgx.json older than the VCF pharmaco would
    read, so a host PharmCAT run that precedes `run`'s ingest writes a report
    the re-render then discards as stale. PharmCAT must run last.
    """
    text = ANALYSE.read_text(encoding="utf-8")
    assert text.index("Analyser run ") < text.index("pharmcat_pipeline"), (
        "analyse.ps1 runs PharmCAT before `gene-analyser run`, so the pgx.json "
        "it produces can be discarded as stale by the re-render."
    )


def test_analyse_passes_the_impute_switch_through():
    """Imputation is opt-in in cli.run; the wrapper must forward -Impute as
    --impute rather than deciding anything about imputation itself."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "'--impute'" in text, (
        "analyse.ps1 no longer forwards -Impute to `run` as --impute, so the "
        "switch silently does nothing."
    )


def test_analyse_passes_the_force_impute_switch_through():
    """-ForceImpute must be declared as a switch and forwarded as --impute-force."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "[switch]$ForceImpute" in text, (
        "analyse.ps1 does not declare [switch]$ForceImpute"
    )
    assert "'--impute-force'" in text, (
        "analyse.ps1 does not forward -ForceImpute to `run` as --impute-force"
    )


def test_analyse_skips_the_container_pharmaco():
    """analyse.ps1 runs PharmCAT on the host, so the container's pharmaco stage
    must be skipped -- it has no Docker socket and would print a spurious
    'Pharmacogenomics skipped' on the one path that does produce a PGx card."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "'--skip-pharmaco'" in text, (
        "analyse.ps1 does not pass --skip-pharmaco to `run`, so the container "
        "attempts a PharmCAT stage it cannot run."
    )


def test_analyse_declares_and_forwards_profile():
    """Issue #44: -Profile is a plain [string], not [string[]] -- it is one
    path with no commas in it, so it does not need the -Pgs $OFS rejoin."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert re.search(r"\[string\]\$Profile\s*=\s*\"\"", text), (
        "analyse.ps1 no longer declares [string]$Profile with a default of ''"
    )
    assert "'--profile', $Profile" in text, (
        "analyse.ps1 no longer forwards -Profile to `run`/`report` as "
        "--profile, so the switch silently does nothing."
    )


def test_analyse_fails_closed_without_a_fresh_card():
    """Issue #122: analyse.ps1 must not print green Done. or exit 0 unless a fresh
    pgx-card.html was written for this run. A skipped or failed PharmCAT must fail
    closed so a leftover card from a previous run is never handed over."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "pgx-card.html" in text, "analyse.ps1 does not check for pgx-card.html"
    assert "LastWriteTime" in text, "analyse.ps1 does not check pgx-card.html timestamp"
    assert "exit 1" in text, "analyse.ps1 does not exit non-zero on failure"
    assert "FAILED: no fresh pharmacogenomic card was written" in text, (
        "analyse.ps1 lacks the failure message when no fresh card is written"
    )


def test_analyse_treats_a_missing_report_json_as_failure():
    """Issue #122: a missing *.report.json from PharmCAT is a failure, not a
    warn-and-continue skip."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "the report will say pharmacogenomics did not run" not in text, (
        "analyse.ps1 still contains the old warn-and-continue message for missing report JSON"
    )
    assert "PharmCAT failed to produce a report JSON" in text, (
        "analyse.ps1 does not treat missing report JSON as a failure"
    )


def test_run_ps1_sets_docker_publish_env_on_serve():
    """Issue #140: host -p never reaches a container loopback bind.

    The PowerShell runner cannot run inside the test container, so this
    checks the contract the CLI reads: serve publishes loopback and sets
    GENE_ANALYSER_DOCKER_PUBLISH=1. Honouring any other value is tested
    in test_viewer.py.
    """
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "[string]$Rest[0] -eq 'serve'" in text
    assert "GENE_ANALYSER_DOCKER_PUBLISH=1" in text
    assert "'-e', 'GENE_ANALYSER_DOCKER_PUBLISH=1'" in text
    assert "127.0.0.1:${port}:${port}" in text
    assert "$publishEnv" in text


def test_run_ps1_refuses_bare_run_without_skip_pharmaco():
    """Issue #122: run.ps1 run without --skip-pharmaco would produce a PGx-less
    report while looking successful. It must refuse and point to analyse.ps1."""
    run_script = REPO_ROOT / "scripts" / "run.ps1"
    text = run_script.read_text(encoding="utf-8")
    assert "throw" in text, "run.ps1 does not throw on bare run without --skip-pharmaco"
    assert "--skip-pharmaco" in text, "run.ps1 does not check for --skip-pharmaco"
    assert "analyse.ps1" in text, "run.ps1 does not point caller to analyse.ps1"
    assert "$Rest[0] -eq 'run'" in text or "[string]$Rest[0] -eq 'run'" in text, (
        "run.ps1 does not check whether 'run' is the forwarded subcommand"
    )
    # Check that .EXAMPLES does not show bare run without --skip-pharmaco
    example_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith(r".\scripts\run.ps1 run")
    ]
    assert example_lines, "run.ps1 has no run examples"
    for ex in example_lines:
        assert "--skip-pharmaco" in ex, (
            f"run.ps1 example '{ex}' still demonstrates bare run without --skip-pharmaco"
        )


def test_analyse_declares_detach_and_name():
    """Issue #193: analyse.ps1 must declare -Detach and -Name without default."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "[switch]$Detach" in text
    assert "[string]$Name" in text
    assert re.search(r"\[string\]\$Name\s*=", text) is None


def test_analyse_refuses_impute_without_detach():
    """Issue #193: analyse.ps1 -Impute takes hours and must require -Detach."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "$Impute -and -not $Detach" in text
    assert "-Detach" in text and "-Name" in text
    assert "throw" in text


def test_analyse_refuses_detach_without_name():
    """Issue #193: -Detach requires explicit -Name."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert "$Detach -and -not $Name" in text
    assert "throw" in text


def test_analyse_waits_for_detached_container_and_does_not_exit_early():
    """Issue #193: analyse.ps1 must wait on the detached container (docker wait)
    before running host PharmCAT, and must not exit 0 immediately after docker run -d.
    """
    text = ANALYSE.read_text(encoding="utf-8")
    assert "docker wait $container" in text
    assert "docker run -d" in text
    detach_idx = text.index("docker run -d")
    wait_idx = text.index("docker wait $container")
    assert detach_idx < wait_idx


def test_analyse_refuses_running_container_and_does_not_force_rm():
    """Issue #193: analyse.ps1 must refuse if container is already running and never rm -f."""
    text = ANALYSE.read_text(encoding="utf-8")
    assert 'docker ps -q --filter "name=^$container$"' in text
    assert "docker rm -f" not in text


def test_run_ps1_name_has_no_default():
    """Issue #193: run.ps1 must not default -Name to 'run'."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "[string]$Name = 'run'" not in text
    assert "[string]$Name" in text


def test_run_ps1_refuses_detach_without_name():
    """Issue #193: run.ps1 -Detach must require -Name."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "-not $Name" in text
    assert "-Detach requires -Name" in text


def test_run_ps1_refuses_running_container_under_detach_and_does_not_force_rm():
    """Issue #193: run.ps1 must throw if container is running, not docker rm -f."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert 'docker ps -q --filter "name=^$container$"' in text
    assert "docker rm -f" not in text


def test_test_ps1_exports_msys_no_pathconv():
    """Issue #193: test.ps1 must export MSYS_NO_PATHCONV=1 before docker run."""
    text = (REPO_ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    assert "$env:MSYS_NO_PATHCONV = '1'" in text or "$env:MSYS_NO_PATHCONV='1'" in text
    msys_idx = text.index("MSYS_NO_PATHCONV")
    docker_idx = text.index("docker run")
    assert msys_idx < docker_idx


def test_test_ps1_verify_mounts_fasta_and_fails_when_missing():
    """Issue #193: test.ps1 -Verify must mount resources/fasta/GRCh38 and fail if missing."""
    text = (REPO_ROOT / "scripts" / "test.ps1").read_text(encoding="utf-8")
    assert r"resources\fasta\GRCh38" in text or "resources/fasta/GRCh38" in text
    assert "exit 1" in text
    assert "Test-Path" in text


def test_run_ps1_serve_default_port_is_8001():
    """Issue #193: run.ps1 serve must default to 8001 to avoid mediahub port collision."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "$port = '8001'" in text
    assert "$port = '8000'" not in text


def test_run_ps1_serve_parses_port_equals_and_appends_default():
    """Issue #193: run.ps1 serve must accept --port=N, --port N, and -p N."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "--port=" in text
    assert "--port" in text
    assert "127.0.0.1:${port}:${port}" in text


def test_run_ps1_serve_refuses_bound_loopback_port():
    """Issue #193: run.ps1 serve must test port binding and throw naming occupant."""
    text = (REPO_ROOT / "scripts" / "run.ps1").read_text(encoding="utf-8")
    assert "TcpListener" in text
    assert "127.0.0.1:$port is already bound" in text


# --- File-sync conflict copies ---------------------------------------------
#
# The working tree is synced to Google Drive, which resolves a conflict by
# writing a " (1)"-suffixed copy beside the original. A copy is a different
# path, so a rule naming a file protects the original and not the copy:
# `sssf (1).db-wal` -- 4 MB of agent trace rows -- sat outside the deny rule
# `Read(/adws/adw_data/sssf.db*)` for four days, and `.work (1)/` sat outside
# `.gitignore`'s `.work/`. Both rules now carry a wildcard, and these guard it.
#
# Neither file is mounted into the test container (the Dockerfile bakes only
# src/, scripts/, tests/ and the demo sample), so these skip locally and run in
# CI, which tests a full checkout. That is the honest arrangement: better a
# check that runs in one place than one that reads a stale baked-in copy.

SETTINGS = REPO_ROOT / ".claude" / "settings.json"
GITIGNORE = REPO_ROOT / ".gitignore"

REQUIRED_DENY_RULES = [
    "Read(/data*/**)",
    "Read(/results*/**)",
    "Read(/**/profile.json)",
    "Read(/adws/adw_data/sssf*.db*)",
    "Read(/adws/adw_data/**/raw_output.jsonl)",
    "Read(/adws/adw_data/**)",
    "Bash(gene-analyser lookup*)",
    "Bash(gene-analyser serve*)",
    "Bash(gene-analyser report*)",
]


@pytest.mark.parametrize("rule", REQUIRED_DENY_RULES)
def test_deny_rules_cover_sync_conflict_copies(rule: str):
    """The deny list is the only one of the four privacy layers that binds an
    agent under bypassPermissions, so a rule narrower than the paths it must
    cover is a hole rather than an untidiness. Asserted verbatim: this file
    should not change without someone meaning to.
    """
    if not SETTINGS.exists():
        pytest.skip(".claude/settings.json is not mounted into the container")
    deny = json.loads(SETTINGS.read_text(encoding="utf-8"))["permissions"]["deny"]
    assert rule in deny, (
        f"{rule} is missing from permissions.deny. A file-sync conflict copy "
        f"is a different path from the original, so these rules must stay "
        f"wildcarded."
    )


@pytest.mark.parametrize(
    "pattern",
    [".work*/", "adws/adw_data/sssf*.db*", "NEXT-SESSION.md", "requests/"],
)
def test_gitignore_covers_sync_conflict_copies(pattern: str):
    """`.work (1)/` is not `.work/`, and the workbench files it holds are the
    ones #69 moved out of the repo root in the first place.
    """
    if not GITIGNORE.exists():
        pytest.skip(".gitignore is not mounted into the container")
    lines = {
        line.strip()
        for line in GITIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert pattern in lines, f"{pattern} is missing from .gitignore"

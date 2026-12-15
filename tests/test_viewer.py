"""Tests for the local web viewer (Gate B)."""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from gene_analyser import cli
from gene_analyser import results as results_stage
from gene_analyser.config import settings
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    Category,
    ChromosomeImputationQC,
    ClinicalFinding,
    Confidence,
    GenotypeOrigin,
    HaplogroupResult,
    ImputationQC,
    LimitedEvidence,
    LimitedNote,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
)
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.viewer import create_app


@pytest.fixture
def synthetic_result() -> AnalysisResult:
    """A synthetic AnalysisResult covering all required landing page elements."""
    prov = Provenance(
        sample_id="testdemo",
        source="23andMe",
        source_files=["demo.txt"],
        build_original=37,
        build_detected=True,
        snp_count=600_000,
        synthetic=True,
        analysed_at=datetime(2026, 8, 15),
    )
    # Well-covered score with ancestry and absolute risk
    p1 = PRSFinding(
        pgs_id="PGS000001",
        trait="Coronary artery disease",
        score=1.234,
        percentile=85.0,
        ancestry_used="EUR",
        absolute_risk_pct=4.2,
        weight_mass_coverage=0.95,
        variants_total=1000,
        variants_matched=1000,
        variants_maf_filled=10,
        variants_assumed_hom_ref=0,
        confidence=Confidence.HIGH,
    )
    # Score with percentile but no ancestry_used (unmatched)
    p2 = PRSFinding(
        pgs_id="PGS000002",
        trait="Type 2 diabetes",
        score=0.567,
        percentile=45.0,
        ancestry_used=None,
        absolute_risk_pct=None,
        weight_mass_coverage=0.90,
        variants_total=800,
        variants_matched=800,
        variants_maf_filled=5,
        variants_assumed_hom_ref=0,
        confidence=Confidence.MODERATE,
    )
    # Score below coverage floor (withheld)
    p3 = PRSFinding(
        pgs_id="PGS000003",
        trait="Breast cancer",
        score=2.100,
        percentile=92.0,
        ancestry_used="EUR",
        absolute_risk_pct=None,
        weight_mass_coverage=0.40,
        variants_total=500,
        variants_matched=500,
        variants_maf_filled=0,
        variants_assumed_hom_ref=0,
        confidence=Confidence.LOW,
    )
    # Tail score that reaches Worth knowing
    p4 = PRSFinding(
        pgs_id="PGS000004",
        trait="Coeliac disease",
        score=2.500,
        percentile=95.0,
        ancestry_used="EUR",
        absolute_risk_pct=3.1,
        weight_mass_coverage=0.92,
        variants_total=600,
        variants_matched=600,
        variants_maf_filled=5,
        variants_assumed_hom_ref=0,
        confidence=Confidence.HIGH,
    )
    # Clinical finding to produce actionable genomic recommendation
    c1 = ClinicalFinding(
        gene="BRCA1",
        chrom="17",
        pos=43044295,
        ref="C",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["Hereditary breast and ovarian cancer syndrome"],
        origin=GenotypeOrigin.MEASURED,
    )
    c2 = ClinicalFinding(
        gene="MYGENE",
        chrom="2",
        pos=5000,
        ref="C",
        alt="T",
        rsid="rs999999",
        genotype="0/1",
        zygosity="heterozygous",
        clinical_significance="Likely_pathogenic",
        review_stars=2,
        origin=GenotypeOrigin.IMPUTED,
        dr2=0.88,
    )
    c3 = ClinicalFinding(
        gene="RARE",
        chrom="1",
        pos=9,
        ref="A",
        alt="G",
        rsid="rs111",
        genotype="1/1",
        zygosity="homozygous_alt",
        clinical_significance="Pathogenic",
        review_stars=2,
        origin=GenotypeOrigin.MEASURED,
        artifact_reason="homozygote for a variant too rare to have them",
        population_af=1e-5,
        population_af_source="gnomAD v4.1 exomes",
    )
    profile = Profile(
        age=55, sex_at_birth=SexAtBirth.FEMALE, medications=["clopidogrel"]
    )
    return AnalysisResult(
        provenance=prov,
        prs=[p1, p2, p3, p4],
        clinical=[c1, c2, c3],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
                cpic_level_a_drugs=["clopidogrel"],
            ),
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="CYP2D6 activity depends on copy number an array cannot see.",
                drugs=["codeine", "tramadol"],
            ),
            PgxFinding(
                gene="ABCG2",
                diplotype="*1/*1",
                phenotype="Normal Function",
                drugs=["rosuvastatin"],
            ),
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T/T",
                phenotype="This SNP not detected; other variants not tested",
                drugs=["abacavir"],
                tagged=True,
                tag_negative=True,
            ),
        ],
        panel=[
            PanelFinding(
                id="lct-test",
                name="Lactase persistence tag",
                gene="LCT",
                category=Category.NUTRITION,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of the European lactase-persistence allele. Usually enough for adult lactose digestion.",
                status=PanelStatus.MEASURED,
                citation="Enattah 2002",
                rsid="rs4988235",
            ),
            PanelFinding(
                id="typical-lipid",
                name="Typical lipid tag",
                gene="LPA",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/0",
                interpretation="No copies of the raising allele.",
                status=PanelStatus.MEASURED,
                citation="test citation",
                rsid="rs000",
            ),
            PanelFinding(
                id="f5-leiden",
                name="Factor V Leiden",
                gene="F5",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/1",
                interpretation="One copy of factor V Leiden. Associated with higher venous thrombosis risk.",
                status=PanelStatus.MEASURED,
                citation="Bertina 1994, Nature",
                rsid="rs6025",
            ),
            PanelFinding(
                id="rs1815739",
                name="ACTN3 R577X",
                gene="ACTN3",
                category=Category.FITNESS_TRAITS,
                tier="preliminary",
                genotype="1/1",
                interpretation="Two copies of the X allele, so no alpha-actinin-3 is made in fast-twitch muscle fibres.",
                status=PanelStatus.MEASURED,
                citation="Yang 2003, Am J Hum Genet",
                rsid="rs1815739",
                function="ACTN3 makes a protein found only in fast-twitch muscle fibres.",
                headline="The 'sprinter gene', which explains very little.",
                story="Yang’s study compared elite white Australian athletes with white controls. RR was 50% of sprint and power athletes versus 30% of controls, while XX was 6% versus 18%; the study reported group differences, not a prediction for one person.",
                topics=["fitness"],
                noteworthy_genotypes=["1/1"],
                limited=LimitedEvidence(
                    labs=["Synthetic blood test"],
                    notes=[
                        LimitedNote(
                            text="Synthetic limited note", citation="Synthetic paper"
                        )
                    ],
                ),
            ),
        ],
        ancestry=AncestryResult(
            panel="1000g",
            superpopulation="EUR",
            confidence=0.98,
            probabilities={"EUR": 0.98},
            mixture={"EUR": 0.95, "SAS": 0.05},
            coverage=0.85,
            n_variants_used=4000,
        ),
        haplogroups=HaplogroupResult(
            mt_haplogroup="H",
            mt_quality="0.95",
            mt_sites_used=4,
            mt_tree="phylotree-rcrs@17.2",
            y_reason="not determined from this input",
        ),
        imputation=ImputationQC(
            panel="1000g",
            min_dr2=0.8,
            chromosomes=[
                ChromosomeImputationQC(
                    chrom="1",
                    sites_input=50_000,
                    sites_conformed=49_000,
                    sites_dropped_conform=1_000,
                    sites_imputed=3_000_000,
                    sites_retained=1_200_000,
                    mean_dr2=0.94,
                )
            ],
        ),
        profile=profile,
    )


def test_default_host_is_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    captured_host = None
    captured_port = None

    def fake_run(app, host, port):
        nonlocal captured_host, captured_port
        captured_host = host
        captured_port = port

    monkeypatch.delenv(cli.DOCKER_PUBLISH_ENV, raising=False)
    monkeypatch.setattr("gene_analyser.viewer.run", fake_run)
    result = runner.invoke(cli.app, ["serve", "--sample", "demo"])
    assert result.exit_code == 0
    assert captured_host == "127.0.0.1"
    assert captured_port == 8000
    assert "http://127.0.0.1:8000" in result.output


def test_lan_without_token_is_refused() -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["serve", "--sample", "demo", "--lan"])
    assert result.exit_code != 0
    assert "--token" in result.output or "--token" in (result.stderr or "")


def test_lan_with_token_binds_all_interfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    captured_host = None

    def fake_run(app, host, port):
        nonlocal captured_host
        captured_host = host

    monkeypatch.setattr("gene_analyser.viewer.run", fake_run)
    result = runner.invoke(
        cli.app, ["serve", "--sample", "demo", "--lan", "--token", "secret123"]
    )
    assert result.exit_code == 0
    assert captured_host == "0.0.0.0"


def test_docker_publish_env_binds_all_interfaces_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #140: the runner published loopback; bind 0.0.0.0 inside, no token."""
    runner = CliRunner()
    captured_host = None

    def fake_run(app, host, port):
        nonlocal captured_host
        captured_host = host

    monkeypatch.setenv(cli.DOCKER_PUBLISH_ENV, "1")
    monkeypatch.setattr("gene_analyser.viewer.run", fake_run)
    result = runner.invoke(cli.app, ["serve", "--sample", "demo"])
    assert result.exit_code == 0, result.output
    assert captured_host == "0.0.0.0"
    assert "http://127.0.0.1:8000" in result.output
    assert "http://0.0.0.0" not in result.output


def test_docker_publish_env_other_values_stay_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    captured_host = None

    def fake_run(app, host, port):
        nonlocal captured_host
        captured_host = host

    monkeypatch.setenv(cli.DOCKER_PUBLISH_ENV, "true")
    monkeypatch.setattr("gene_analyser.viewer.run", fake_run)
    result = runner.invoke(cli.app, ["serve", "--sample", "demo"])
    assert result.exit_code == 0
    assert captured_host == "127.0.0.1"


def test_docker_publish_env_does_not_bypass_lan_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(cli.DOCKER_PUBLISH_ENV, "1")
    runner = CliRunner()
    result = runner.invoke(cli.app, ["serve", "--sample", "demo", "--lan"])
    assert result.exit_code != 0
    assert "--token" in result.output or "--token" in (result.stderr or "")


def test_token_gate(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", lan_token="secret-tok", loader=lambda s: synthetic_result)
    client = TestClient(app)

    # 1. No token -> 403
    r1 = client.get("/")
    assert r1.status_code == 403
    assert "text/html" in r1.headers["content-type"]

    # 2. Wrong token -> 403
    r2 = client.get("/?token=wrong-tok")
    assert r2.status_code == 403

    # 3. Correct token -> 200 HTML
    r3 = client.get("/?token=secret-tok")
    assert r3.status_code == 200
    assert "text/html" in r3.headers["content-type"]

    # 4. Same token again -> 403 (one-shot token consumed)
    r4 = client.get("/?token=secret-tok")
    assert r4.status_code == 403

    # 5. Header based token check with fresh app
    app2 = create_app("demo", lan_token="header-tok", loader=lambda s: synthetic_result)
    client2 = TestClient(app2)
    r5 = client2.get("/", headers={"x-viewer-token": "header-tok"})
    assert r5.status_code == 200
    r6 = client2.get("/", headers={"x-viewer-token": "header-tok"})
    assert r6.status_code == 403


def test_view_nav_has_genotypes_and_topics(synthetic_result):
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    assert 'data-view="genotypes"' in html and 'data-view="topics"' in html
    assert '"genotypes", "topics"' in html


def test_topics_view_renders_every_topic_label(synthetic_result):
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    for label in (
        "APOE",
        "Methylation",
        "Vitamin D and iron",
        "Caffeine and alcohol",
        "Fitness",
        "Weight and blood sugar",
        "Heart and lipids",
        "Taste",
    ):
        assert label in html


def test_your_genotypes_view_renders_cards(synthetic_result):
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    start = html.index('id="view-genotypes"')
    end = html.index('id="view-topics"')
    section = html[start:end]
    assert 'class="snp-card"' in section
    assert 'data-snp="rs1815739"' in section
    assert "ACTN3 makes a protein found only in fast-twitch" in section
    assert "Yang 2003, Am J Hum Genet" in section
    assert 'data-noteworthy="true"' in section


def test_search_can_reach_snp_cards(synthetic_result):
    """#159: the one search box filters SNP cards, not just findings and tables."""
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    assert '".rec-card, .snp-card, .checked-hit"' in html
    assert 'el.getAttribute("data-search")' in html
    cards = re.findall(r'<article class="snp-card"[^>]*>', html)
    assert len(cards) >= 2
    assert all("data-search=" in c for c in cards)
    actn3 = next(c for c in cards if 'data-snp="rs1815739"' in c)
    for token in ("actn3", "rs1815739"):
        assert token in actn3, token


def test_topic_chips_carry_their_pack_key(synthetic_result):
    """The chip and its pack are matched by key so both hide together (#159)."""
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    assert 'class="topic-chip" data-topic="fitness"' in html
    assert 'class="topic-pack" id="topic-fitness" data-topic="fitness"' in html


def test_limited_is_off_by_default(synthetic_result, monkeypatch):
    monkeypatch.delenv("GENE_ANALYSER_LIMITED_EVIDENCE", raising=False)
    response = TestClient(create_app("demo", loader=lambda s: synthetic_result)).get(
        "/"
    )
    assert 'data-limited="false"' in response.text
    assert "Synthetic limited note" not in response.text


def test_share_url_cannot_turn_limited_on(synthetic_result, monkeypatch):
    monkeypatch.delenv("GENE_ANALYSER_LIMITED_EVIDENCE", raising=False)
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    assert client.get("/").text == client.get("/?limited=1").text
    assert 'data-limited="false"' in client.get("/?limited=1").text


def test_lan_token_session_forces_limited_off(synthetic_result, monkeypatch):
    monkeypatch.delenv("GENE_ANALYSER_LIMITED_EVIDENCE", raising=False)
    shared = TestClient(
        create_app(
            "demo", limited=True, lan_token="t", loader=lambda s: synthetic_result
        )
    ).get("/?token=t")
    assert 'data-limited="false"' in shared.text
    open_page = TestClient(
        create_app("demo", limited=True, loader=lambda s: synthetic_result)
    ).get("/")
    assert 'data-limited="true"' in open_page.text


def test_env_var_opts_in(synthetic_result, monkeypatch):
    monkeypatch.setenv("GENE_ANALYSER_LIMITED_EVIDENCE", "1")
    response = TestClient(create_app("demo", loader=lambda s: synthetic_result)).get(
        "/"
    )
    assert 'data-limited="true"' in response.text
    assert "Synthetic limited note" in response.text


@pytest.mark.parametrize("value", ["", "0", "no", "maybe"])
def test_env_var_values_that_do_not_opt_in(synthetic_result, monkeypatch, value):
    monkeypatch.setenv("GENE_ANALYSER_LIMITED_EVIDENCE", value)
    assert (
        'data-limited="false"'
        in TestClient(create_app("demo", loader=lambda s: synthetic_result))
        .get("/")
        .text
    )


def test_explicit_argument_beats_the_environment(synthetic_result, monkeypatch):
    monkeypatch.setenv("GENE_ANALYSER_LIMITED_EVIDENCE", "1")
    response = TestClient(
        create_app("demo", limited=False, loader=lambda s: synthetic_result)
    ).get("/")
    assert 'data-limited="false"' in response.text
    assert "Synthetic limited note" not in response.text


def test_env_var_is_ignored_for_a_token_shared_session(synthetic_result, monkeypatch):
    monkeypatch.setenv("GENE_ANALYSER_LIMITED_EVIDENCE", "1")
    response = TestClient(
        create_app("demo", lan_token="t", loader=lambda s: synthetic_result)
    ).get("/?token=t")
    assert 'data-limited="false"' in response.text
    assert "Synthetic limited note" not in response.text


def test_limited_query_param_is_stripped_from_the_url(synthetic_result):
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    assert 'params.delete("limited")' in html


def test_sample_is_required_no_auto_pick() -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["serve"])
    assert result.exit_code == 2
    assert (
        "sample" in result.output.lower() or "sample" in (result.stderr or "").lower()
    )


def test_docs_redoc_openapi_disabled(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_landing_renders_from_build_context(synthetic_result: AnalysisResult) -> None:
    from gene_analyser.report import build_context

    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Look into this" in resp.text
    assert "Worth knowing" in resp.text
    assert "Screening that applies to your age and sex" in resp.text
    assert "testdemo" in resp.text
    assert "This is not a medical test." in resp.text
    assert 'name="include"' in resp.text
    assert 'value="knowing"' in resp.text
    assert "The rest of the data" in resp.text
    ctx = build_context(synthetic_result, settings)
    assert "ancestry_composition" in ctx


def test_withheld_scores_are_named_not_counted(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Scores withheld" in resp.text
    assert "PGS000003" in resp.text
    assert "Breast cancer" in resp.text
    assert "effect-weight was observed" in resp.text


def test_unmatched_percentile_is_badged_not_bare(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "PGS000002" in resp.text
    assert "unmatched" in resp.text


def test_percentile_population_risk_coverage_confidence_on_row(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text

    # Extract the table row containing PGS000001
    match = re.search(r"<tr[^>]*>\s*<td>[\s\S]*?PGS000001[\s\S]*?</tr>", html)
    assert match is not None, "Row with PGS000001 not found"
    row = match.group(0)

    # Percentile value and population on the same line
    assert "· vs EUR" in row
    assert "85" in row
    # Absolute risk text
    assert "4.2% absolute risk" in row
    # Coverage % and confidence badge
    assert "95%" in row
    assert '<span class="badge high">high</span>' in row


def test_only_html_is_served(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)

    # Only GET / route exists
    for route in app.routes:
        assert getattr(route, "path", None) == "/"

    for path in ["/", "/nonexistent", "/docs", "/profile.json", "/data.vcf"]:
        r = client.get(path)
        assert "text/html" in r.headers.get("content-type", "")


def test_error_views_carry_the_disclaimer(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)

    r_404 = client.get("/unknown-page")
    assert r_404.status_code == 404
    assert "This is not a medical test." in r_404.text

    def failing_loader(sample: str):
        raise results_stage.ResultError(f"No result found for {sample}")

    app_missing = create_app("missing-sample", loader=failing_loader)
    client_missing = TestClient(app_missing)
    r_missing = client_missing.get("/")
    assert r_missing.status_code == 404
    assert "This is not a medical test." in r_missing.text
    assert "missing-sample" in r_missing.text
    assert "traceback" not in r_missing.text.lower()


def test_imports_no_pipeline_stages() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "import gene_analyser.viewer; "
            "stages = {'ingest', 'impute', 'prs', 'clinvar', 'pgx', 'panel', "
            "'haplogroups', 'lookup', 'gnomad', 'vcfio', 'conform'}; "
            "imported = {m.split('.')[-1] for m in sys.modules if m.startswith('gene_analyser.')}; "
            "leaked = stages & imported; "
            "assert not leaked, f'Imported pipeline stages: {leaked}'"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, (
        f"Process failed:\nstdout: {res.stdout}\nstderr: {res.stderr}"
    )


def test_filter_and_sort_markup_present(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert '<input type="search" id="table-filter"' in resp.text
    assert 'name="include"' in resp.text
    assert 'value="knowing"' in resp.text
    assert 'name="kind"' in resp.text
    assert 'name="evidence"' in resp.text
    assert 'name="domain"' in resp.text
    assert 'id="filter-clear"' in resp.text
    assert 'type="checkbox"' in resp.text
    assert "What to do:" in resp.text
    assert "Look into this" in resp.text
    assert "Gene, call, and limits" in resp.text
    assert "Sources" in resp.text
    assert "<strong>Why:</strong>" in resp.text
    assert "<summary>" in resp.text
    assert "data-sortable" in resp.text
    assert "<script>" in resp.text

    # Verify no external URLs (http/https) in src or href
    external_urls = re.findall(r'(?:src|href)=["\'](http[^"\']+)["\']', resp.text)
    assert external_urls == []


def test_synthetic_banner_shown_for_demo_data(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Synthetic demo data: not a real genome." in resp.text

    # When synthetic is False
    non_synth = synthetic_result.model_copy(
        update={
            "provenance": synthetic_result.provenance.model_copy(
                update={"synthetic": False}
            )
        }
    )
    app_real = create_app("real", loader=lambda s: non_synth)
    client_real = TestClient(app_real)
    resp_real = client_real.get("/")
    assert resp_real.status_code == 200
    assert "Synthetic demo data: not a real genome." not in resp_real.text


def test_synthetic_banner_interpolates_source_files(
    synthetic_result: AnalysisResult,
) -> None:
    """Viewer landing page interpolates provenance.source_files and does not hardcode demo path."""
    preview_res = synthetic_result.model_copy(
        update={
            "provenance": synthetic_result.provenance.model_copy(
                update={
                    "synthetic": True,
                    "source_files": ["constructed preview (not a pipeline run)"],
                }
            )
        }
    )
    app = create_app("preview", loader=lambda s: preview_res)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Synthetic demo data: not a real genome." in resp.text
    assert "constructed preview (not a pipeline run)" in resp.text
    assert "examples/demo-sample.txt" not in resp.text
    assert "demo-sample.txt" not in resp.text


def test_view_nav_and_category_filters_present(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    for view in (
        "overview",
        "categories",
        "medications",
        "clinical",
        "ancestry",
        "run",
    ):
        assert f'data-view="{view}"' in html
    assert 'name="domain"' in html
    assert 'value="carrier_family"' in html
    assert "Carrier status and family" in html
    assert "Medications" in html
    assert "Nutrition" in html
    assert 'id="view-categories"' in html
    assert 'id="view-medications"' in html
    assert 'id="view-clinical"' in html
    assert 'id="view-ancestry"' in html
    assert 'id="view-run"' in html


def test_recommendation_source_is_visible(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert 'class="note rec-source"' in html
    assert "What to do:" in html
    assert "Sources" in html
    assert "Gene, call, and limits" in html


def test_briefing_and_drug_index_on_landing(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert "In brief" in html
    assert "CYP2C19" in html
    assert "CYP2D6" in html
    assert "This chip could not read" in html
    assert "Look up a drug" in html
    assert "clopidogrel" in html
    assert "codeine" in html
    assert "taking now" in html
    assert "What to do:" in html
    assert "Gene, call, and limits" in html
    assert html.count("CYP2D6 could not be genotyped") == 0
    assert 'value="knowing" checked' in html
    assert "The rest of the data" in html
    assert "Look into this" in html


def test_medications_view_splits_callable_tagged_uncallable(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert "CYP2C19" in html
    assert "*1/*2" in html
    assert "CYP2D6" in html
    assert "copy number an array cannot see" in html
    assert "Tagged proxy results (not sequenced types)" in html
    assert "HLA-B*57:01" in html
    assert "Never start, stop or change a dose based on this report." in html


def test_landing_medicines_lane_has_no_new_view(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text

    assert set(re.findall(r'data-view="([^"]+)"', html)) == {
        "overview",
        "categories",
        "genotypes",
        "topics",
        "medications",
        "clinical",
        "ancestry",
        "run",
    }

    med_panel = html.split('id="view-medications"', 1)[1].split('id="view-', 1)[0]
    assert "CYP2C19" in med_panel
    assert "HLA-B*57:01" in med_panel
    assert "CYP2D6" in med_panel

    overview_panel = html.split('id="view-overview"', 1)[1].split(
        'id="view-categories"', 1
    )[0]
    assert "This chip could not read" in overview_panel


def test_landing_medication_action_handoff_names_card_without_href(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "pgx-card.html" in html
    assert "Take the report to the prescriber" not in html
    assert 'href="pgx-card.html"' not in html
    assert "href='pgx-card.html'" not in html


def test_landing_gp_card_handoff_names_card_without_href(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "gp-card.html" in html
    assert 'href="gp-card.html"' not in html
    assert "href='gp-card.html'" not in html


def test_clinical_view_splits_evidence_tiers(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert "Directly genotyped" in html
    assert "BRCA1" in html
    assert "Imputed — lower confidence" in html
    assert "rs999999" in html
    assert "not a reason to book a genetics test" in html
    assert "Set aside as probable genotyping artifacts" in html
    assert "rs111" in html
    assert "gnomAD v4.1 exomes" in html


def test_ancestry_and_run_views_render_from_context(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert "Closest reference super-population" in html
    assert "EUR" in html
    assert "4,000 of the model's sites observed (85% coverage)" in html
    assert "<th>Fraction</th>" not in html
    assert "Haplogroups — for interest only" in html
    assert "nothing here is a medical finding" in html
    assert "This run" in html
    assert "Imputation by chromosome" in html
    assert "GRCh38" in html


def test_viewer_renders_imputed_catalogue_rows_as_panel(
    synthetic_result: AnalysisResult,
):
    synthetic_result.panel.append(
        PanelFinding(
            id="imputed-panel",
            name="Imputed panel tag",
            gene="GENE",
            category=Category.NUTRITION,
            tier="supported",
            genotype="0/1",
            interpretation="one copy",
            status=PanelStatus.IMPUTED,
            citation="Paper",
            dr2=0.95,
        )
    )
    html = (
        TestClient(create_app("demo", loader=lambda s: synthetic_result)).get("/").text
    )
    assert "Imputed catalogue calls" in html
    assert "Imputed panel tag" in html
    start = html.index("Imputed panel tag")
    row_start = html.rfind("<tr", 0, start)
    row = html[row_start : html.index("</tr>", start)]
    assert 'data-origin="panel"' in row


def test_category_view_keeps_panel_citation(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    html = client.get("/").text
    assert "Lactase persistence tag" in html
    assert "Enattah 2002" in html
    assert "Catalogue rows describe associations, not actions." in html


def test_overview_lanes_separate_action_from_data(
    synthetic_result: AnalysisResult,
) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    html = TestClient(app).get("/").text
    acting = html[html.index("Look into this") : html.index("The rest of the data")]
    rest = html[html.index("The rest of the data") :]
    overview = html[
        html.index('id="view-overview"') : html.index('id="view-categories"')
    ]
    assert "lane-act" in html
    assert "Just a number" in overview
    assert "called typical" in overview
    assert "ABCG2" not in acting
    assert "Normal Function" not in acting
    assert "This chip could not read" not in acting
    assert "CYP2D6" not in acting
    assert "This chip could not read" in rest
    assert "CYP2D6" in rest
    assert "typical genotype" in html
    assert "Typical lipid tag" in html
    assert html.index("Look into this") < html.index("The rest of the data")
    assert overview.index("Worth knowing") < overview.index("Just a number")
    assert overview.index("Just a number") < overview.index(
        "Screening that applies to your age and sex"
    )


def test_still_only_html_no_json_routes(synthetic_result: AnalysisResult) -> None:
    app = create_app("demo", loader=lambda s: synthetic_result)
    client = TestClient(app)
    paths = {getattr(route, "path", None) for route in app.routes}
    assert paths == {"/"}
    for path in ["/", "/clinical", "/pgx.json", "/profile.json"]:
        r = client.get(path)
        assert "text/html" in r.headers.get("content-type", "")


class TestLandingImputationStatusBanner:
    def test_skipped_banner_rendered(self, synthetic_result):
        synthetic_result.imputation_status = "skipped"
        app = create_app("demo", loader=lambda s: synthetic_result)
        html = TestClient(app).get("/").text
        assert "Only the variants the chip measured were used" in html
        assert "imputed clinical tier" not in html
        assert "filled-in genotypes from neighbouring DNA" not in html

    def test_stale_banner_rendered(self, synthetic_result):
        synthetic_result.imputation_status = "stale"
        app = create_app("demo", loader=lambda s: synthetic_result)
        html = TestClient(app).get("/").text
        assert "Older filled-in DNA did not match this file" in html

    def test_reused_banner_rendered(self, synthetic_result):
        synthetic_result.imputation_status = "reused"
        app = create_app("demo", loader=lambda s: synthetic_result)
        html = TestClient(app).get("/").text
        assert "Filled-in DNA was reused from an earlier run" in html

    def test_none_status_renders_no_banner(self, synthetic_result):
        synthetic_result.imputation_status = None
        app = create_app("demo", loader=lambda s: synthetic_result)
        html = TestClient(app).get("/").text
        assert "Only the variants the chip measured were used" not in html
        assert "Older filled-in DNA did not match this file" not in html
        assert "Filled-in DNA was reused from an earlier run" not in html


def test_measured_off_list_clinical_leads_the_landing_block():
    """Issue #228: a measured 2-star P/LP call in a gene on no curated list
    must appear in the landing page's lead block, with the measured-call
    source — not relegated to 'The rest of the data'."""
    from gene_analyser import recommend

    prov = Provenance(
        sample_id="testdemo",
        source="23andMe",
        source_files=["demo.txt"],
        build_original=37,
        build_detected=True,
        snp_count=600_000,
        synthetic=True,
        analysed_at=datetime(2026, 9, 2),
    )
    finding = ClinicalFinding(
        rsid="rs2280001",
        chrom="22",
        pos=22_000_000,
        ref="A",
        alt="T",
        genotype="0/1",
        zygosity="heterozygous",
        gene="ZZZ9",
        clinical_significance="Pathogenic",
        review_stars=2,
        conditions=["A rare named condition"],
        origin=GenotypeOrigin.MEASURED,
    )
    result = AnalysisResult(provenance=prov, clinical=[finding])
    confirm = [
        r
        for r in recommend.build(result, settings)
        if r.gene == "ZZZ9" and r.category is RecCategory.CONFIRMATORY
    ]
    assert len(confirm) == 1
    headline = confirm[0].headline

    html = TestClient(create_app("demo", loader=lambda s: result)).get("/").text
    lead = html[
        html.index("<h2>Look into this</h2>") : html.index(
            "<summary>The rest of the data</summary>"
        )
    ]
    assert headline in lead
    assert "On: measured pathogenic call" in lead
    rest = html[html.index("<summary>The rest of the data</summary>") :]
    assert headline not in rest


def test_stat_grid_renders_from_quality_tiles(synthetic_result: AnalysisResult):
    """The stat grid in _viewer_views.html.j2 renders from quality_tiles in context."""
    from gene_analyser.report import build_context

    client = TestClient(create_app("demo", loader=lambda s: synthetic_result))
    html = client.get("/").text
    ctx = build_context(synthetic_result, settings)
    assert "quality_tiles" in ctx
    for tile in ctx["quality_tiles"]:
        assert tile["label"] in html
        assert tile["value"] in html


def test_landing_filter_chip_pulls_from_worth_knowing_count(
    synthetic_result: AnalysisResult,
):
    """The landing page filter chip pulls from sections_by_key['worth-knowing'].count."""
    from gene_analyser.report import build_context

    client = TestClient(create_app("demo", loader=lambda s: synthetic_result))
    html = client.get("/").text
    ctx = build_context(synthetic_result, settings)
    assert "sections_by_key" in ctx
    wk_count = ctx["sections_by_key"]["worth-knowing"]["count"]
    if wk_count > 0:
        expected = f'Worth knowing <span class="n">{wk_count}</span>'
        assert expected in html


def _ancestry_panel(html: str) -> str:
    start = html.index('id="view-ancestry"')
    rest = html[start:]
    end = rest.find('<div class="view-panel"', 1)
    return rest if end == -1 else rest[:end]


class TestAncestryComposition:
    """Viewer Ancestry view: composition only when the coverage gate has a call."""

    def test_renders_for_a_gated_call(self, synthetic_result: AnalysisResult) -> None:
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "Estimated composition" in panel
        assert "European" in panel
        assert "95%" in panel
        assert "South Asian" in panel
        assert "5%" in panel
        assert panel.index("European") < panel.index("South Asian")

    def test_refused_inference_has_no_composition(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry = None
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "Ancestry could not be inferred" in panel
        assert "Estimated composition" not in panel
        assert "mix-fill" not in panel
        assert "%" not in panel

    def test_below_trusted_floor_has_no_composition(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry.coverage = 0.5
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert synthetic_result.ancestry.superpopulation in panel
        assert "low model coverage" in panel
        assert "Estimated composition" not in panel

    def test_does_not_fall_back_to_posterior(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry.mixture = None
        synthetic_result.ancestry.probabilities = {"EUR": 1.0, "SAS": 0.0}
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "returned no composition estimate" in panel
        assert "100%" not in panel
        assert "mix-fill" not in panel

    def test_percentage_scaled_mixtures_are_read_correctly(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry.mixture = {"EUR": 95.0, "SAS": 5.0}
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "95%" in panel
        assert "5%" in panel
        assert "European" in panel
        assert "South Asian" in panel

    def test_numbers_that_do_not_add_up_are_refused(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry.mixture = {"EUR": 3.0, "SAS": 4.0}
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "no composition estimate" in panel
        assert "mix-fill" not in panel

    def test_tiny_components_are_dropped_not_rounded_to_zero(
        self, synthetic_result: AnalysisResult
    ) -> None:
        synthetic_result.ancestry.mixture = {"EUR": 0.998, "SAS": 0.002}
        html = (
            TestClient(create_app("demo", loader=lambda s: synthetic_result))
            .get("/")
            .text
        )
        panel = _ancestry_panel(html)
        assert "SAS" not in panel or "0%" not in panel
        assert "(SAS)" not in panel
        assert "Components under 0.5% are not shown." in panel

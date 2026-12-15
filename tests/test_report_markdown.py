"""Tests for the Markdown report.

Both formats render from one context, so the risk is not that Markdown is
missing something — it is that the two quietly diverge, or that Markdown loses
the escaping HTML gets for free from Jinja's autoescape.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gene_analyser import pgx, recommend
from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    AncestryResult,
    CarrierCoverage,
    Category,
    ClinicalFinding,
    GenotypeOrigin,
    HaplogroupResult,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Profile,
    Provenance,
    PRSFinding,
    SexAtBirth,
    SourceKind,
)
from gene_analyser.report import (
    build_context,
    md_escape,
    render,
    render_markdown,
    write_all,
    write_markdown,
)

from .rich_fixture import (
    html_section_ids,
    html_section_slices,
    markdown_section_slices,
    report_settings,
    rich_result,
    shared_caveat_counts,
)

# --- Markdown layout assertions (issue #227) --------------------------------
#
# Whitespace defects in report.md.j2 are content-shaped: a heading glued to
# its headline reads as one line, and a bullet glued to the previous bullet
# stops being a list. These helpers encode the four rules the rendered
# Markdown must satisfy. They are plain functions (not pytest fixtures or
# test_* functions) so chunk 20's lint can import and reuse them.

_H3_LINE = re.compile(r"^### .*\S$")
_JOINED_BULLET = re.compile(r"\S- (?:What |Your |Source|\*\*)")
_H2_LINE = re.compile(r"^## (?!#)")


def _markdown_h2s(md: str) -> list[str]:
    return [line[3:] for line in md.splitlines() if _H2_LINE.match(line)]


def _h2_section(md: str, title: str) -> str:
    heading = f"## {title}"
    lines = md.splitlines(keepends=True)
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if _H2_LINE.match(line) and line.rstrip("\n") == heading
        ),
        None,
    )
    assert start is not None, f"missing H2 {title!r}"
    end = next(
        (j for j in range(start + 1, len(lines)) if _H2_LINE.match(lines[j])),
        len(lines),
    )
    return "".join(lines[start:end])


def _until_next_h2(text: str) -> str:
    collected: list[str] = []
    for line in text.splitlines(keepends=True):
        if collected and _H2_LINE.match(line):
            break
        collected.append(line)
    return "".join(collected)


def _details_fold(md: str, summary: str) -> str:
    marker = f"<summary>{summary}</summary>"
    start = md.index(marker)
    end = md.index("</details>", start)
    return md[start:end]


def assert_h3_followed_by_blank(markdown: str) -> None:
    """Every `###` heading line is followed by a blank line.

    Catches the card heading/headline join: with trim_blocks, an inline
    `{% endif %}` at the end of the heading line eats its newline and the
    headline renders onto the heading line.
    """
    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        if not _H3_LINE.match(line):
            continue
        following = lines[i + 1] if i + 1 < len(lines) else None
        assert following is not None and not following.strip(), (
            f"line {i + 1} is a `###` heading not followed by a blank line: "
            f"{line!r} then {following!r}"
        )


def assert_bullets_separated(markdown: str) -> None:
    """No known bullet label starts mid-line after non-whitespace.

    `{% if %}- bullet{% endif %}` on one physical line renders as
    "...text- bullet" when the closing tag eats the newline; this detects
    the join for the card bullets (- What, - Your, - Source) and any
    bold-led bullet (- **) without rejecting hyphenated prose.
    """
    for i, line in enumerate(markdown.splitlines()):
        match = _JOINED_BULLET.search(line)
        assert match is None, (
            f"line {i + 1} runs a bullet into preceding text: {line!r}"
        )


def assert_blank_runs_capped(markdown: str, max_blank: int = 2) -> None:
    """No more than `max_blank` consecutive blank lines anywhere.

    Empty Jinja branches leave their surrounding newlines behind; uncapped,
    the category sections render runs of ten or more blank lines.
    """
    run = 0
    for i, line in enumerate(markdown.splitlines(), start=1):
        if line.strip():
            run = 0
        else:
            run += 1
            assert run <= max_blank, (
                f"{run} consecutive blank lines end at line {i} (cap {max_blank})"
            )


def assert_no_empty_h2(markdown: str) -> None:
    """No two H2 headings have only blank lines between them.

    H3/H4 headings do not count as H2 (`^## (?!#)`), and the separating
    content must be non-blank — a thematic break counts.
    """
    lines = markdown.splitlines()
    previous: int | None = None
    for i, line in enumerate(lines):
        if not _H2_LINE.match(line):
            continue
        if previous is not None:
            between = lines[previous + 1 : i]
            assert any(part.strip() for part in between), (
                f"H2 at line {previous + 1} is followed only by blank lines "
                f"before the next H2 at line {i + 1}"
            )
        previous = i


def assert_markdown_layout(markdown: str) -> None:
    """All four report.md layout rules at once."""
    assert_h3_followed_by_blank(markdown)
    assert_bullets_separated(markdown)
    assert_blank_runs_capped(markdown)
    assert_no_empty_h2(markdown)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")


@pytest.fixture
def result() -> AnalysisResult:
    return AnalysisResult(
        provenance=Provenance(
            sample_id="testsample",
            source="AncestryDNA",
            snp_count=677_427,
            build_original=37,
            build_final=38,
            chip="GSA v3",
        ),
        prs=[
            PRSFinding(
                pgs_id="PGS000125",
                trait="Type 2 diabetes",
                score=77.5,
                percentile=3.1,
                variants_matched=80,
                variants_total=80,
                variants_maf_filled=8,
                weight_mass_coverage=1.0,
                effective_coverage=1.0,
                origin=GenotypeOrigin.MEASURED,
            )
        ],
        clinical=[
            ClinicalFinding(
                rsid="rs1801133",
                chrom="1",
                pos=11_856_378,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="MTHFR",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Homocystinuria"],
            )
        ],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate metabolizer",
                drugs=["clopidogrel"],
            ),
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="Copy number is invisible to an array.",
                drugs=["codeine"],
            ),
        ],
    )


class TestLimitedClinicalMarkdown:
    def test_block_renders_only_when_limited_clinical_is_nonempty(
        self, result, settings
    ):
        heading = "Limited evidence (single submitter) - shown because you asked"
        assert heading not in render_markdown(result, settings)
        result.clinical.append(
            ClinicalFinding(
                rsid="rs4444444",
                chrom="1",
                pos=4444,
                ref="A",
                alt="G",
                genotype="0/1",
                zygosity="heterozygous",
                gene="LIMGENE",
                clinical_significance="Pathogenic",
                review_status="criteria_provided,_single_submitter",
                review_stars=1,
                evidence_tier="limited",
                origin=GenotypeOrigin.MEASURED,
            )
        )
        markdown = render_markdown(result, settings)
        assert heading in markdown
        assert "<details>" in markdown and "rs4444444" in markdown


class TestCarrierCoverageMarkdown:
    def test_table_renders_and_empty_is_absent(self, result, settings):
        row = CarrierCoverage(
            gene="CFTR",
            condition="Cystic fibrosis",
            inheritance="AR",
            callable=True,
            note="coverage",
            sites_total=1,
            assayed=1,
            imputed=0,
            not_covered=0,
        )
        result.carrier_coverage = [row]
        markdown = render_markdown(result, settings)
        h2s = _markdown_h2s(markdown)
        assert "Carrier screening" in h2s
        assert "Carrier screening: what this array could see" not in h2s
        assert "Cystic fibrosis" in markdown
        assert "1 assayed" in markdown
        assert "Sites this run could read" not in markdown
        assert "Assayed / imputed / not covered" in markdown
        assert (
            "Finding nothing at the **assayed** sites says only that those sites were checked"
            in markdown
        )
        assert "Imputed counts are inferred, not tested." in markdown
        empty = render_markdown(
            result.model_copy(update={"carrier_coverage": []}), settings
        )
        assert "Carrier screening" not in _markdown_h2s(empty)


class TestMarkdownEscaping:
    def test_html_is_neutralized(self):
        """The Markdown may be rendered to HTML later; raw tags must not survive."""
        assert "<script>" not in md_escape("<script>alert(1)</script>")

    def test_table_pipes_are_escaped(self):
        """An unescaped pipe in a trait name silently restructures the table."""
        assert md_escape("a|b") == r"a\|b"

    def test_newlines_are_flattened(self):
        """A newline inside a table cell breaks the row."""
        assert "\n" not in md_escape("line one\nline two")

    def test_none_becomes_empty(self):
        assert md_escape(None) == ""

    def test_external_trait_name_is_escaped_in_output(self, result, settings):
        """A backslash before "<" is what makes it literal, so assert on that.

        Checking for the bare substring would fail on correctly escaped output:
        "\\<img" still contains "<img".
        """
        result.prs[0].trait = "<img src=x onerror=alert(1)>"
        markdown = render_markdown(result, settings)
        assert re.search(r"(?<!\\)<img", markdown) is None
        assert r"\<img" in markdown


class TestMarkdownContent:
    def test_disclaimer_is_present(self, result, settings):
        assert "not a medical test" in render_markdown(result, settings).lower()

    def test_recommendations_are_rendered(self, result, settings):
        markdown = render_markdown(result, settings)
        assert "Look into this" in _markdown_h2s(markdown)
        assert "CYP2C19" in markdown

    def test_uncallable_gene_is_shown(self, result, settings):
        assert "CYP2D6" in render_markdown(result, settings)

    def test_maf_filled_count_is_shown(self, result, settings):
        assert "8 filled" in render_markdown(result, settings)

    def test_duplicate_removal_is_disclosed(self, result, settings):
        """The export count overstates the analysed VCF once duplicates go."""
        result.provenance.duplicate_positions_removed = 656
        markdown = render_markdown(result, settings)
        assert "676,771" in markdown  # 677,427 - 656
        assert "656 duplicate positions dropped" in markdown

    def test_no_duplicate_line_when_none_were_removed(self, result, settings):
        result.provenance.duplicate_positions_removed = 0
        assert "duplicate positions dropped" not in render_markdown(result, settings)

    def test_reproduction_command_is_included(self, result, settings):
        """The report has to say how it was made, or it is not repeatable."""
        assert "gene-analyser run" in render_markdown(result, settings)

    def test_empty_result_still_renders(self, settings):
        """A report from a bare ingest must not crash on missing sections."""
        bare = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        markdown = render_markdown(bare, settings)
        assert "Genetic analysis" in markdown


class TestMarkdownLayout:
    """Whitespace rules for the rendered Markdown (issue #227).

    The defects come from Jinja trimming in report.md.j2, not from content:
    card headings glued to their headline, bullets joined onto one line,
    and blank-line runs where empty branches leave their newlines behind.
    """

    def _card(self, **overrides) -> PanelFinding:
        values = dict(
            id="rs-synthetic",
            name="Synthetic Trait Marker",
            gene="SYNTH1",
            category=Category.NUTRITION,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Synthetic Paper 2020",
            headline="A synthetic headline about SYNTH1.",
            function="SYNTH1 helps the body process fictional nutrients.",
            story="The synthetic paper found an association in a made-up cohort.",
            for_you="One copy: slightly different from the usual synthetic call.",
        )
        values.update(overrides)
        return PanelFinding(**values)

    def test_result_fixture_passes_all_layout_rules(self, result, settings):
        """The representative report: PRS bullets make the bullet rule
        non-vacuous, and every section the fixture populates renders."""
        markdown = render_markdown(result, settings)
        assert "- **Type 2 diabetes:**" in markdown  # bullet rule has material
        assert_markdown_layout(markdown)

    def test_genotype_card_renders_headline_and_bullets_on_their_own_lines(
        self, result, settings
    ):
        result.panel = [self._card()]
        markdown = render_markdown(result, settings)
        assert_markdown_layout(markdown)

        lines = markdown.splitlines()
        heading = next(
            i for i, line in enumerate(lines) if line.startswith("### SYNTH1")
        )
        expected = [
            "### SYNTH1 — Synthetic Trait Marker (noteworthy)",
            "",
            "A synthetic headline about SYNTH1.",
            "",
            "- What the gene does: SYNTH1 helps the body process fictional nutrients.",
            "- Your genotype: `1/1`",
            "- What this means for you: One copy: slightly different from the "
            "usual synthetic call.",
            "- What the paper found: The synthetic paper found an association "
            "in a made-up cohort.",
            "- Source: Synthetic Paper 2020",
        ]
        for offset, want in enumerate(expected):
            assert lines[heading + offset] == want, (
                f"card line {offset} ({want[:30]!r}...) is misplaced: "
                f"{lines[heading + offset]!r}"
            )

    def test_card_without_headline_still_keeps_a_blank_after_the_heading(
        self, result, settings
    ):
        result.panel = [self._card(headline=None, story=None)]
        markdown = render_markdown(result, settings)
        assert_markdown_layout(markdown)
        lines = markdown.splitlines()
        heading = next(
            i for i, line in enumerate(lines) if line.startswith("### SYNTH1")
        )
        assert lines[heading + 1] == ""
        assert lines[heading + 2].startswith("- What the gene does:")

    def test_polygenic_bullets_are_one_per_line(self, result, settings):
        """Two models of one trait exercise the pair-note conditional that
        used to eat the newline before the next loop iteration."""
        result.prs.append(
            result.prs[0].model_copy(
                update={
                    "pgs_id": "PGS000004",
                    "trait": "Type 2 diabetes (replication)",
                    "score": 1.2,
                    "percentile": 91.0,
                }
            )
        )
        markdown = render_markdown(result, settings)
        assert_markdown_layout(markdown)
        bullets = [
            line
            for line in markdown.splitlines()
            if line.startswith("- **Type 2 diabetes")
        ]
        assert len(bullets) == 2
        for line in bullets:
            # One bullet, one line: a joined bullet would carry the next
            # label on the same physical line.
            assert line.count("- **") == 1

    def test_bare_result_has_no_blank_runs_or_empty_h2s(self, settings):
        bare = AnalysisResult(
            provenance=Provenance(sample_id="s", source="AncestryDNA")
        )
        markdown = render_markdown(bare, settings)
        assert_markdown_layout(markdown)

    def test_profile_and_guidelines_layout(self, result, settings):
        result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        markdown = render_markdown(result, settings)
        assert (
            "<summary>Screening that applies to your age and sex</summary>" in markdown
        )
        assert "Screening that applies to your age and sex" not in _markdown_h2s(
            markdown
        )
        assert_markdown_layout(markdown)


class TestMarkdownStructure:
    """A cell containing an unescaped pipe adds a column and silently reshapes
    the table, which is the failure a forgotten `|md` produces."""

    def test_every_table_is_well_formed(self, result, settings):
        result.prs[0].absolute_risk_pct = 0.4
        lines = render_markdown(result, settings).splitlines()
        tables = 0
        i = 0
        while i < len(lines):
            if not lines[i].startswith("|"):
                i += 1
                continue
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            tables += 1
            assert len(block) >= 2, f"table {tables} has no body"
            assert re.match(r"^\|[\s:-]+\|", block[1]), (
                f"table {tables} is missing its separator row: {block[1][:60]}"
            )
            widths = {len(re.split(r"(?<!\\)\|", row)) for row in block}
            assert len(widths) == 1, (
                f"table {tables} has inconsistent column counts {sorted(widths)}; "
                "a cell probably contains an unescaped pipe"
            )
        assert tables >= 3

    def test_a_pipe_in_external_text_does_not_break_a_table(self, result, settings):
        result.prs[0].trait = "Diabetes | mellitus"
        lines = render_markdown(result, settings).splitlines()
        rows = [line for line in lines if line.startswith("| Diabetes")]
        assert rows, "the score row disappeared"
        assert r"\|" in rows[0]


class TestFormatsAgree:
    def test_both_formats_carry_the_same_recommendations(self, result, settings):
        """One context feeds both; the guard is that neither drops items."""
        titles = [r.title for r in build_context(result, settings)["recommendations"]]
        assert titles
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        for title in titles:
            # Compared on the leading token so Markdown's backslash escaping of
            # punctuation does not make an identical item look different.
            head = title.split()[0].strip(":")
            assert head in html
            assert head in markdown

    def test_both_formats_carry_the_same_worth_acting_on_rows(self, result, settings):
        """The 'Look into this' block (#46) must not drop or reorder rows
        between formats — a format-specific split is exactly where one row
        could silently land in the wrong section or the wrong order."""
        titles = [r.title for r in build_context(result, settings)["worth_acting_on"]]
        assert titles, "fixture must contain at least one actionable recommendation"
        heads = [title.split()[0].strip(":") for title in titles]

        html = render(result, settings)
        markdown = render_markdown(result, settings)

        for head in heads:
            assert head in html
            assert head in markdown

        # Same order in both formats, and all of it above "Worth knowing":
        # each successive lookup starts after the previous match, so this
        # only succeeds if the heads appear in the same relative order.
        html_boundary = html.index("<h2>Worth knowing</h2>")
        md_boundary = markdown.index("## Worth knowing")
        for text, boundary, look in (
            (html, html_boundary, "<h2>Look into this</h2>"),
            (markdown, md_boundary, "Look into this"),
        ):
            pos = text.index(look)
            for head in heads:
                pos = text.index(head, pos)
                assert pos < boundary, (
                    f"{head!r} appears after 'Worth knowing' in "
                    f"{'HTML' if text is html else 'Markdown'}"
                )

    def test_both_formats_withhold_the_same_scores(self, result, settings):
        """Withheld in both, and named once in each -- in the withheld table,
        with the same reason, never as a scored row (issue #70 item 4)."""
        result.prs[0].weight_mass_coverage = 0.2
        for text in (render_markdown(result, settings), render(result, settings)):
            assert text.count("PGS000125") == 1
            assert text.index("Scores withheld") < text.index("PGS000125")
            assert "only 20% of the score" in text

    def test_both_formats_show_the_same_absolute_risk_figures(self, result, settings):
        """One formatter feeds both templates, so a small and a large figure
        must render identically in each -- including the #94-sensitive decimal."""
        result.prs[0].absolute_risk_pct = 0.4
        result.prs.append(
            PRSFinding(
                pgs_id="PGS000004",
                trait="Breast cancer",
                score=1.23,
                percentile=92.0,
                weight_mass_coverage=0.95,
                effective_coverage=0.95,
                variants_total=313,
                variants_matched=300,
                match_rate=0.96,
                absolute_risk_pct=12.0,
            )
        )
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        assert "0.4%" in html
        assert "0.4%" in markdown
        assert "12%" in html
        assert "12%" in markdown


class TestWriting:
    def test_write_markdown_lands_beside_the_html(self, result, settings):
        path = write_markdown(result, settings)
        assert path.name == "report.md"
        assert path.read_text(encoding="utf-8").startswith("# Genetic analysis")

    def test_write_all_produces_every_format(self, result, settings):
        paths = write_all(result, settings)
        # The fixture's measured MTHFR P/LP call generates a confirmatory
        # recommendation, so the GP handoff card is produced too (issue #228:
        # the confirmatory category is actionable on an off-list gene).
        assert {p.name for p in paths} == {
            "report.html",
            "report.md",
            "pgx-card.html",
            "pgx.fhir.json",
            "gp-card.html",
        }
        assert all(p.exists() for p in paths)


class TestProfileMarkdown:
    def test_no_profile_identical_to_explicit_none(self, result, settings, monkeypatch):
        import copy

        from gene_analyser import report as report_module

        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        a = render_markdown(result, settings)
        other = copy.deepcopy(result)
        other.profile = None
        b = render_markdown(other, settings)
        assert a == b

    def test_profile_row_and_matched_drug_appear(self, result, settings):
        result.profile = Profile(medications=["clopidogrel 75mg"])
        markdown = render_markdown(result, settings)
        assert "Profile" in markdown
        assert "clopidogrel" in markdown.lower()

    def test_medication_name_is_escaped(self, result, settings):
        result.profile = Profile(medications=["weird | drug <b>x</b> `y`"])
        markdown = render_markdown(result, settings)
        assert "| drug" not in markdown or r"\|" in markdown
        assert "<b>x</b>" not in markdown


class TestRenderMetadataMarkdown:
    """Issue #232: the profile nudge and the two provenance dates."""

    def test_nudge_shows_only_when_no_profile(self, result, settings):
        md = render_markdown(result, settings)
        assert "No profile supplied. Add" in md
        assert (
            "(age, sex at birth, medicines) for medication matching and age-based screening."
            in md
        )
        nudge = next(line for line in md.splitlines() if "No profile supplied" in line)
        assert re.search(r"(?<!\\)<sample>", nudge) is None
        assert r"\<sample\>" in nudge
        result.profile = Profile(medications=["clopidogrel"])
        assert "No profile supplied" not in render_markdown(result, settings)

    def test_both_dates_render_as_separate_rows(self, result, settings, monkeypatch):
        from gene_analyser import report as report_module

        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result.provenance = result.provenance.model_copy(
            update={"analysed_at": datetime(2020, 1, 1, 0, 0, tzinfo=UTC)}
        )
        md = render_markdown(result, settings)
        assert "| Data analysed | 2020-01-01 00:00 UTC |" in md
        assert "| Report rendered | 2030-01-01 12:00 UTC |" in md
        assert md.index("| Data analysed |") < md.index("| Report rendered |")


class TestGuidelineProvenanceMarkdown:
    """Tests for distinct rendering of demographic guideline recommendations in Markdown (issue #47)."""

    def test_guideline_section_and_provenance_markers_appear(self, result, settings):
        result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        markdown = render_markdown(result, settings)
        assert (
            "<summary>Screening that applies to your age and sex</summary>" in markdown
        )
        assert "Screening that applies to your age and sex" not in _markdown_h2s(
            markdown
        )
        assert "— *not a genetic finding*" in markdown
        assert "**Nothing in this section came from your DNA.**" in markdown
        assert "- **Basis:** age and sex, not DNA" in markdown

        guideline_slice = _details_fold(
            markdown, "Screening that applies to your age and sex"
        )
        assert "- **Evidence:** `established`" not in guideline_slice
        assert "Ask your GP whether this program applies to you." in guideline_slice

    def test_prs_tails_headed_polygenic_in_markdown(self, result, settings):
        markdown = render_markdown(result, settings)
        assert "#### Polygenic risk" in markdown
        assert "#### Screening discussion" not in markdown

    def test_old_provenance_label_renamed_to_citation(self, result, settings):
        result.profile = Profile(age=52, sex_at_birth=SexAtBirth.FEMALE)
        markdown = render_markdown(result, settings)
        assert "*Provenance:" not in markdown
        assert "*Citation:" in markdown

    def test_guideline_citation_with_metacharacters_is_escaped(
        self, result, settings, monkeypatch
    ):
        import gene_analyser.recommend as recommend_module
        from gene_analyser.recommend import Category as RecCategory
        from gene_analyser.recommend import (
            EvidenceGrade,
            Recommendation,
            RecommendationProvenance,
        )

        def fake_build(res, settings):
            return [
                Recommendation(
                    title="Test screening",
                    action="do test",
                    rationale="because age",
                    category=RecCategory.SCREENING,
                    grade=EvidenceGrade.ESTABLISHED,
                    source="src",
                    citation="a | b <x>",
                    gene=None,
                    provenance=RecommendationProvenance.DEMOGRAPHIC,
                )
            ]

        monkeypatch.setattr(recommend_module, "build", fake_build)
        markdown = render_markdown(result, settings)
        assert r"a \| b" in markdown
        assert "a | b" not in markdown
        assert "<x>" not in markdown


class TestPolygenicPresentationMarkdown:
    """Issue #235: polygenic presentation grouped by trait with single outer-tenth table in Markdown."""

    def test_polygenic_presentation_one_row_per_trait_markdown(self, result, settings):
        a = PRSFinding(
            pgs_id="PGS_A",
            trait="Type 2 diabetes",
            score=1.23,
            percentile=40.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        b = PRSFinding(
            pgs_id="PGS_B",
            trait="Type 2 diabetes (based on SNPs associated with body mass index)",
            score=1.23,
            percentile=55.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.80,
            variants_total=100,
            variants_matched=80,
        )
        c = PRSFinding(
            pgs_id="PGS_C",
            trait="Type 2 diabetes",
            score=1.23,
            percentile=65.0,
            ancestry_used="EAS",
            ancestry_match="mismatched",
            dev_ancestry="European",
            weight_mass_coverage=0.99,
            variants_total=100,
            variants_matched=99,
        )
        cad = PRSFinding(
            pgs_id="PGS_CAD",
            trait="Coronary artery disease",
            score=1.23,
            percentile=95.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        glaucoma = PRSFinding(
            pgs_id="PGS_GLC",
            trait="Glaucoma",
            score=1.23,
            percentile=92.0,
            ancestry_used="EAS",
            ancestry_match="matched",
            weight_mass_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        res = AnalysisResult(
            provenance=result.provenance,
            prs=[a, b, c, cad, glaucoma],
            ancestry=AncestryResult(
                panel="1000g",
                superpopulation="EAS",
                confidence=0.99,
                probabilities=dict(EAS=0.99),
                coverage=0.95,
                n_variants_used=1000,
            ),
        )
        md = render_markdown(res, settings)

        # Chapter polygenic tables have no raw Score column header
        assert "| Trait | Score |" not in md
        assert "| Trait | Rank | Models | Coverage | Coverage confidence |" in md

        # Disagreement note appears once
        assert md.count("25 percentile points") == 1
        assert md.count("Model choice, not your DNA") == 1

        # Metabolism chapter has exactly one data row for Type 2 diabetes
        assert "## Metabolism" in md
        metabolism_md = md.split("## Metabolism")[1].split("## ")[0]
        assert "| Score |" not in metabolism_md
        assert "| 1.230 |" not in md
        data_rows = [
            line
            for line in metabolism_md.splitlines()
            if line.startswith("| ")
            and not line.startswith("| Trait")
            and not line.startswith("|---")
        ]
        assert len(data_rows) == 1
        assert "Type 2 diabetes" in data_rows[0]
        assert "PGS\\_A" in data_rows[0]
        assert "PGS\\_B" not in data_rows[0]
        assert "PGS\\_C" not in data_rows[0]
        assert "3, range 40th to 65th" in data_rows[0]

        # Outer-tenth table under Polygenic risk
        assert "#### Polygenic risk" in md
        poly_block = _until_next_h2(md.split("#### Polygenic risk")[1])
        assert md.count("This is a genetic rank, not a test for a disease.") == 1
        assert (
            md.count(
                "Mention it at a GP visit only if you already talk about this condition."
            )
            == 1
        )
        assert "| Trait | Rank | Models | Chapter |" in poly_block
        poly_table_rows = [
            line
            for line in poly_block.splitlines()
            if line.startswith("| ")
            and not line.startswith("| Trait")
            and not line.startswith("|---")
        ]
        assert len(poly_table_rows) == 2
        assert any(
            "Coronary artery disease" in r and "Heart, blood and circulation" in r
            for r in poly_table_rows
        )
        assert any("Glaucoma" in r and "Eyes and senses" in r for r in poly_table_rows)
        assert not any("Type 2 diabetes" in r for r in poly_table_rows)


class TestHaplogroupsMarkdown:
    def test_haplogroups_renders_in_markdown(self, result, settings):
        result.haplogroups = HaplogroupResult(
            mt_haplogroup="H2a2a1",
            mt_quality="0.9124",
            mt_sites_used=4,
            mt_tool="Haplogrep",
            mt_tool_version="3.3.2",
            mt_tree="phylotree-rcrs@17.2",
            y_haplogroup="R1b1a1b",
            y_sites_used=12,
            y_tool="yhaplo",
            y_tool_version="2.1.18",
        )
        md = render_markdown(result, settings)
        h2s = _markdown_h2s(md)
        assert "Ancestry and haplogroups" in h2s
        assert "Fitness, appearance and other traits" not in h2s
        ancestry = _h2_section(md, "Ancestry and haplogroups")
        assert "### Haplogroups — for interest only" in ancestry
        assert (
            "Maternal line (mtDNA): **H2a2a1**, from 4 mitochondrial site(s)."
            in ancestry
        )
        assert "Haplogrep quality" not in md
        assert "0.9124" not in md
        assert "Paternal line (Y): **R1b1a1b** — from 12 Y site(s)." in ancestry
        assert (
            "Called with Haplogrep 3.3.2 (phylotree-rcrs@17.2) and yhaplo 2.1.18."
            in ancestry
        )

    def test_haplogroups_escaping_in_markdown(self, result, settings):
        result.haplogroups = HaplogroupResult(
            mt_haplogroup="H<test>",
            mt_quality="0.9|0",
            mt_sites_used=1,
            y_haplogroup=None,
            y_reason="no Y | variants <found>",
        )
        md = render_markdown(result, settings)
        assert r"H\<test\>" in md or "H&lt;" in md or r"\<test\>" in md
        assert "<test>" not in md
        assert r"\|" in md

    def test_haplogroups_none_does_not_render(self, result, settings):
        result.haplogroups = None
        md = render_markdown(result, settings)
        assert "### Haplogroups — for interest only" not in md
        assert "### Haplogroups" not in md
        assert "Ancestry and haplogroups" not in _markdown_h2s(md)


class TestPanelImputationMarkdown:
    def _finding(self, dr2=0.95):
        return PanelFinding(
            id="md-imputed",
            name="Markdown imputed",
            gene="GENE",
            category=Category.NUTRITION,
            tier="supported",
            genotype="0/1",
            interpretation="one copy",
            status=PanelStatus.IMPUTED,
            citation="Paper",
            dr2=dr2,
        )

    def test_imputed_block_and_dr2(self, result, settings):
        md = render_markdown(
            result.model_copy(update={"panel": [self._finding()]}), settings
        )
        assert "### Catalogue — imputed" in md
        assert "0.95" in md

    def test_imputed_block_absent_and_none_dr2_is_dash(self, result, settings):
        assert "### Catalogue — imputed" not in render_markdown(result, settings)
        md = render_markdown(
            result.model_copy(update={"panel": [self._finding(None)]}), settings
        )
        assert "### Catalogue — imputed" in md and "| — | one copy" in md


class TestImputationMarkdown:
    def test_imputed_table_carries_caveat_wording(self, result, settings):
        result.clinical.append(
            ClinicalFinding(
                rsid="rs999999",
                chrom="1",
                pos=100,
                ref="A",
                alt="G",
                genotype="0/1",
                zygosity="heterozygous",
                gene="MYGENE",
                clinical_significance="Pathogenic",
                review_stars=2,
                origin=GenotypeOrigin.IMPUTED,
                dr2=0.92,
            )
        )
        md = render_markdown(result, settings)
        assert "not a reason to book a genetics test" in md


class TestImputationBannerMarkdown:
    def test_skipped_banner_rendered(self, result, settings):
        result.imputation_status = "skipped"
        md = render_markdown(result, settings)
        assert "Only the variants the chip measured were used" in md

    def test_stale_banner_rendered(self, result, settings):
        result.imputation_status = "stale"
        md = render_markdown(result, settings)
        assert "Older filled-in DNA did not match this file" in md

    def test_reused_banner_rendered(self, result, settings):
        result.imputation_status = "reused"
        md = render_markdown(result, settings)
        assert "Filled-in DNA was reused from an earlier run" in md

    def test_none_status_renders_no_banner(self, result, settings):
        result.imputation_status = None
        md = render_markdown(result, settings)
        assert "Only the variants the chip measured were used" not in md
        assert "Older filled-in DNA did not match this file" not in md
        assert "Filled-in DNA was reused from an earlier run" not in md


class TestArchivedPanelCollapseMarkdown:
    def test_not_on_chip_is_not_a_table_row(self, result, settings):
        result.clinical = []
        result.panel = [
            PanelFinding(
                id="rs-unmeasured",
                name="UnmeasuredTagSNP",
                gene="GENEX",
                category=Category.NUTRITION,
                tier="supported",
                genotype="0/0",
                interpretation="Not assayed",
                status=PanelStatus.NOT_ON_CHIP,
                citation="Paper 2020",
            )
        ]
        md = render_markdown(result, settings)
        assert "UnmeasuredTagSNP" not in md
        assert "not_on_chip" not in md
        assert "1 catalogue entry not measured on this chip." in md
        assert "## Nutrition" not in md

    def test_empty_chapters_omitted_in_markdown(self, settings):
        prov_only = AnalysisResult(
            provenance=Provenance(
                sample_id="testsample",
                source="AncestryDNA",
                snp_count=677_427,
                build_original=37,
                build_final=38,
                chip="GSA v3",
            )
        )
        md = render_markdown(prov_only, settings)
        h2s = _markdown_h2s(md)
        assert "Data quality" not in h2s
        assert "<summary>Data quality</summary>" in md
        assert "Appendix" in h2s
        assert "Cancer" not in h2s
        assert "Metabolism" not in h2s
        assert "Heart, blood and circulation" not in h2s
        assert "Kidney and urinary" not in h2s
        assert "Brain and nervous system" not in h2s
        assert "Eyes and senses" not in h2s
        assert "Immunity and infection" not in h2s
        assert "Nutrition" not in h2s
        assert "Fitness, appearance and other traits" not in h2s
        assert "Carrier status and family" not in h2s
        assert "Carrier screening" not in h2s
        assert "Research traits" not in h2s
        assert "Other traits, not yet sorted" not in h2s
        assert "Medicines" in h2s
        assert "The pharmacogenomics stage did not run." in md

    def test_exception_is_table_row(self, result, settings):
        result.panel = [
            PanelFinding(
                id="rs-exception",
                name="ExceptionSNP",
                gene="F5",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/1",
                interpretation="Heterozygous carrier of Factor V Leiden.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            )
        ]
        md = render_markdown(result, settings)
        assert "ExceptionSNP" in md
        assert (
            "| F5 | ExceptionSNP | `0/1` | Heterozygous carrier of Factor V Leiden. | supported |"
            in md
        )

    def test_typical_measured_is_count_only(self, result, settings):
        result.panel = [
            PanelFinding(
                id="rs-typical",
                name="TypicalSNP",
                gene="LPA",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="0/0",
                interpretation="No copies of the raising allele.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            )
        ]
        md = render_markdown(result, settings)
        assert "TypicalSNP" not in md
        assert "1 typical genotype — not listed." in md


class TestMedicinesOneChapterMarkdown:
    """Chunk 10 / #236. Medicines chapter once; gap heading gone from the static report."""

    def test_medicines_chapter_appears_once_and_gap_heading_absent(
        self, result, settings
    ):
        md = render_markdown(result, settings)
        assert md.count("## Medicines") == 1
        assert "This chip could not read" not in md


class TestClinVarPlainNamesMarkdown:
    """Issue #208: plain-language ClinVar condition names and clean significance in Markdown."""

    def test_markdown_render_catalogue_name_wins(self, result, settings):
        hfe_clinical = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic/Pathogenic,_low_penetrance|risk_factor",
            review_stars=3,
            conditions=[
                "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2",
                "Hereditary hemochromatosis",
            ],
            origin=GenotypeOrigin.MEASURED,
        )
        hfe_panel = PanelFinding(
            id="rs1800562",
            rsid="rs1800562",
            name="Haemochromatosis C282Y",
            gene="HFE",
            category=Category.CARRIER_FAMILY,
            tier="supported",
            genotype="0/1",
            interpretation="One copy of C282Y.",
            status=PanelStatus.MEASURED,
            citation="ClinVar",
        )
        result.clinical = [hfe_clinical]
        result.panel = [hfe_panel]
        md = render_markdown(result, settings)
        assert "| Haemochromatosis C282Y |" in md
        assert "TRANSFERRIN SERUM LEVEL" not in md
        assert "| Pathogenic/Pathogenic, low penetrance |" in md
        assert "|risk_factor" not in md
        assert "One copy of C282Y." in md

    def test_markdown_render_no_catalogue_row(self, result, settings):
        hfe_clinical = ClinicalFinding(
            rsid="rs1800562",
            chrom="6",
            pos=26093141,
            ref="G",
            alt="A",
            genotype="0/1",
            zygosity="heterozygous",
            gene="HFE",
            clinical_significance="Pathogenic/Pathogenic,_low_penetrance|risk_factor",
            review_stars=3,
            conditions=[
                "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2",
                "Hereditary hemochromatosis",
            ],
            origin=GenotypeOrigin.MEASURED,
        )
        result.clinical = [hfe_clinical]
        result.panel = []
        md = render_markdown(result, settings)
        assert "| Hereditary hemochromatosis |" in md
        assert (
            "TRANSFERRIN SERUM LEVEL QUANTITATIVE TRAIT LOCUS 2, Hereditary hemochromatosis"
            not in md
        )
        assert "| Pathogenic/Pathogenic, low penetrance |" in md
        assert "|risk_factor" not in md

    def test_markdown_escaping_pipe_in_name(self, result, settings):
        finding = ClinicalFinding(
            rsid="rs999",
            chrom="1",
            pos=100,
            ref="A",
            alt="G",
            genotype="0/1",
            zygosity="heterozygous",
            gene="GENE",
            clinical_significance="Pathogenic",
            review_stars=2,
            conditions=["Some condition"],
            origin=GenotypeOrigin.MEASURED,
        )
        panel = PanelFinding(
            id="rs999",
            rsid="rs999",
            name="Name | with pipe",
            gene="GENE",
            category=Category.CARRIER_FAMILY,
            tier="supported",
            genotype="0/1",
            interpretation="Interpretation text.",
            status=PanelStatus.MEASURED,
            citation="ClinVar",
        )
        result.clinical = [finding]
        result.panel = [panel]
        md = render_markdown(result, settings)
        assert r"Name \| with pipe" in md


class TestNamedGenotypeCardsAndListsMarkdown:
    """Issue #237 / Chunk 11: Markdown cards and per-chapter lists."""

    @pytest.fixture
    def three_findings(self):
        f1 = PanelFinding(
            id="rs-ref-story",
            name="Ref Story Variant",
            gene="GENE1",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype. About the same as most people.",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
            headline="A story headline",
            story="Study observed a finding in a large cohort",
            named=False,
        )
        f2 = PanelFinding(
            id="rs-noteworthy",
            name="Noteworthy Variant",
            gene="GENE2",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="1/1",
            interpretation="Two copies is unusual for this marker.",
            status=PanelStatus.MEASURED,
            citation="Paper 2021",
            headline="Noteworthy headline",
            story="Study observed higher risk in homozygotes",
            noteworthy_genotypes=["1/1"],
            named=False,
        )
        f3 = PanelFinding(
            id="rs-named-gap",
            name="Famous Gap Variant",
            gene="GENE3",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype=None,
            interpretation="Variant not assayed on this array",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2022",
            named=True,
        )
        return [f1, f2, f3]

    def test_three_findings_markdown(self, result, settings, three_findings):
        result.panel = three_findings
        md = render_markdown(result, settings)

        assert "Your genotypes" not in _markdown_h2s(md)
        assert "### GENE2 — Noteworthy Variant (noteworthy)" in md
        assert "### GENE1" not in md
        assert "### GENE3" not in md

        chapter = _h2_section(md, "Heart, blood and circulation")
        assert "### GENE2 — Noteworthy Variant (noteworthy)" in chapter
        assert "Ref Story Variant" not in chapter.split("### GENE2")[0]
        assert "### GENE1" not in chapter

        # Also checked and Could not be checked lines
        assert "Also checked, usual result: Ref Story Variant." in md
        assert "Could not be checked on this input: Famous Gap Variant." in md
        assert "Also checked, usual result: Ref Story Variant." in chapter
        assert "Could not be checked on this input: Famous Gap Variant." in chapter
        assert "- Famous Gap Variant: Variant not assayed on this array" in md

        # Coverage line
        assert "Catalogue: 2 measured, 0 imputed, 1 not on this chip." in md

        # Empty typical rest does not show count line
        assert "typical genotype" not in md

    def test_markdown_typical_rest_count_with_collapsed_entries(
        self, result, settings, three_findings
    ):
        f4 = PanelFinding(
            id="rs-plain-typical",
            name="Plain Typical Variant",
            gene="GENE4",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype.",
            status=PanelStatus.MEASURED,
            citation="Paper 2023",
            named=False,
        )
        result.panel = [*three_findings, f4]
        md = render_markdown(result, settings)

        # 1 typical genotype left in rest
        assert "1 typical genotype — not listed." in md
        assert "Also checked, usual result: Ref Story Variant." in md
        assert "Could not be checked on this input: Famous Gap Variant." in md

    def test_not_an_all_clear_sentence_markdown(self, result, settings):
        f1 = PanelFinding(
            id="rs-ref-story",
            name="Ref Story Variant",
            gene="GENE1",
            category=Category.HEART_BLOOD,
            tier="supported",
            genotype="0/0",
            interpretation="Usual genotype. About the same as most people.",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
            headline="A story headline",
            story="Study observed a finding in a large cohort",
            named=False,
        )
        result.panel = [f1]
        md = render_markdown(result, settings)
        assert (
            "That is not an all-clear — this catalogue does not test every variant."
            in md
        )
        assert (
            md.count(
                "That is not an all-clear — this catalogue does not test every variant."
            )
            == 1
        )


def _reportable_prs(trait: str, pgs_id: str) -> PRSFinding:
    return PRSFinding(
        pgs_id=pgs_id,
        trait=trait,
        score=1.23,
        percentile=80.0,
        weight_mass_coverage=0.95,
        effective_coverage=0.95,
        variants_total=100,
        variants_matched=95,
        coverage_tier="reliable",
    )


def _withheld_prs() -> PRSFinding:
    return PRSFinding(
        pgs_id="PGS_WITHHELD",
        trait="Poorly covered trait",
        score=0.5,
        percentile=55.0,
        weight_mass_coverage=0.30,
        effective_coverage=0.30,
        variants_total=1000,
        variants_matched=300,
        coverage_tier="unreliable",
    )


def _rich_haplogroups() -> HaplogroupResult:
    return HaplogroupResult(
        mt_haplogroup="H2a2a1",
        mt_quality="0.9124",
        mt_sites_used=4,
        mt_tool="Haplogrep",
        mt_tool_version="3.3.2",
        mt_tree="phylotree-rcrs@17.2",
        y_haplogroup="R1b1a1b",
        y_sites_used=12,
        y_tool="yhaplo",
        y_tool_version="2.1.18",
    )


class TestReportSectionOrder:
    """Issue #238 slice 12b: markdown H2 spine matches 12a context keys."""

    @pytest.fixture
    def rich_result(self, result: AnalysisResult) -> AnalysisResult:
        return result.model_copy(
            update={
                "prs": [
                    _reportable_prs("Breast cancer", "PGS_CAN"),
                    _reportable_prs("Coronary artery disease", "PGS_HRT"),
                    _reportable_prs("Type 2 diabetes", "PGS_MET"),
                    _reportable_prs("eGFR", "PGS_KID"),
                    _reportable_prs("Alzheimer disease", "PGS_BRN"),
                    _reportable_prs("Glaucoma", "PGS_EYE"),
                    _reportable_prs("Asthma", "PGS_IMM"),
                    _reportable_prs("Vitamin D", "PGS_NUT"),
                    _reportable_prs("Height", "PGS_FIT"),
                    _reportable_prs("white matter", "PGS_RES"),
                    _reportable_prs("Some unmatched phenotype xyz", "PGS_UNS"),
                    _withheld_prs(),
                ],
                "clinical": [
                    ClinicalFinding(
                        rsid="rs-cftr-synth",
                        chrom="7",
                        pos=100,
                        ref="A",
                        alt="G",
                        genotype="0/1",
                        zygosity="heterozygous",
                        gene="CFTR",
                        clinical_significance="Pathogenic",
                        review_stars=3,
                        conditions=["Cystic fibrosis"],
                        origin=GenotypeOrigin.MEASURED,
                    )
                ],
                "carrier_coverage": [
                    CarrierCoverage(
                        gene="CFTR",
                        condition="Cystic fibrosis",
                        inheritance="AR",
                        callable=True,
                        note="coverage",
                        sites_total=1,
                        assayed=1,
                        imputed=0,
                        not_covered=0,
                    )
                ],
                "ancestry": AncestryResult(
                    panel="1000g",
                    superpopulation="EUR",
                    confidence=0.98,
                    probabilities={"EUR": 0.98},
                    coverage=0.85,
                    n_variants_used=4000,
                ),
                "haplogroups": _rich_haplogroups(),
            }
        )

    @pytest.fixture
    def rich_md(self, rich_result: AnalysisResult, settings: Settings) -> str:
        return render_markdown(rich_result, settings)

    def test_rich_fixture_h2_sequence(self, rich_md: str) -> None:
        h2s = _markdown_h2s(rich_md)
        expected = [
            "In brief",
            "Look into this",
            "Worth knowing",
            "Cancer",
            "Heart, blood and circulation",
            "Metabolism",
            "Kidney and urinary",
            "Brain and nervous system",
            "Eyes and senses",
            "Immunity and infection",
            "Nutrition",
            "Fitness, appearance and other traits",
            "Medicines",
            "Carrier screening",
            "Ancestry and haplogroups",
            "Appendix",
        ]
        if "In brief" not in h2s:
            expected = expected[1:]
        assert h2s == expected

        absent = [
            "Recommendations",
            "The rest of the data",
            "Your genotypes",
            "Drug index",
            "Look up a drug",
            "Carrier status and family",
            "Carrier screening: what this array could see",
            "Data quality",
            "Screening that applies to your age and sex",
        ]
        for title in absent:
            assert title not in h2s
        assert "Just a number" not in rich_md

    def test_carrier_screening_has_coverage_then_findings(self, rich_md: str) -> None:
        slice_ = _h2_section(rich_md, "Carrier screening")
        assert "Assayed / imputed / not covered" in slice_
        assert "Directly genotyped" in slice_
        assert "CFTR" in slice_
        assert slice_.index("Assayed / imputed / not covered") < slice_.index(
            "Directly genotyped"
        )

    def test_look_up_a_drug_after_data_quality(self, rich_md: str) -> None:
        assert "Look up a drug" in rich_md
        assert "Data quality" in rich_md
        assert rich_md.index("Data quality") < rich_md.index("Look up a drug")
        h2s = _markdown_h2s(rich_md)
        assert "Look up a drug" not in h2s
        assert "Data quality" not in h2s

    def test_appendix_items_are_details_summary(self, rich_md: str) -> None:
        for summary in (
            "Data quality",
            "Look up a drug",
            "How this report was made",
        ):
            fold = _details_fold(rich_md, summary)
            assert fold.startswith(f"<summary>{summary}</summary>")
            lines = fold.splitlines()
            assert lines[0].strip() == f"<summary>{summary}</summary>"
            assert lines[1] == ""

        cover = rich_md.split("## ", 1)[0]
        assert "| Data quality |" in cover
        assert "No sample-quality problems found" in cover
        assert "| Ancestry |" not in cover

        coverage = "of the model's sites observed"
        assert rich_md.count(coverage) == 1
        dq = _details_fold(rich_md, "Data quality")
        assert coverage in dq
        ancestry = _h2_section(rich_md, "Ancestry and haplogroups")
        assert coverage not in ancestry
        assert "fused across" not in ancestry
        assert "Closest reference super-population: **EUR**." in ancestry
        assert "### Haplogroups — for interest only" in ancestry

    def test_sparse_cancer_only_skips_empty_body_h2s(self, settings: Settings) -> None:
        sparse = AnalysisResult(
            provenance=Provenance(sample_id="sparse", source="AncestryDNA"),
            prs=[_reportable_prs("Breast cancer", "PGS_CAN")],
        )
        md = render_markdown(sparse, settings)
        h2s = _markdown_h2s(md)
        for title in (
            "Look into this",
            "Worth knowing",
            "Cancer",
            "Medicines",
            "Appendix",
        ):
            assert title in h2s
        for title in (
            "Heart, blood and circulation",
            "Metabolism",
            "Kidney and urinary",
            "Brain and nervous system",
            "Eyes and senses",
            "Immunity and infection",
            "Nutrition",
            "Fitness, appearance and other traits",
            "Carrier screening",
            "Ancestry and haplogroups",
        ):
            assert title not in h2s

    def test_rich_fixture_passes_layout_rules(self, rich_md: str) -> None:
        assert_markdown_layout(rich_md)


class TestSectionParity:
    def test_html_and_markdown_have_same_h2_sequence(self):
        r = rich_result()
        s = report_settings()
        html = render(r, s)
        md = render_markdown(r, s)
        ctx = build_context(r, s)

        expected_labels = [
            sec["label"]
            for sec in ctx["sections"]
            if not (sec["empty"] and not sec["always_show"])
        ]
        md_h2s = _markdown_h2s(md)
        assert md_h2s == expected_labels

        html_ids = html_section_ids(html)
        html_labels = [ctx["sections_by_key"][sid]["label"] for sid in html_ids]
        assert html_labels == expected_labels
        assert md_h2s == html_labels

    def test_every_section_item_ref_renders_in_both_formats(self):
        r = rich_result()
        s = report_settings()
        html = render(r, s)
        md = render_markdown(r, s)
        ctx = build_context(r, s)

        html_slices = html_section_slices(html)
        md_slices = markdown_section_slices(md)

        for sec in ctx["sections"]:
            if sec["empty"] and not sec["always_show"]:
                continue
            h_slice = html_slices.get(sec["key"], "")
            m_slice = md_slices.get(sec["label"], "")
            for item in sec["items"]:
                if item["kind"] == "artifact" or item["ref"] is None:
                    continue
                ref = item["ref"]
                label = item["label"]
                in_html = (ref in h_slice) or bool(label and label in h_slice)
                in_md = (ref in m_slice) or bool(label and label in m_slice)
                assert in_html, f"item {item} not found in HTML section {sec['key']}"
                assert in_md, (
                    f"item {item} not found in Markdown section {sec['label']}"
                )

    def test_shared_rows_render_in_both_formats(self):
        r = rich_result()
        s = report_settings()
        html = render(r, s)
        md = render_markdown(r, s)
        ctx = build_context(r, s)

        for tile in ctx["quality_tiles"]:
            assert tile["label"] in html
            assert tile["value"] in html
            assert tile["label"] in md
            assert tile["value"] in md

        for line in ctx["ancestry_lines"]:
            assert line["text"] in html
            assert line["text"] in md

        for row in ctx["imputation_rows"]:
            for col in ("chrom", "input", "conformed", "dropped", "retained", "dr2"):
                val = row[col]
                assert val in html
                assert val in md

        for line in ctx["mt_qc_lines"]:
            assert line in html
            assert line in md

    def test_markdown_layout_rules_pass_on_rich_result(self):
        r = rich_result()
        s = report_settings()
        md = render_markdown(r, s)
        assert_h3_followed_by_blank(md)
        assert_bullets_separated(md)
        assert_blank_runs_capped(md)
        assert_no_empty_h2(md)


class TestChunk14CardCopyDensityMarkdown:
    """Issue #240: Copy density and card layout in Markdown report."""

    @pytest.fixture
    def five_card_result(self) -> AnalysisResult:
        r = rich_result()
        r.pgx = []
        r.profile = None
        r.clinical = [
            ClinicalFinding(
                chrom="1",
                pos=1000 + i,
                ref="A",
                alt="G",
                rsid=f"rs8035790{i}",
                genotype="1/1",
                zygosity="homozygous_alt",
                gene=f"GENE{i}",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                conditions=[],
                origin=GenotypeOrigin.MEASURED,
                population_af=0.005,
                population_af_source="gnomAD",
                frequency_caveat="Frequency caveat text for card",
            )
            for i in range(5)
        ]
        return r

    def test_shared_caveat_rendered_once_per_section(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        slices = markdown_section_slices(md)
        action_slice = slices["Look into this"]
        counts = shared_caveat_counts(action_slice)
        assert counts[recommend.NOT_DIAGNOSTIC] == 1

    def test_exactly_one_details_fold_per_card(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        slices = markdown_section_slices(md)
        action_slice = slices["Look into this"]
        assert action_slice.count("<summary>Details</summary>") == 5

    def test_fold_contains_record_id_and_citation(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        slices = markdown_section_slices(md)
        action_slice = slices["Look into this"]
        ctx = build_context(five_card_result, s)
        cards = ctx["worth_acting_on"]
        assert len(cards) == 5
        fold = _details_fold(action_slice, "Details")
        assert cards[0].source in fold
        assert cards[0].citation in fold

    def test_cover_table_has_no_dr2_and_no_grch(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        cover_end = md.index("---")
        cover_table = md[:cover_end]
        assert "DR2" not in cover_table
        assert "GRCh" not in cover_table

    def test_appendix_contains_dr2_and_grch_with_and_without_imputation(
        self, five_card_result
    ):
        s = report_settings()
        # With imputation
        md_with = render_markdown(five_card_result, s)
        slices_with = markdown_section_slices(md_with)
        app_with = slices_with["Appendix"]
        assert "DR2" in app_with
        assert "GRCh" in app_with

        # Without imputation
        no_imp_result = five_card_result.model_copy(deep=True)
        no_imp_result.imputation = None
        md_without = render_markdown(no_imp_result, s)
        slices_without = markdown_section_slices(md_without)
        app_without = slices_without["Appendix"]
        assert "DR2" in app_without
        assert "GRCh" in app_without

    def test_card_text_not_lost(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        slices = markdown_section_slices(md)
        action_slice = slices["Look into this"]
        assert recommend.NOT_DIAGNOSTIC in action_slice
        fold = _details_fold(action_slice, "Details")
        assert recommend.NOT_DIAGNOSTIC not in fold
        assert "Frequency caveat text for card" in fold

    def test_about_this_file_no_action(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        assert "No action. Listed so this is not silent." not in md
        assert md.count("No action from anything here.") == 1

    def test_markdown_layout_rules_pass(self, five_card_result):
        s = report_settings()
        md = render_markdown(five_card_result, s)
        assert_markdown_layout(md)


@pytest.fixture
def wgs_provenance() -> Provenance:
    return Provenance(
        sample_id="wgs-sample",
        source="vcf",
        source_files=["sample.vcf.gz"],
        source_kind=SourceKind.WGS,
        build_original=38,
        build_detected=False,
        snp_count=4_000_000,
        inferred_sex="Female",
    )


@pytest.fixture
def wgs_result(wgs_provenance: Provenance) -> AnalysisResult:
    return AnalysisResult(
        provenance=wgs_provenance,
        imputation=None,
        clinical=[
            ClinicalFinding(
                chrom="1",
                pos=1000,
                ref="A",
                alt="G",
                rsid="rsWGS0001",
                genotype="0/1",
                zygosity="heterozygous",
                gene="BRCA1",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                conditions=["Hereditary breast ovarian cancer syndrome"],
                origin=GenotypeOrigin.MEASURED,
            ),
        ],
        pgx=[
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            ),
        ],
        panel=[
            PanelFinding(
                id="rs-wgs-panel",
                name="A measured site",
                gene="GENE",
                category=Category.NUTRITION,
                tier="preliminary",
                genotype="0/1",
                interpretation="A genotype at this site.",
                status=PanelStatus.MEASURED,
                citation="Paper 2020",
            ),
        ],
    )


class TestSourceKindWordingMarkdown:
    def test_array_report_still_says_this_chip(self):
        s = report_settings()
        md = render_markdown(rich_result(), s)
        assert "this chip" in md
        assert recommend.NOT_DIAGNOSTIC in md

    def test_wgs_report_says_this_genome(self, wgs_result):
        s = report_settings()
        md = render_markdown(wgs_result, s)
        assert "this genome" in md.lower()
        assert "this chip" not in md.lower()

    def test_not_diagnostic_differs_between_array_and_wgs(self, wgs_result):
        s = report_settings()
        array_md = render_markdown(rich_result(), s)
        wgs_md = render_markdown(wgs_result, s)
        array_sentence = recommend.not_diagnostic(SourceKind.ARRAY)
        wgs_sentence = recommend.not_diagnostic(SourceKind.WGS)
        assert array_sentence != wgs_sentence
        assert array_sentence in array_md
        assert wgs_sentence in wgs_md
        assert array_sentence not in wgs_md

    def test_wgs_report_never_calls_the_input_a_chip(self, wgs_result):
        s = report_settings()
        text = render_markdown(wgs_result, s)
        assert not re.search(r"\b(chip|chips|array|arrays)\b", text, re.I)


def _flag_lines(text: str) -> list[str]:
    """Visible flag lines from markdown or HTML (gene-first bullets / list items)."""
    items = re.findall(r"<li>(.*?)</li>", text, flags=re.I | re.S)
    if items:
        lines = []
        for item in items:
            stripped = re.sub(r"<[^>]+>", "", item).strip()
            if (
                "boxed warning" in stripped.lower()
                or "dosage section" in stripped.lower()
            ):
                lines.append(stripped)
        return lines
    lines = []
    for raw in text.splitlines():
        stripped = raw.strip().lstrip("- ").strip()
        if "boxed warning" in stripped.lower() or "dosage section" in stripped.lower():
            lines.append(stripped)
    return lines


def _flag_lead(line: str) -> str:
    """Gene symbol the flag line starts with, including HLA allele colons."""
    lowered = line.lower()
    for marker in (": boxed warning", ": dosage section"):
        idx = lowered.find(marker)
        if idx >= 0:
            return line[:idx].replace("\\", "").strip()
    return line.split(":", 1)[0].replace("\\", "").strip()


def _flag_genes(lines: list[str]) -> list[str]:
    return [_flag_lead(line) for line in lines]


class TestFdaLabelFlagsReport:
    """Issue #291: FDA label flags in markdown and HTML reports."""

    def test_flagged_pair_renders_boxed_warning_gene_and_tga_caveat(
        self, result, settings
    ):
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        for text in (html, markdown):
            assert "boxed warning" in text
            assert "CYP2C19" in text
            assert "Therapeutic Goods Administration" in text
            assert "TGA" in text

    def test_no_flagged_pair_omits_boxed_warning_and_caveat(self, result, settings):
        result.pgx = [
            PgxFinding(
                gene="CYP3A5",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["tacrolimus"],
            ),
        ]
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        for text in (html, markdown):
            assert "boxed warning" not in text
            assert "Regulator labels" not in text
            assert "Therapeutic Goods Administration" not in text
            assert pgx.FDA_LABEL_CAVEAT not in text
            assert "CYP3A5" in text

    def test_flag_lines_lead_with_the_gene_not_the_drug(self, result, settings):
        result.pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*2",
                phenotype="Intermediate Metabolizer",
                drugs=["clopidogrel"],
            ),
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T (tagged)",
                drugs=["abacavir"],
                tagged=True,
            ),
            PgxFinding(
                gene="VKORC1",
                diplotype="C/T",
                drugs=["warfarin"],
            ),
        ]
        html = render(result, settings)
        markdown = render_markdown(result, settings)
        drugs = {"clopidogrel", "abacavir", "warfarin"}
        html_lines = _flag_lines(html)
        md_lines = _flag_lines(markdown)
        assert html_lines
        assert md_lines
        for line in html_lines + md_lines:
            lead = _flag_lead(line)
            assert lead not in drugs
        html_genes = _flag_genes(html_lines)
        md_genes = _flag_genes(md_lines)
        assert html_genes == md_genes
        assert html_genes == ["CYP2C19", "HLA-B*57:01", "VKORC1"]

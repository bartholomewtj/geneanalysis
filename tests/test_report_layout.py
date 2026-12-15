"""Tests for core report rendering, banners, metadata, profile, and source-kind wording."""

from __future__ import annotations

import re
from datetime import (
    UTC,
    datetime,
)
from pathlib import Path

import pytest

from gene_analyser import recommend
from gene_analyser import report as report_module
from gene_analyser.catalogue import validate as validate_catalogue
from gene_analyser.models import (
    TOPIC_LABELS,
    AnalysisResult,
    Category,
    ClinicalFinding,
    Confidence,
    GenotypeOrigin,
    LimitedEvidence,
    LimitedNote,
    PanelFinding,
    PanelStatus,
    PgxFinding,
    Profile,
    PRSFinding,
    SexAtBirth,
    SourceKind,
)
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.report import (
    SYNTHETIC_BANNER,
    build_context,
    plain_significance,
    render,
    render_card,
    render_gp_card,
    render_markdown,
    write,
)

from ._report_helpers import (
    _assert_no_external_requests,
    _story_finding,
)
from ._report_helpers import full_result as full_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings
from ._report_helpers import wgs_provenance as wgs_provenance
from ._report_helpers import wgs_result as wgs_result


class TestRendering:
    def test_limited_defaults_false(self, full_result, settings):
        assert build_context(full_result, settings)["limited"] is False
        assert build_context(full_result, settings, limited=True)["limited"] is True

    def test_genotype_cards_and_rows_partition_measured_panel(
        self, full_result, settings
    ):
        noteworthy_story = _story_finding(
            id="rs-card", genotype="1/1", noteworthy_genotypes=["1/1"]
        )
        typical_story = _story_finding(id="rs-story")
        no_story = _story_finding(id="rs-row", function=None, story=None, headline=None)
        result = full_result.model_copy(
            update={"panel": [noteworthy_story, typical_story, no_story]}
        )
        context = build_context(result, settings)
        cards = {c["finding"].id for c in context["genotype_cards"]}
        rows = {f.id for f in context["genotype_rows"]}
        assert cards == {"rs-card"}
        assert rows == {"rs-row"}
        assert "rs-story" not in cards
        assert "rs-story" not in rows

    def test_entry_without_a_story_keeps_the_table(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(),
                    _story_finding(
                        id="rs-plain",
                        name="Plain SNP",
                        function=None,
                        story=None,
                        headline=None,
                    ),
                ]
            }
        )
        context = build_context(result, settings)
        assert "rs-plain" in {f.id for f in context["genotype_rows"]}
        assert "rs-plain" not in {c["finding"].id for c in context["genotype_cards"]}
        html = render(result, settings)
        assert "Plain SNP" in html
        assert "<details" in html and "typical genotype" in html
        assert "Also checked, usual result" in html
        assert "Story SNP" in html
        md = render_markdown(result, settings)
        assert "Plain SNP" not in md
        assert "typical genotype" in md
        assert "Also checked, usual result: Story SNP." in md

    def test_snp_card_renders_function_genotype_finding_citation(
        self, full_result, settings
    ):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        function="Gene function text",
                        story="Paper finding text",
                        citation="Somebody 1999",
                        genotype="1/1",
                        noteworthy_genotypes=["1/1"],
                    )
                ]
            }
        )
        html = render(result, settings)
        for text in (
            "Gene function text",
            "1/1",
            "Paper finding text",
            "Somebody 1999",
        ):
            assert text in html
        assert "An association, not an instruction." in html
        assert 'class="snp-card"' in html
        assert "<strong>Your genotype.</strong>" in html
        assert "<strong>What this means for you.</strong>" in html
        assert "<strong>What the gene does.</strong>" in html
        assert "<strong>What the paper found.</strong>" in html
        genotype_line = html[html.index("snp-genotype") : html.index("snp-for-you")]
        assert "A genotype" not in genotype_line
        assert "A genotype" in html[html.index("snp-for-you") :]

    def test_markdown_card_splits_genotype_and_meaning(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        interpretation="A genotype",
                        genotype="1/1",
                        noteworthy_genotypes=["1/1"],
                    )
                ]
            }
        )
        md = render_markdown(result, settings)
        assert "- Your genotype: `1/1`" in md
        assert "- What this means for you: A genotype" in md
        assert "`1/1` — A genotype" not in md

    def test_card_prefers_for_you_over_interpretation(self, full_result, settings):
        finding = _story_finding(
            genotype="1/1",
            noteworthy_genotypes=["1/1"],
            interpretation="Lab sentence.",
            for_you="You have a slightly higher chance of example trait than people without this variant in the studies this is based on. Not a diagnosis.",
        )
        result = full_result.model_copy(update={"panel": [finding]})
        html = render(result, settings)
        md = render_markdown(result, settings)
        for text in (html, md):
            assert "slightly higher chance of example trait" in text
            start = text.index("What this means for you")
            chunk = text[start : start + 280]
            assert "Lab sentence." not in chunk

    def test_for_you_lives_on_the_card_not_as_a_lead_section(
        self, full_result, settings
    ):
        assert 'id="for-you"' not in render(full_result, settings)
        result = full_result.model_copy(
            update={
                "panel": [_story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])]
            }
        )
        html = render(result, settings)
        md = render_markdown(result, settings)
        assert html.index('id="chapter-nutrition"') < html.index(
            "What this means for you"
        )
        assert md.index("### GENE") < md.index("What this means for you")
        assert md.index("## Nutrition") < md.index("What this means for you")
        landing = (
            report_module.template_environment()
            .get_template("landing.html.j2")
            .render(**build_context(result, settings))
        )
        assert 'id="for-you"' not in landing
        assert 'class="snp-for-you"' in landing

    def test_snp_cards_carry_a_search_attribute(self, full_result, settings):
        """The landing search box matches SNP cards through data-search."""
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        id="rs111",
                        gene="GENEA",
                        name="Alpha SNP",
                        story="alphastory sentinel",
                        genotype="1/1",
                        noteworthy_genotypes=["1/1"],
                    ),
                    _story_finding(
                        id="rs222",
                        gene="GENEB",
                        name="Beta SNP",
                        story="betastory sentinel",
                        genotype="1/1",
                        noteworthy_genotypes=["1/1"],
                    ),
                ]
            }
        )
        html = render(result, settings)
        cards = re.findall(r'<article class="snp-card"[^>]*>', html)
        assert len(cards) == 2
        joined = "\n".join(cards)
        for token in (
            "rs111",
            "genea",
            "alpha snp",
            "alphastory",
            "rs222",
            "geneb",
            "beta snp",
            "betastory",
        ):
            assert token in joined, token
        alpha = next(c for c in cards if "rs111" in c)
        assert "betastory" not in alpha

    def test_markdown_card_escapes_catalogue_text(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        story="Effect | size and an _emphasis_ marker",
                        genotype="1/1",
                        noteworthy_genotypes=["1/1"],
                    )
                ]
            }
        )
        md = render_markdown(result, settings)
        assert r"\|" in md and r"\_" in md
        assert "Effect | size" not in md
        assert "an _emphasis_ marker" not in md

    def test_limited_text_never_renders(self, full_result, settings):
        limited = LimitedEvidence(
            notes=[LimitedNote(text="zzqq-sentinel-phrase", citation="Somebody 2001")]
        )
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        limited=limited, genotype="1/1", noteworthy_genotypes=["1/1"]
                    )
                ]
            }
        )
        for text in (render(result, settings), render_markdown(result, settings)):
            assert "zzqq-sentinel-phrase" not in text
        ctx = build_context(result, settings, limited=True)
        html = (
            report_module.template_environment()
            .get_template("report.html.j2")
            .render(**ctx)
        )
        md = (
            report_module._environment(autoescape=False)
            .get_template("report.md.j2")
            .render(**ctx)
        )
        assert "zzqq-sentinel-phrase" in html and "zzqq-sentinel-phrase" in md
        assert "Somebody 2001" in html and "Somebody 2001" in md
        assert 'class="snp-limited"' in html
        assert "grain of salt" in html and "grain of salt" in md

    def test_limited_block_only_appears_inside_the_card(self, full_result, settings):
        limited = LimitedEvidence(
            notes=[LimitedNote(text="card-only-sentinel", citation="Paper")]
        )
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        limited=limited, genotype="1/1", noteworthy_genotypes=["1/1"]
                    )
                ]
            }
        )
        context = build_context(result, settings, limited=True)
        html = (
            report_module.template_environment()
            .get_template("report.html.j2")
            .render(**context)
        )
        start = html.index('<details class="report-section" id="chapter-nutrition"')
        end = html.index("</details>", start)
        assert start < html.index("card-only-sentinel") < end
        assert "card-only-sentinel" not in html[:start]

    def test_limited_does_not_change_recommendations(self, full_result, settings):
        plain = build_context(full_result, settings)
        opted = build_context(full_result, settings, limited=True)
        for key in (
            "recommendations",
            "worth_acting_on",
            "quality_actions",
            "medication_actions",
            "other_actions",
        ):
            assert plain[key] == opted[key]

    def test_limited_without_a_story_never_renders(self, full_result, settings):
        finding = _story_finding(
            function=None,
            story=None,
            headline=None,
            limited=LimitedEvidence(
                notes=[LimitedNote(text="hidden-sentinel", citation="Paper")]
            ),
        )
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings, limited=True)
        html = (
            report_module.template_environment()
            .get_template("report.html.j2")
            .render(**context)
        )
        assert "hidden-sentinel" not in html

    def test_markdown_limited_text_is_escaped(self, full_result, settings):
        finding = _story_finding(
            limited=LimitedEvidence(
                notes=[LimitedNote(text="limited | note _text_", citation="Paper")]
            ),
            genotype="1/1",
            noteworthy_genotypes=["1/1"],
        )
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings, limited=True)
        md = (
            report_module._environment(autoescape=False)
            .get_template("report.md.j2")
            .render(**context)
        )
        assert r"limited \| note \_text\_" in md
        assert "limited | note _text_" not in md

    def test_topic_packs_cover_the_allow_list(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(
                        topics=["fitness"], genotype="1/1", noteworthy_genotypes=["1/1"]
                    )
                ]
            }
        )
        packs = build_context(result, settings)["topic_packs"]
        assert [p["key"] for p in packs] == list(TOPIC_LABELS)
        assert [p["label"] for p in packs] == list(TOPIC_LABELS.values())
        for pack in packs:
            if pack["key"] == "fitness":
                assert [c["finding"].id for c in pack["cards"]] == ["rs-story"]
            else:
                assert pack["cards"] == []

    def test_cards_are_noteworthy_first(self, full_result, settings):
        result = full_result.model_copy(
            update={
                "panel": [
                    _story_finding(id="ordinary", genotype="0/1"),
                    _story_finding(
                        id="notable", genotype="1/1", noteworthy_genotypes=["1/1"]
                    ),
                ]
            }
        )
        ctx = build_context(result, settings)
        cards = ctx["genotype_cards"]
        assert [c["finding"].id for c in cards] == ["notable"]
        assert cards[0]["noteworthy"]
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.NUTRITION
        )
        assert [f.id for f in section["also_checked"]] == ["ordinary"]

    def test_real_pilot_entry_renders_as_card(self, full_result, settings):
        entry = next(e for e in validate_catalogue() if e.id == "rs1815739")
        finding = PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype="1/1",
            interpretation=entry.genotypes["1/1"],
            status=PanelStatus.MEASURED,
            citation=entry.citation,
            function=entry.function,
            headline=entry.headline,
            story=entry.story,
            topics=entry.topics,
            noteworthy_genotypes=entry.noteworthy_genotypes,
        )
        result = full_result.model_copy(update={"panel": [finding]})
        context = build_context(result, settings)
        assert context["genotype_cards"][0]["finding"].id == "rs1815739"
        assert not context["genotype_rows"]
        assert entry.story in render(result, settings)
        assert entry.story in render_markdown(result, settings)

    def test_mthfr_compound_common_call_is_not_headlined(self):
        entry = next(e for e in validate_catalogue() if e.id == "mthfr_compound")
        finding = PanelFinding(
            id=entry.id,
            name=entry.name,
            gene=entry.gene,
            category=entry.category,
            tier=entry.tier,
            genotype="AG+GT",
            interpretation=entry.genotypes["AG+GT"],
            status=PanelStatus.MEASURED,
            citation=entry.citation,
            function=entry.function,
            headline=entry.headline,
            story=entry.story,
            topics=entry.topics,
            noteworthy_genotypes=entry.noteworthy_genotypes,
        )
        from gene_analyser.report import is_noteworthy_catalogue

        assert not is_noteworthy_catalogue(finding)

    def test_real_pilot_topic_packs_and_empty_taste(self, full_result, settings):
        pilot = [e for e in validate_catalogue() if e.story and e.noteworthy_genotypes]
        findings = [
            PanelFinding(
                id=e.id,
                name=e.name,
                gene=e.gene,
                category=e.category,
                tier=e.tier,
                genotype=e.noteworthy_genotypes[0],
                interpretation=e.genotypes[e.noteworthy_genotypes[0]],
                status=PanelStatus.MEASURED,
                citation=e.citation,
                function=e.function,
                headline=e.headline,
                story=e.story,
                topics=e.topics,
                noteworthy_genotypes=e.noteworthy_genotypes,
            )
            for e in pilot
        ]
        context = build_context(
            full_result.model_copy(update={"panel": findings}), settings
        )
        packs = {p["key"]: p for p in context["topic_packs"]}
        for key in (
            "apoe",
            "vitamin_d_iron",
            "caffeine_alcohol",
            "fitness",
            "weight_blood_sugar",
        ):
            assert packs[key]["cards"]
        assert not packs["taste"]["cards"]

    def test_explicit_noteworthy_list_beats_the_text_rule(self):
        """The explicit noteworthy genotype list wins in both directions (#147)."""
        from gene_analyser.report import is_noteworthy_catalogue

        assert not is_noteworthy_catalogue(
            _story_finding(
                genotype="0/1",
                noteworthy_genotypes=["1/1"],
                interpretation="small effect",
            )
        )
        assert is_noteworthy_catalogue(
            _story_finding(
                genotype="0/1",
                noteworthy_genotypes=["0/1"],
                interpretation="small effect",
            )
        )

    def test_produces_standalone_html(self, full_result, settings):
        html = render(full_result, settings)
        assert html.startswith("<!doctype html>")
        assert "</html>" in html

    def test_makes_no_external_requests(self, full_result, settings):
        """Genomic data is sensitive; the report must not phone home."""
        html = render(full_result, settings)
        _assert_no_external_requests(html)

    def test_inline_script_without_urls_is_allowed(self):
        _assert_no_external_requests("<script>var q = 1;</script>")

    def test_inline_script_with_https_is_rejected(self):
        with pytest.raises(AssertionError):
            _assert_no_external_requests(
                '<script>fetch("https://example.com")</script>'
            )

    def test_script_with_src_is_rejected(self):
        with pytest.raises(AssertionError):
            _assert_no_external_requests('<script src="app.js"></script>')

    def test_includes_sample_and_source(self, full_result, settings):
        html = render(full_result, settings)
        assert "testsample" in html
        assert "23andMe" in html

    def test_hemizygous_call_renders_as_hemizygous_not_homozygous(
        self, full_result, settings
    ):
        """Issue #58: the old two-way Heterozygous/Homozygous template choice
        would print the wrong word for a single-copy call."""
        full_result.clinical.append(
            ClinicalFinding(
                chrom="X",
                pos=9000,
                ref="A",
                alt="G",
                rsid="rs1234567",
                genotype="1",
                zygosity="hemizygous",
                gene="XGENE",
                clinical_significance="Pathogenic",
                review_status="reviewed_by_expert_panel",
                review_stars=3,
                origin=GenotypeOrigin.MEASURED,
            )
        )
        html = render(full_result, settings)
        assert "Hemizygous" in html
        row = html.split("rs1234567", 1)[1].split("</tr>", 1)[0]
        assert "Homozygous" not in row


class TestDisclaimer:
    def test_states_it_is_not_a_medical_test(self, full_result, settings):
        html = render(full_result, settings)
        assert "not a medical test" in html.lower()

    def test_disclaimer_present_even_with_no_findings(self, provenance, settings):
        """An empty report must not read as reassurance."""
        html = render(AnalysisResult(provenance=provenance), settings)
        assert "not a medical test" in html.lower()
        assert "not a clean bill of health" in html.lower()


class TestSyntheticBanner:
    """The banner that says a report was built from the fake demo export.

    It has two jobs. On the page it stops anyone who opens a committed demo
    artifact from reading it as somebody's results. In the repository it is
    what `scripts/hooks/pre-commit` keys the docs/demo/ exemption on, so a
    silently missing banner would make the committed artifacts uncommittable.
    """

    def test_absent_by_default(self, full_result, settings):
        """The flag is off for a real export, and nothing should hint otherwise."""
        assert full_result.provenance.synthetic is False
        for text in (
            render(full_result, settings),
            render_markdown(full_result, settings),
            render_card(full_result, settings),
            render_gp_card(full_result, settings),
        ):
            assert SYNTHETIC_BANNER not in text

    @pytest.mark.parametrize(
        "renderer",
        [render, render_markdown, render_card, render_gp_card],
        ids=["html", "md", "card", "gp_card"],
    )
    def test_present_in_every_output_when_synthetic(
        self, full_result, settings, renderer
    ):
        """All three committed artifacts carry it, not just the HTML report.

        The card is the one that matters most: it is designed to be printed and
        handed to a prescriber, so it is the artifact most likely to be read
        away from any context explaining what it is.
        """
        full_result.provenance.synthetic = True
        assert SYNTHETIC_BANNER in renderer(full_result, settings)

    def test_banner_survives_an_otherwise_empty_report(self, provenance, settings):
        """A demo whose sections are all empty is still a demo."""
        provenance.synthetic = True
        empty = AnalysisResult(provenance=provenance)
        assert SYNTHETIC_BANNER in render(empty, settings)
        assert SYNTHETIC_BANNER in render_markdown(empty, settings)

    def test_markdown_banner_is_its_own_blockquote(self, full_result, settings):
        """`trim_blocks` eats the newline after every {% raw %}{% if %}{% endraw %} tag, so the
        blank lines around this block have to be written explicitly. Without
        them the banner and the medical disclaimer render as one merged
        blockquote, which reads as a single run-on warning.
        """
        full_result.provenance.synthetic = True
        md = render_markdown(full_result, settings)
        assert "real genome.\n\n> **This is not a medical test." in md

    def test_markdown_heading_keeps_its_blank_line_without_the_banner(
        self, full_result, settings
    ):
        """The non-synthetic path must be byte-identical to what it was."""
        md = render_markdown(full_result, settings)
        assert md.startswith("# Genetic analysis — testsample\n\n> **This is not")

    def test_banner_precedes_the_heading_in_html(self, full_result, settings):
        """Placement is the point: someone who reads one thing reads this one."""
        full_result.provenance.synthetic = True
        html = render(full_result, settings)
        assert html.index(SYNTHETIC_BANNER) < html.index("<h1>Genetic analysis</h1>")

    def test_gp_banner_precedes_the_heading_in_html(self, full_result, settings):
        """Placement is the point: someone who reads one thing reads this one."""
        full_result.provenance.synthetic = True
        html = render_gp_card(full_result, settings)
        assert html.index(SYNTHETIC_BANNER) < html.index(
            "<h1>Carrier and confirmatory findings</h1>"
        )

    def test_hook_greps_the_same_sentence(self):
        """The hook cannot import Python, so it carries a copy of the string.

        If this fails, the committed demo artifacts under docs/demo/ can no
        longer be committed -- the exemption is looking for wording no template
        produces any more.
        """
        hook = Path(__file__).parent.parent / "scripts" / "hooks" / "pre-commit"
        if not hook.exists():
            pytest.skip("scripts/ not present in this mount")
        assert SYNTHETIC_BANNER in hook.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "renderer",
        [render, render_markdown, render_card, render_gp_card],
        ids=["html", "md", "card", "gp_card"],
    )
    def test_synthetic_names_source_files_not_hardcoded_path(
        self, full_result, settings, renderer
    ):
        """Synthetic banner interpolates provenance.source_files."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = ["genome.txt"]
        text = renderer(full_result, settings)
        assert "genome.txt" in text
        assert "examples/demo-sample.txt" not in text
        assert "demo-sample.txt" not in text

    @pytest.mark.parametrize(
        "renderer",
        [render, render_markdown, render_card, render_gp_card],
        ids=["html", "md", "card", "gp_card"],
    )
    def test_synthetic_constructed_preview_label(self, full_result, settings, renderer):
        """Constructed preview uses its descriptive label and not demo-sample.txt."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = [
            "constructed preview (not a pipeline run)"
        ]
        text = renderer(full_result, settings)
        assert "constructed preview (not a pipeline run)" in text
        assert "examples/demo-sample.txt" not in text
        assert "demo-sample.txt" not in text

    @pytest.mark.parametrize(
        "renderer",
        [render, render_markdown, render_card, render_gp_card],
        ids=["html", "md", "card", "gp_card"],
    )
    def test_synthetic_empty_source_files(self, full_result, settings, renderer):
        """Empty source_files renders generic synthetic text without naming a file."""
        full_result.provenance.synthetic = True
        full_result.provenance.source_files = []
        text = renderer(full_result, settings)
        assert SYNTHETIC_BANNER in text
        assert "This is synthetic demo data." in text
        assert "demo-sample.txt" not in text
        assert "examples/demo-sample.txt" not in text

    def test_readme_demo_table_contains_no_cyp2c19_poor_metaboliser(self):
        """The demo table must not contradict the pipeline demo PGx artifacts."""
        readme = Path(__file__).parent.parent / "README.md"
        if not readme.exists():
            pytest.skip("README.md not present in this mount")
        content = readme.read_text(encoding="utf-8")
        assert "poor-metaboliser" not in content.lower()
        assert "poor-metabolizer" not in content.lower()


class TestEvidenceSeparation:
    def test_measured_and_imputed_clinical_are_separated(self, full_result, settings):
        html = render(full_result, settings)
        assert "Directly genotyped" in html
        assert "Imputed" in html

    def test_imputed_section_carries_its_caveat(self, full_result, settings):
        html = render(full_result, settings)
        assert "not measured directly" in html

    def test_measured_finding_appears_before_imputed(self, full_result, settings):
        """Ordering is the message: strongest evidence leads."""
        html = render(full_result, settings)
        assert html.index("Directly genotyped") < html.index(
            "Imputed — lower confidence"
        )

    def test_confirmation_requirement_is_stated(self, full_result, settings):
        assert "requires confirmation" in render(full_result, settings).lower()

    def test_no_confirmation_sentence_when_only_imputed_clinical_findings(
        self, full_result, settings
    ):
        full_result.clinical = [
            c for c in full_result.clinical if c.origin is GenotypeOrigin.IMPUTED
        ]
        html = render(full_result, settings)
        assert "Every finding here requires confirmation" not in html
        assert "not a reason to book a genetics test" in html

    def test_confirmation_sentence_present_when_measured_clinical_findings_exist(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        assert "Every finding here requires confirmation" in html
        assert "not a reason to book a genetics test" in html

    def test_imputed_clinical_row_still_renders(self, full_result, settings):
        """#30 C keeps the imputed P/LP row; only the confirmatory rec goes."""
        html = render(full_result, settings)
        assert "rs999999" in html
        assert "MYGENE" in html


class TestImputationStatusBanner:
    def test_skipped_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "skipped"
        html = render(full_result, settings)
        assert "Only the variants the chip measured were used" in html

    def test_stale_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "stale"
        html = render(full_result, settings)
        assert "Older filled-in DNA did not match this file" in html

    def test_reused_banner_rendered(self, full_result, settings):
        full_result.imputation_status = "reused"
        html = render(full_result, settings)
        assert "Filled-in DNA was reused from an earlier run" in html

    def test_none_status_renders_no_banner(self, full_result, settings):
        full_result.imputation_status = None
        html = render(full_result, settings)
        assert "Only the variants the chip measured were used" not in html
        assert "does not correspond" not in html
        assert "carried over from an earlier run" not in html


class TestQualitySurfacing:
    def test_imputation_qc_table_rendered(self, full_result, settings):
        html = render(full_result, settings)
        assert "Mean DR2" in html
        assert "0.940" in html

    def test_contamination_signal_is_surfaced(self, full_result, settings):
        """Heterozygous MT calls are impossible and signal data quality problems."""
        full_result.provenance.heterozygous_mt_count = 12
        html = render(full_result, settings)
        assert "heterozygous mitochondrial" in html.lower()

    def test_low_confidence_ancestry_is_flagged(self, full_result, settings):
        full_result.ancestry.coverage = 0.5
        full_result.ancestry.confidence = 1.0
        html = render(full_result, settings)
        assert "low model coverage" in html.lower()

    def test_fine_population_does_not_reach_user_facing_reports(
        self, full_result, settings
    ):
        """Fine population is stored in ancestry.json but excluded from user-facing reports."""
        full_result.ancestry.fine_population = "GBR"
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "(GBR)" not in html
        assert "(GBR)" not in md

    def test_mixture_table_does_not_reach_user_facing_reports(
        self, full_result, settings
    ):
        """Ancestry mixture table is removed from user-facing reports."""
        full_result.ancestry.mixture = {"EUR": 0.95, "SAS": 0.05}
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "<th>Population</th>" not in html
        assert "<th>Fraction</th>" not in html
        assert "95.0%" not in html
        assert "EUR" in html
        assert "EUR" in md

    def test_coverage_and_site_count_appear_in_ancestry_section(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "4,000 of the model's sites observed (85% coverage)" in html
        assert "4,000 of the model's sites observed (85% coverage)" in md
        ancestry_start = md.index("## Ancestry and haplogroups")
        ancestry_end = md.index("## Appendix")
        ancestry_slice = md[ancestry_start:ancestry_end]
        assert "of the model's sites observed" not in ancestry_slice
        dq_start = md.index("<summary>Data quality</summary>")
        dq_end = md.index("</details>", dq_start)
        assert (
            "4,000 of the model's sites observed (85% coverage)" in md[dq_start:dq_end]
        )

    def test_dropped_panel_is_named_in_reports(self, full_result, settings):
        full_result.ancestry.panel_superpopulations = {
            "1000g": "EUR",
            "hgdp_1kg": "dropped (coverage < floor)",
        }
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "hgdp_1kg was not fused (coverage below floor)" in html
        assert (
            "hgdp\\_1kg was not fused (coverage below floor)" in md
            or "hgdp_1kg was not fused" in md
        )
        assert "disagreed" not in html
        assert "Fused across" not in html

    def test_agreeing_panels_are_named_in_both_report_formats(
        self, full_result, settings
    ):
        """Issue #98: a fused call must say which panels agreed, not just the label.

        The fused posterior sharpens on agreement, so a reader cannot tell two
        panels agreeing from one panel being certain unless the report says so.
        """
        full_result.ancestry.panel_superpopulations = {
            "1000g": "EUR",
            "hgdp_1kg": "EUR",
        }
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "hgdp_1kg" in html
        assert "agreed" in html
        # Markdown escapes the underscore (`hgdp\_1kg`), as it does every other
        # external string in that table.
        assert "hgdp" in md

    def test_disagreeing_panels_are_flagged(self, full_result, settings):
        full_result.ancestry.panel_superpopulations = {
            "1000g": "EUR",
            "hgdp_1kg": "SAS",
        }
        html = render(full_result, settings)
        assert "disagreed" in html

    def test_a_single_panel_call_says_nothing_about_panels(self, full_result, settings):
        html = render(full_result, settings)
        assert "reference panels" not in html

    def test_no_fine_population_leaves_no_stray_parentheses(
        self, full_result, settings
    ):
        full_result.ancestry.fine_population = None
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "()" not in html
        assert "()" not in md

    def test_build_context_exposes_ancestry_composition_only_for_a_gated_call(
        self, full_result, settings
    ):
        ctx = build_context(full_result, settings)
        composition = ctx["ancestry_composition"]
        assert isinstance(composition, dict)
        assert composition["rows"]
        full_result.ancestry = None
        refused = build_context(full_result, settings)
        assert refused["ancestry_composition"] is None

    def test_estimated_composition_does_not_reach_user_facing_reports(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "Estimated composition" not in html
        assert "Estimated composition" not in md


class TestEscaping:
    def test_content_is_html_escaped(self, full_result, settings):
        """Trait names come from an external catalogue and must not inject markup."""
        full_result.prs[0].trait = "<img src=x onerror=alert(1)>"
        html = render(full_result, settings)
        assert "<img src=x" not in html
        assert "&lt;img" in html


class TestWrite:
    def test_writes_file_to_sample_directory(self, full_result, settings):
        path = write(full_result, settings)
        assert path.exists()
        assert path.name == "report.html"
        assert "testsample" in path.read_text()


class TestPartialResults:
    def test_renders_with_only_ingest_completed(self, provenance, settings):
        html = render(AnalysisResult(provenance=provenance), settings)
        assert "638,000" in html
        assert "No polygenic scores" in html

    def test_renders_without_ancestry(self, full_result, settings):
        full_result.ancestry = None
        html = render(full_result, settings)
        assert "could not be inferred" in html


class TestConfidenceGrading:
    def test_prs_confidence_uses_weight_mass_over_variant_count(self):
        """Matching many variants while missing the heavy ones is not good coverage."""
        finding = PRSFinding(
            pgs_id="PGS1",
            score=1.0,
            match_rate=0.95,
            effective_coverage=0.95,
            weight_mass_coverage=0.35,
        )
        assert finding.confidence is Confidence.UNRELIABLE

    def test_prs_without_weight_mass_is_not_graded_at_all(self):
        """Issue #57: the fallback graded on the raw match rate.

        `effective_coverage` on a VCF-path score is variants matched over
        variants total. That is the number the weight-mass metric exists to
        replace, so falling back to it handed a `high` badge to the scores with
        the weakest evidence.
        """
        finding = PRSFinding(
            pgs_id="PGS1",
            score=1.0,
            effective_coverage=0.95,
            variants_total=100,
            variants_matched=95,
        )
        assert finding.confidence is Confidence.UNRELIABLE


class TestProvenanceVersions:
    """Version strings on the report footer and PGx card (#31)."""

    def test_set_versions_appear_on_html_markdown_and_card(self, full_result, settings):
        full_result.provenance.pharmcat_version = "3.4.0"
        full_result.provenance.clinvar_file_date = "2026-08-01"
        full_result.provenance.just_prs_version = "0.7.7"

        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        card = render_card(full_result, settings)

        for blob in (html, markdown, card):
            assert "3.4.0" in blob
            assert "2026-08-01" in blob
            assert "0.7.7" in blob
            assert "PharmCAT 3.4.0" in blob
            assert "ClinVar 2026-08-01" in blob
            assert "just-prs 0.7.7" in blob

    def test_unset_versions_still_load_and_render(self, full_result, settings):
        assert full_result.provenance.pharmcat_version is None
        assert full_result.provenance.clinvar_file_date is None
        assert full_result.provenance.just_prs_version is None

        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        card = render_card(full_result, settings)

        assert "<footer>" in html
        assert "not medical advice" in html.lower() or "personal education" in html
        assert "PharmCAT/" in markdown or "just-prs" in markdown
        assert "<footer>" in card
        assert "PharmCAT 3.4.0" not in html
        assert "ClinVar 2026-08-01" not in html


class TestProfile:
    """Issue #44: an optional profile.json changes the report only when present."""

    def test_no_profile_renders_identically_to_explicit_none(
        self, full_result, settings, monkeypatch
    ):
        assert full_result.profile is None
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        a = render(full_result, settings)

        import copy

        other = copy.deepcopy(full_result)
        other.profile = None
        b = render(other, settings)
        assert a == b

    def test_no_profile_markdown_renders_identically(
        self, full_result, settings, monkeypatch
    ):
        import copy

        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        a = render_markdown(full_result, settings)
        other = copy.deepcopy(full_result)
        other.profile = None
        b = render_markdown(other, settings)
        assert a == b

    def test_profile_header_row_appears(self, full_result, settings):
        full_result.profile = Profile(
            age=47, sex_at_birth=SexAtBirth.FEMALE, medications=["escitalopram 10mg"]
        )
        html = render(full_result, settings)
        assert "age 47" in html
        assert "female" in html
        assert "1 medication" in html

    def test_matched_drug_appears_in_recommendations(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        html = render(full_result, settings)
        assert "clopidogrel" in html.lower()

    def test_card_omits_currently_taking_when_no_profile(self, full_result, settings):
        full_result.profile = None
        card = render_card(full_result, settings)
        assert "Currently taking" not in card

    def test_card_currently_taking_cell_populated(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        card = render_card(full_result, settings)
        assert "Currently taking" in card
        assert "clopidogrel" in card

    def test_card_uncallable_currently_taking_cell_populated(
        self, full_result, settings
    ):
        full_result.profile = Profile(medications=["codeine phosphate"])
        card = render_card(full_result, settings)
        assert "codeine" in card

    def test_card_callable_table_sorts_notable_first(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="ABCG2",
                diplotype="*1/*1",
                phenotype="Normal Function",
                drugs=["rosuvastatin"],
                origin=GenotypeOrigin.MEASURED,
            ),
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                drugs=["clopidogrel"],
                origin=GenotypeOrigin.MEASURED,
            ),
        ]
        card = render_card(full_result, settings)
        cyp_pos = card.index("CYP2C19")
        abc_pos = card.index("ABCG2")
        assert cyp_pos < abc_pos

    def test_card_displays_au_drug_names(self, full_result, settings):
        full_result.pgx = [
            PgxFinding(
                gene="CYP2C9",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["glyburide"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        card = render_card(full_result, settings)
        assert "glibenclamide (glyburide)" in card

    def test_medication_action_leads_to_pgx_card(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel"])
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert 'href="pgx-card.html"' in html
        assert "Take the report to the prescriber" not in html
        assert "pgx-card.html" in md
        assert "Take the report to the prescriber" not in md

    def test_medication_name_is_html_escaped(self, full_result, settings):
        full_result.profile = Profile(medications=["weird | drug <b>x</b> `y`"])
        html = render(full_result, settings)
        assert "<b>x</b>" not in html
        assert "&lt;b&gt;" in html


class TestRenderMetadata:
    """Issue #232: profile nudges and the two cover dates."""

    def test_profile_missing_flag_tracks_the_identity_check(
        self, full_result, settings
    ):
        assert full_result.profile is None
        assert build_context(full_result, settings)["profile_missing"] is True
        # An explicitly present but empty profile is not missing.
        supplied = full_result.model_copy(update={"profile": Profile()})
        assert build_context(supplied, settings)["profile_missing"] is False

    def test_html_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        html = render(full_result, settings)
        assert "No profile supplied. Add <code>results/" in html
        assert (
            "(age, sex at birth, medicines) for medication matching and age-based screening."
            in html
        )
        supplied = full_result.model_copy(
            update={"profile": Profile(medications=["clopidogrel"])}
        )
        assert "No profile supplied" not in render(supplied, settings)

    def test_markdown_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        md = render_markdown(full_result, settings)
        assert "No profile supplied. Add" in md
        assert (
            "(age, sex at birth, medicines) for medication matching and age-based screening."
            in md
        )
        # The angle brackets must not survive unescaped into raw Markdown HTML
        # (the nudge line, not the footer's own results/<sample>/ mention).
        nudge = next(line for line in md.splitlines() if "No profile supplied" in line)
        assert re.search(r"(?<!\\)<sample>", nudge) is None
        assert r"\<sample\>" in nudge
        supplied = full_result.model_copy(
            update={"profile": Profile(medications=["clopidogrel"])}
        )
        assert "No profile supplied" not in render_markdown(supplied, settings)

    def test_pgx_card_shows_the_nudge_only_when_no_profile(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "No profile supplied. Add" in card
        assert (
            "(age, sex at birth, medicines) for medication matching and age-based screening."
            in card
        )
        assert "Currently taking" not in card
        supplied = full_result.model_copy(
            update={"profile": Profile(medications=["clopidogrel"])}
        )
        supplied_card = render_card(supplied, settings)
        assert "No profile supplied" not in supplied_card
        assert "Currently taking" in supplied_card

    def test_nudge_shows_for_synthetic_provenance_too(self, full_result, settings):
        full_result.provenance.synthetic = True
        assert "No profile supplied" in render(full_result, settings)
        assert "No profile supplied" in render_markdown(full_result, settings)

    def _rendered_result(self, full_result, analysed_at):
        return full_result.model_copy(
            update={
                "provenance": full_result.provenance.model_copy(
                    update={"analysed_at": analysed_at}
                )
            }
        )

    def test_rendered_at_is_the_shared_clock(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(
            full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
        )
        assert build_context(result, settings)["rendered_at"] == fixed

    def test_html_cover_shows_both_dates(self, full_result, settings, monkeypatch):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(
            full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
        )
        html = render(result, settings)
        assert "Data analysed 01 January 2020" in html
        assert "Report rendered 01 January 2030" in html
        assert "generated 01 January 2020" not in html

    def test_markdown_cover_shows_both_dates_as_separate_rows(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(
            full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
        )
        md = render_markdown(result, settings)
        assert "| Data analysed | 2020-01-01 00:00 UTC |" in md
        assert "| Report rendered | 2030-01-01 12:00 UTC |" in md
        assert "| Analysed |" not in md

    def test_cards_use_render_date_and_add_analysis_date_when_old(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(
            full_result, datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
        )
        card = render_card(result, settings)
        gp_card = render_gp_card(result, settings)
        for text in (card, gp_card):
            assert "generated 01 January 2030" in text
            assert "data analysed 01 January 2020" in text

    def test_cards_omit_analysis_date_within_a_day(
        self, full_result, settings, monkeypatch
    ):
        """Exactly one day apart is still compact; a minute over is not."""
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        boundary = self._rendered_result(
            full_result, datetime(2029, 12, 31, 12, 0, tzinfo=UTC)
        )
        card = render_card(boundary, settings)
        assert "generated 01 January 2030" in card
        assert "data analysed" not in card
        over = self._rendered_result(
            full_result, datetime(2029, 12, 31, 11, 0, tzinfo=UTC)
        )
        assert "data analysed 31 December 2029" in render_card(over, settings)

    def test_naive_analysed_at_is_compared_as_utc(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)
        result = self._rendered_result(full_result, datetime(2020, 1, 1, 0, 0))
        assert build_context(result, settings)["analysed_long_ago"] is True
        assert "data analysed 01 January 2020" in render_card(result, settings)


def _visible_text(html: str) -> str:
    """Prose only: drop <script>/<style> blocks, then all tags (which takes
    class names and other attributes with them)."""
    body = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S | re.I)
    return re.sub(r"<[^>]+>", " ", body)


class TestSourceKindWording:
    def test_array_report_still_says_this_chip(self, full_result, settings):
        html = render(full_result, settings)
        assert "this chip" in html
        assert recommend.NOT_DIAGNOSTIC in html

    def test_wgs_report_says_this_genome(self, wgs_result, settings):
        html = render(wgs_result, settings)
        assert "this genome" in html.lower()
        assert "this chip" not in html.lower()

    def test_not_diagnostic_differs_between_array_and_wgs(
        self, full_result, wgs_result, settings
    ):
        array_html = render(full_result, settings)
        wgs_html = render(wgs_result, settings)
        array_sentence = recommend.not_diagnostic(SourceKind.ARRAY)
        wgs_sentence = recommend.not_diagnostic(SourceKind.WGS)
        assert array_sentence != wgs_sentence
        assert array_sentence in array_html
        assert wgs_sentence in wgs_html
        assert array_sentence not in wgs_html

    def test_wgs_report_never_calls_the_input_a_chip(self, wgs_result, settings):
        text = _visible_text(render(wgs_result, settings))
        assert not re.search(r"\b(chip|chips|array|arrays)\b", text, re.I)


class TestConsumerLeadClaims:
    """File-report claims on the synthetic full_result fixture.

    Drives render() and render_markdown(). The expected strings are the
    recommendation and finding fields the shipped context already computed,
    not a second copy of the renderer.
    """

    def _first_positions(self, text: str, claims: list[str]) -> list[int]:
        import html as html_lib

        # HTML escapes apostrophes in the withhold reason; the reader still
        # sees the same sentence the context computed.
        folded = html_lib.unescape(text).casefold()
        positions: list[int] = []
        for claim in claims:
            idx = folded.find(claim.casefold())
            assert idx >= 0, claim
            positions.append(idx)
        return positions

    def test_html_and_markdown_agree_on_finding_action_and_withholding(
        self, full_result, settings, monkeypatch
    ):
        fixed = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
        monkeypatch.setattr(report_module, "_utc_now", lambda: fixed)

        ctx = build_context(full_result, settings)
        measured = next(c for c in full_result.clinical if c.rsid == "rs80357906")
        confirm = [
            r
            for r in ctx["recommendations"]
            if r.category is RecCategory.CONFIRMATORY and r.finding_ref == measured.rsid
        ]
        assert len(confirm) == 1
        rec = confirm[0]
        assert rec.meaning
        assert rec.action
        assert rec.found_line
        assert measured.gene in rec.found_line
        assert plain_significance(measured.clinical_significance) in rec.found_line
        assert (
            recommend._zygosity_phrase(measured.zygosity).casefold()
            in rec.found_line.casefold()
        )
        assert rec.how_sure
        assert report_module.GRADE_MEANS[rec.grade.value] in rec.how_sure
        assert "ClinVar" in rec.how_sure
        assert str(measured.review_stars) in rec.how_sure
        assert (
            "Pathogenic" in rec.how_sure
            or "Pathogenic" in rec.rationale
            or "Pathogenic" in rec.found_line
        )

        confirmatory_refs = {
            r.finding_ref
            for r in ctx["recommendations"]
            if r.category is RecCategory.CONFIRMATORY
        }
        assert measured.rsid in confirmatory_refs
        assert "rs999999" not in confirmatory_refs

        withheld = {p.pgs_id: reason for p, reason in ctx["withheld_prs"]}
        assert withheld["PGS000765"]
        uncallable = next(g for g in full_result.pgx if g.gene == "CYP2D6")
        assert uncallable.uncallable_reason
        assert not uncallable.diplotype

        html_1 = render(full_result, settings)
        html_2 = render(full_result, settings)
        md_1 = render_markdown(full_result, settings)
        md_2 = render_markdown(full_result, settings)
        assert html_1 == html_2
        assert md_1 == md_2

        claims = [
            "not a medical test",
            "What was found:",
            rec.found_line,
            rec.meaning,
            "What to do:",
            rec.action,
            rec.how_sure,
            ctx["measured_table_lead"],
            plain_significance(measured.clinical_significance),
            measured.zygosity,
            "PGS000765",
            withheld["PGS000765"],
            uncallable.uncallable_reason,
        ]
        html_pos = self._first_positions(html_1, claims)
        md_pos = self._first_positions(md_1, claims)
        html_order = sorted(range(len(claims)), key=lambda i: html_pos[i])
        md_order = sorted(range(len(claims)), key=lambda i: md_pos[i])
        assert html_order == md_order

        assert "Nothing about food, exercise, supplements" in html_1
        assert "Nothing about food, exercise, supplements" in md_1
        assert "Reduce the starting dose" not in html_1
        assert "Reduce the starting dose" not in md_1
        assert "rs999999" in html_1
        assert "rs999999" in md_1

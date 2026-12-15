"""Tests for pharmacogenomics rendering, medicines chapter, drug index, and list formatting."""

from __future__ import annotations

import re

import pytest

from gene_analyser import pgx
from gene_analyser import report as report_module
from gene_analyser.models import (
    AnalysisResult,
    PgxFinding,
    Profile,
    SourceKind,
)
from gene_analyser.report import (
    build_context,
    render,
    render_card,
    render_markdown,
)

from ._report_helpers import full_result as full_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings


class TestPharmacogenomics:
    def test_callable_gene_is_reported(self, full_result, settings):
        html = render(full_result, settings)
        assert "CYP2C19" in html
        assert "*1/*2" in html

    def test_uncallable_gene_shows_reason_not_a_diplotype(self, full_result, settings):
        html = render(full_result, settings)
        assert "Untested genes" in html
        assert "CYP2D6" in html
        assert "<details>" in html

    def test_warns_against_changing_medication(self, full_result, settings):
        html = render(full_result, settings)
        assert "never start, stop or change a dose" in html.lower()

    def test_tagged_calls_render_and_remaining_hla_stays_refused(
        self, full_result, settings
    ):
        full_result.pgx.extend(
            [
                PgxFinding(
                    gene="MT-RNR1",
                    diplotype="m.1555A (tagged)",
                    phenotype="this SNP not detected; other variants not tested",
                    drugs=["gentamicin"],
                    tagged=True,
                ),
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="rs2395029 T (tagged)",
                    phenotype=(
                        "this tag SNP not detected; not HLA-B clear. "
                        "European *57:01 tag accuracy ~99%; "
                        "HLA-B*58:01 and *15:02 remain untyped."
                    ),
                    drugs=["abacavir"],
                    tagged=True,
                ),
                PgxFinding(
                    gene="HLA-B",
                    uncallable_reason=(
                        "HLA-B*58:01 (allopurinol) and HLA-B*15:02 "
                        "(carbamazepine) remain untyped. A negative "
                        "HLA-B*57:01 tag is not HLA-B clear."
                    ),
                    drugs=["allopurinol", "carbamazepine"],
                ),
                PgxFinding(
                    gene="HLA-A",
                    uncallable_reason="HLA typing requires allele-level resolution.",
                ),
            ]
        )
        html = render(full_result, settings)
        card = render_card(full_result, settings)
        for text in (html, card):
            assert "this SNP not detected; other variants not tested" in text
            assert "not HLA-B clear" in text
            assert "European" in text
            assert "99%" in text
            assert "HLA-B*57:01" in text
            assert "HLA-A" in text
            assert "not at risk" not in text.lower()
        assert "HLA-B*58:01" in html or "remain untyped" in html

    def test_coverage_refused_gene_lands_in_not_callable_section(
        self, full_result, settings
    ):
        """Issue #40: a coverage-refused gene must render alongside structural
        refusals, not as if it had a diplotype."""
        reason = (
            "1 of the 2 positions that define SLCO1B1's star alleles were not "
            "observed in this input (rs4149056). This is an absence of "
            "evidence, not evidence of a normal result."
        )
        full_result.pgx.append(
            PgxFinding(
                gene="SLCO1B1",
                uncallable_reason=reason,
                drugs=["simvastatin"],
                defining_positions_total=2,
                defining_positions_missing=1,
            )
        )
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "SLCO1B1" in html
        assert "were not observed in this input" in html
        assert "rs4149056" in html
        assert "SLCO1B1" in md
        assert "Not enough of this gene was on the chip" in md
        assert "were not observed in this input" in md

    def test_html_uncallable_table_has_drugs_and_currently_taking_columns(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        assert "<th>Gene</th>" in html
        assert "<th>Why</th>" in html
        assert "<th>Positions on chip</th>" in html
        assert "<th>Drugs</th>" in html
        assert "codeine" in html

    def test_markdown_uncallable_table_does_not_truncate_drug_list(
        self, full_result, settings
    ):
        drugs = [f"drug{i}" for i in range(12)]
        full_result.pgx = [
            PgxFinding(
                gene="CYP2D6",
                uncallable_reason="copy number invisible",
                drugs=drugs,
            )
        ]
        md = render_markdown(full_result, settings)
        meds_section = md.split("\n## Medicines", 1)[1].split("\n## ", 1)[0]
        for d in drugs[:6]:
            assert d in meds_section
        assert "and 6 more" in meds_section
        for d in drugs[6:]:
            assert d not in meds_section

    def test_only_tagged_pgx_does_not_render_no_pgx_produced(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="MT-RNR1",
                diplotype="m.1555A (tagged)",
                phenotype=pgx.MT_RNR1_NEGATIVE_PHENOTYPE,
                drugs=["gentamicin"],
                tagged=True,
                tag_negative=True,
            )
        ]
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "No pharmacogenomic results were produced" not in html
        assert "The pharmacogenomics stage did not run" not in md

    def test_empty_pgx_copy_matches_in_both_formats(self, full_result, settings):
        full_result.pgx = []
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)
        assert "The pharmacogenomics stage did not run." in html
        assert "The pharmacogenomics stage did not run." in md
        assert "No pharmacogenomic results were produced" not in html

        html_meds = html.split("<h2>Medicines</h2>", 1)[1].split("<h2>", 1)[0]
        assert "The pharmacogenomics stage did not run." in html_meds
        assert "Nothing testable in this category from this chip." not in html_meds

        md_meds = md.split("## Medicines", 1)[1].split("## ", 1)[0]
        assert "The pharmacogenomics stage did not run." in md_meds
        assert "Nothing testable in this category from this chip." not in md_meds


# Two real CPIC drug names, both carrying a comma of their own. G6PD's list holds
# both, so this is what a real card renders rather than a constructed edge case.
COMMA_BEARING_DRUGS = [
    "Ascorbic acid (vitamin C), combinations",
    "Ascorbic acid (vitamin C), plain",
    "primaquine",
]


@pytest.fixture
def comma_drug_result(provenance) -> AnalysisResult:
    return AnalysisResult(
        provenance=provenance,
        pgx=[PgxFinding(gene="G6PD", diplotype="B/B", drugs=COMMA_BEARING_DRUGS)],
    )


class TestDrugListSeparator:
    """Drug lists must stay readable as lists.

    Joined with ", ", G6PD's list rendered as though "combinations" and "plain"
    were drugs in their own right — the reader's only question is whether the
    drug in front of them is on the list, and two of the entries they saw did
    not exist. The separator has to be one that cannot occur inside a name.
    """

    def _drug_cell(self, html: str) -> str:
        """The cell holding the combined gene-row drug list.

        A later drug-index table lists each drug on its own row, so this
        looks for the semicolon-joined list rather than the first cell that
        happens to mention ascorbic acid.
        """
        match = re.search(r"<td>([^<]*Ascorbic[^<]*; [^<]*)</td>", html)
        assert match, "no combined drug-list cell found"
        return match.group(1).strip()

    def test_card_list_splits_back_into_the_original_drugs(
        self, comma_drug_result, settings
    ):
        cell = self._drug_cell(render_card(comma_drug_result, settings))
        assert cell.split("; ") == COMMA_BEARING_DRUGS

    def test_report_list_splits_back_into_the_original_drugs(
        self, comma_drug_result, settings
    ):
        cell = self._drug_cell(render(comma_drug_result, settings))
        assert cell.split("; ") == COMMA_BEARING_DRUGS

    def test_splitting_on_comma_would_invent_drugs(self, comma_drug_result, settings):
        """Guards the regression directly: this is what the reader used to see."""
        cell = self._drug_cell(render_card(comma_drug_result, settings))
        assert "combinations" not in cell.split(", ")
        assert "plain" not in cell.split(", ")


class TestBriefingAndDrugIndex:
    def test_briefing_names_called_pgx_and_uncallable_gaps(self, full_result, settings):
        ctx = build_context(full_result, settings)
        text = " ".join(ctx["briefing"])
        assert "CYP2C19" in text
        assert "Intermediate Metabolizer" in text
        assert "could not call" not in text
        assert "untested, not as normal" not in text

    def test_uncallable_pgx_is_a_gap_not_a_discuss_card(self, full_result, settings):
        ctx = build_context(full_result, settings)
        gap_genes = {r.gene for r in ctx["pgx_gaps"]}
        discuss_genes = {r.gene for r in ctx["discuss_actions"]}
        assert "CYP2D6" in gap_genes
        assert "CYP2D6" not in discuss_genes
        assert ctx["pgx_gaps"]
        assert all(r not in ctx["worth_acting_on"] for r in ctx["pgx_gaps"])
        assert all(r not in ctx["other_actions"] for r in ctx["pgx_gaps"])
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for text, look, worth in (
            (html, "<h2>Look into this</h2>", "<h2>Worth knowing</h2>"),
            (markdown, "Look into this", "## Worth knowing"),
        ):
            assert "This chip could not read" not in text
            acting = text[text.index(look) : text.index(worth)]
            assert "CYP2D6" not in acting
            assert "CYP2D6 could not be genotyped" not in acting
            meds = text[text.index("Medicines") :]
            assert "CYP2D6" in meds

    def test_drug_index_inverts_genes_to_drugs(self, full_result, settings):
        full_result.profile = Profile(medications=["clopidogrel 75mg"])
        ctx = build_context(full_result, settings)
        by_drug = {row["drug"]: row for row in ctx["drug_index"]}
        assert by_drug["clopidogrel"]["gene"] == "CYP2C19"
        assert by_drug["clopidogrel"]["status"] == "called"
        assert by_drug["clopidogrel"]["current"] is True
        assert by_drug["codeine"]["status"] == "untested"
        assert by_drug["codeine"]["current"] is False
        html = render(full_result, settings)
        assert "Look up a drug" in html
        assert "taking now" in html
        assert "codeine" in html

    def test_unreported_pgx_phenotype_is_not_called_atypical(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="VKORC1",
                diplotype="rs9923231 C/C",
                phenotype="an unreported phenotype",
                drugs=["warfarin"],
            ),
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                drugs=["citalopram"],
                cpic_level_a_drugs=["citalopram"],
            ),
        ]
        text = " ".join(build_context(full_result, settings)["briefing"])
        assert "CYP2C19" in text
        assert "Poor Metabolizer" in text
        assert "VKORC1" not in text
        assert "unreported" not in text

    def test_prs_explainer_and_row_meaning_render(self, full_result, settings):
        ctx = build_context(full_result, settings)
        assert ctx["prs_explainer"]
        assert "not a test for a disease" in " ".join(ctx["prs_explainer"])
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        assert "A polygenic score adds up many small genetic effects" in html
        assert "A polygenic score adds up many small genetic effects" in markdown
        breast = ctx["prs_meaning"]["PGS000004"]
        assert "rank, not a diagnosis" in breast or "unmatched" in breast
        assert breast in html
        assert breast in markdown

    def test_prs_explainer_adds_wgs_sentence_only_for_wgs(self, full_result, settings):
        from gene_analyser.report import prs_explainer_lines
        from gene_analyser.source_words import source_words

        extra = (
            "Scoring positions not listed in the file were counted as matching "
            "the reference"
        )
        wgs = prs_explainer_lines(source_words(SourceKind.WGS), SourceKind.WGS)
        assert extra in " ".join(wgs)
        for kind in (SourceKind.ARRAY, SourceKind.EXOME, SourceKind.VCF):
            lines = prs_explainer_lines(source_words(kind), kind)
            assert extra not in " ".join(lines)
        assert extra not in " ".join(prs_explainer_lines())

        full_result.provenance.source_kind = SourceKind.WGS
        ctx = build_context(full_result, settings)
        assert extra in " ".join(ctx["prs_explainer"])

    def test_briefing_is_identical_in_both_formats(self, full_result, settings):
        ctx = build_context(full_result, settings)
        html = render(full_result, settings)
        markdown = render_markdown(full_result, settings)
        for sentence in ctx["briefing"]:
            assert sentence in html
            assert sentence in markdown

    def test_drug_index_search_filter_markup_and_placement(self, full_result, settings):
        html = render(full_result, settings)
        assert '<section id="drug-index">' in html
        assert 'id="drug-index-filter"' in html
        assert 'type="search"' in html
        assert "<script>" in html or "<script " in html
        assert "<script src" not in html.lower()

        # Input sits after "Look up a drug" and before the first drug index table
        h3_idx = html.index("<h3>Look up a drug</h3>")
        filter_idx = html.index('id="drug-index-filter"')
        table_idx = html.index("<table", filter_idx)
        assert h3_idx < filter_idx < table_idx

        # Invariant #185: "Look into this" still appears before "Look up a drug"
        assert html.index("<h2>Look into this</h2>") < h3_idx

    def test_drug_index_rows_contain_searchable_drug_and_gene_text(
        self, full_result, settings
    ):
        html = render(full_result, settings)
        section = html[
            html.index('<section id="drug-index">') : html.index(
                "</section>", html.index('<section id="drug-index">')
            )
        ]
        assert "clopidogrel" in section
        assert "CYP2C19" in section
        assert "codeine" in section
        assert "CYP2D6" in section

    def test_drug_index_search_absent_from_markdown(self, full_result, settings):
        markdown = render_markdown(full_result, settings)
        assert "Look up a drug" in markdown
        assert not any(
            line == "## Look up a drug"
            for line in markdown.splitlines()
            if re.match(r"^## (?!#)", line)
        )
        assert "<script" not in markdown
        assert "drug-index-filter" not in markdown
        assert 'type="search"' not in markdown


class TestBriefingPgxDenominator:
    """Chunk 15 / #241: the In brief pharmacogenomic line carries a denominator."""

    def test_no_notable_line_carries_denominator_and_untested_count(self):
        callable_pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["citalopram"],
            )
        ]
        tagged_pgx = [
            PgxFinding(gene="MT-RNR1", tagged=True),
            PgxFinding(gene="HLA-B*57:01", tagged=True),
        ]
        uncallable_pgx = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason="Not callable from array data",
            )
            for i in range(1, 20)
        ]
        sentences = report_module.briefing_sentences(
            callable_pgx=callable_pgx,
            uncallable_pgx=uncallable_pgx,
            tagged_pgx=tagged_pgx,
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text = " ".join(sentences)
        assert "1 of 22 medicine genes could be read" in text
        assert "none of those had a non-typical result" in text
        assert (
            "The other 19 could not be read from this input and count as untested."
            in text
        )
        assert "CYP2C19" not in text
        assert "MT-RNR1" not in text
        assert "citalopram" not in text
        assert "GENE01" not in text
        assert "|" not in text
        assert "<table" not in text

    def test_notable_line_keeps_gene_and_gains_clause(self):
        callable_pgx = [
            PgxFinding(
                gene="CYP2C19",
                diplotype="*2/*2",
                phenotype="Poor Metabolizer",
                cpic_level_a_drugs=["citalopram"],
                drugs=["citalopram"],
            )
        ]
        tagged_pgx = [
            PgxFinding(gene="MT-RNR1", tagged=True),
            PgxFinding(gene="HLA-B*57:01", tagged=True),
        ]
        uncallable_pgx = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason="Not callable from array data",
            )
            for i in range(1, 20)
        ]
        sentences = report_module.briefing_sentences(
            callable_pgx=callable_pgx,
            uncallable_pgx=uncallable_pgx,
            tagged_pgx=tagged_pgx,
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text = " ".join(sentences)
        assert "1 of 22 medicine genes could be read" in text
        assert "CYP2C19" in text
        assert "Poor Metabolizer" in text
        assert "is not the typical metaboliser result" in text
        assert "Show a prescriber" in text
        assert "The other 19 could not be read" in text

    def test_no_pgx_stage_sentence_unchanged(self):
        sentences = report_module.briefing_sentences(
            callable_pgx=[],
            uncallable_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=False,
        )
        assert sentences == [
            "The pharmacogenomic stage did not run, so there is no drug-gene result in this report."
        ]
        assert "medicine genes could be read" not in " ".join(sentences)

    def test_all_genes_read_keeps_old_sentence(self):
        sentences_typical = report_module.briefing_sentences(
            callable_pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*1",
                    phenotype="Normal Metabolizer",
                    drugs=["citalopram"],
                )
            ],
            uncallable_pgx=[],
            tagged_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text_typical = " ".join(sentences_typical)
        assert "of 1 medicine" not in text_typical
        assert (
            "Of the pharmacogenomic genes this chip could read, none had a non-typical metaboliser result."
            in text_typical
        )

        sentences_notable = report_module.briefing_sentences(
            callable_pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*2/*2",
                    phenotype="Poor Metabolizer",
                    cpic_level_a_drugs=["citalopram"],
                    drugs=["citalopram"],
                )
            ],
            uncallable_pgx=[],
            tagged_pgx=[],
            worth_acting_on=[],
            reportable_prs=[],
            pgx_stage_ran=True,
        )
        text_notable = " ".join(sentences_notable)
        assert "of 1 medicine" not in text_notable
        assert "Of the genes this chip could read," in text_notable

    def test_denominator_reaches_rendered_report(self, full_result, settings):
        ctx = build_context(full_result, settings)
        assert re.search(
            r"\d+ of \d+ medicine genes could be read", " ".join(ctx["briefing"])
        )


class TestMedicinesOneChapter:
    """Chunk 10 / Issue #236: Medicines rendered once, compact untested table, tag-negatives filed with tagged."""

    @pytest.fixture
    def chunk10_result(self, provenance):
        return AnalysisResult(
            provenance=provenance,
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate metabolizer",
                    drugs=["clopidogrel"],
                ),
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="rs2395029 T (tagged)",
                    phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
                    drugs=["abacavir"],
                    tagged=True,
                    tag_negative=True,
                ),
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason=(
                        "CYP2D6 activity depends on gene deletions, duplications and CYP2D7 "
                        "hybrid alleles. Copy number is not measurable from a genotyping array."
                    ),
                    drugs=["codeine"],
                ),
                PgxFinding(
                    gene="SLCO1B1",
                    uncallable_reason=(
                        f"2 of the 2 positions that define SLCO1B1's star alleles were not "
                        f"observed in this input (rs4149056). {pgx.REFERENCE_ALLELE_SENTENCE} "
                        f"The diplotype is withheld. This is an absence of evidence, not "
                        f"evidence of a normal result."
                    ),
                    drugs=["simvastatin"],
                    defining_positions_total=2,
                    defining_positions_missing=2,
                ),
                PgxFinding(
                    gene="TPMT",
                    uncallable_reason=(
                        "PharmCAT returned no call for TPMT from this input. The positions "
                        "defining its alleles were not all covered by the array, so no "
                        "diplotype can be reported. This is an absence of evidence, not "
                        "evidence of a normal result."
                    ),
                    drugs=["azathioprine"],
                ),
            ],
        )

    def test_reference_allele_sentence_appears_once(self, chunk10_result, settings):
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)
        assert html.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1
        assert md.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1

    def test_no_recommendation_card_for_tag_negative(self, chunk10_result, settings):
        ctx = build_context(chunk10_result, settings)
        recs = [r for cat, items in ctx["grouped_recommendations"] for r in items]
        assert not any(r.gene == "HLA-B*57:01" for r in recs)
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)
        wk_start = html.index("<h2>Worth knowing</h2>")
        wk_end = html.index('<details class="report-section"', wk_start + 1)
        worth_to_number = html[wk_start:wk_end]
        assert "HLA-B*57:01" not in worth_to_number
        md_worth_end = next(
            i
            for i, line in enumerate(md.splitlines())
            if re.match(r"^## (?!#)", line) and line[3:] in ("Medicines", "Appendix")
        )
        worth_line = next(
            i
            for i, line in enumerate(md.splitlines())
            if re.match(r"^## Worth knowing", line)
        )
        worth_to_next = "\n".join(md.splitlines()[worth_line:md_worth_end])
        assert "HLA-B*57:01" not in worth_to_next

        # Filed under Tagged proxy in Medicines, not called or untested
        med_html = html.split("<h2>Medicines</h2>", 1)[1].split("<h2>", 1)[0]
        called_part = med_html[
            med_html.index("Called genes") : med_html.index("Tagged proxy")
        ]
        tagged_part = med_html[
            med_html.index("Tagged proxy") : med_html.index("Untested genes")
        ]
        untested_part = med_html[med_html.index("Untested genes") :]
        assert "HLA-B*57:01" in tagged_part
        assert "HLA-B*57:01" not in called_part
        assert "HLA-B*57:01" not in untested_part

        med_md = md.split("## Medicines", 1)[1].split("\n## ", 1)[0]
        called_part_md = med_md[
            med_md.index("### Called genes") : med_md.index("### Tagged proxy")
        ]
        tagged_part_md = med_md[
            med_md.index("### Tagged proxy") : med_md.index("### Untested genes")
        ]
        untested_part_md = med_md[med_md.index("### Untested genes") :]
        assert "HLA-B\\*57:01" in tagged_part_md
        assert "HLA-B\\*57:01" not in called_part_md
        assert "HLA-B\\*57:01" not in untested_part_md
        assert "57:01" not in called_part_md
        assert "57:01" not in untested_part_md

    def test_drug_index_lead_and_appendix(self, chunk10_result, settings):
        ctx = build_context(chunk10_result, settings)
        lead_statuses = {row["status"] for row in ctx["drug_index_lead"]}
        assert lead_statuses <= {"called", "tagged"}
        lead_drugs = {row["drug"] for row in ctx["drug_index_lead"]}
        all_drugs = {row["drug"] for row in ctx["drug_index"]}
        assert "codeine" not in lead_drugs
        assert "simvastatin" not in lead_drugs
        assert "codeine" in all_drugs
        assert "simvastatin" in all_drugs
        assert "clopidogrel" in lead_drugs
        assert "abacavir" in lead_drugs

        html = render(chunk10_result, settings)
        drug_index_sec = html.split('id="drug-index"', 1)[1].split("</section>", 1)[0]
        lead_html, fold_html = drug_index_sec.split("<details>", 1)
        assert "clopidogrel" in lead_html
        assert "abacavir" in lead_html
        assert "codeine" not in lead_html
        assert "simvastatin" not in lead_html
        assert "azathioprine" not in lead_html
        assert "codeine" in fold_html
        assert "untested" in fold_html

        md = render_markdown(chunk10_result, settings)
        marker = "<summary>Look up a drug</summary>"
        fold_start = md.index(marker)
        fold_end = md.index("</details>", fold_start)
        fold = md[fold_start:fold_end]
        fold_lines = fold.splitlines()
        table_start = next(
            i for i, line in enumerate(fold_lines) if line.startswith("|")
        )
        table_end = table_start
        while table_end < len(fold_lines) and fold_lines[table_end].startswith("|"):
            table_end += 1
        lead_md = "\n".join(fold_lines[table_start:table_end])
        rest_md = "\n".join(fold_lines[table_end:])
        assert "clopidogrel" in lead_md
        assert "abacavir" in lead_md
        assert "codeine" not in lead_md
        assert "simvastatin" not in lead_md
        assert "azathioprine" not in lead_md
        status_vals = {
            line.split("|")[3].strip()
            for line in lead_md.splitlines()
            if line.startswith("|") and "---" not in line and "Status" not in line
        }
        assert status_vals and status_vals <= {"called", "tagged"}

        h2_headings = [line for line in md.splitlines() if re.match(r"^## (?!#)", line)]
        assert h2_headings[-1] == "## Appendix"
        appendix = md[md.rindex("## Appendix") :]
        assert "codeine" in rest_md
        assert "untested" in rest_md
        assert "codeine" in appendix
        assert "untested" in appendix

    def test_compact_untested_table_uses_short_why_and_html_has_fold(
        self, chunk10_result, settings
    ):
        html = render(chunk10_result, settings)
        md = render_markdown(chunk10_result, settings)

        # "0 of 2" positions on chip
        assert "0 of 2" in html
        assert "0 of 2" in md

        # Visible table cells use short_gap_reason
        start = html.index("Untested genes")
        end = html.index("</table>", start)
        html_table = html[start:end]
        assert "Not enough of this gene was on the chip" in html_table
        assert "Needs a dedicated gene test, not this chip" in html_table
        assert "PharmCAT returned no call" not in html_table
        assert "no diplotype can be reported" not in html_table

        # HTML has long reason inside <details>
        assert "<details>" in html
        assert "PharmCAT returned no call for TPMT" in html

        # Markdown table uses short_gap_reason and does not have the long text
        md_table = md[
            md.index("### Untested genes") : md.index(pgx.REFERENCE_ALLELE_SENTENCE)
        ]
        assert "Not enough of this gene was on the chip" in md_table
        assert "PharmCAT returned no call" not in md_table

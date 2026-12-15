"""Tests for standalone pharmacogenomic, FDA, GP, genotype, and panel cards."""

from __future__ import annotations

import re

import pytest

from gene_analyser import pgx, recommend
from gene_analyser.models import (
    AnalysisResult,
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
)
from gene_analyser.recommend import (
    Actionability,
    EvidenceGrade,
    Recommendation,
)
from gene_analyser.recommend import Category as RecCategory
from gene_analyser.report import (
    GP_TEST_MT,
    GP_TEST_NUCLEAR,
    SYNTHETIC_BANNER,
    build_context,
    render,
    render_card,
    render_gp_card,
    render_markdown,
    write_all,
    write_card,
    write_gp_card,
)

from ._report_helpers import _story_finding
from ._report_helpers import full_result as full_result
from ._report_helpers import plausibility_result as plausibility_result
from ._report_helpers import provenance as provenance
from ._report_helpers import settings as settings
from .rich_fixture import (
    html_section_slices,
    report_settings,
    rich_result,
    shared_caveat_counts,
)


class TestImputedPanel:
    def _imputed(self):
        return _story_finding(
            id="rs-imputed",
            name="Imputed catalogue tag",
            status=PanelStatus.IMPUTED,
            dr2=0.95,
            story="Imputed story",
            function="Imputed function",
        )

    def test_imputed_panel_findings_get_their_own_bucket(self, full_result, settings):
        result = full_result.model_copy(
            update={"panel": [_story_finding(), self._imputed()]}
        )
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if self._imputed().category is s["category"]
        )
        assert section["panel_imputed"] == [result.panel[1]]
        assert result.panel[1] not in section["panel"]
        assert (
            not section["panel_typical"]
            or result.panel[1] not in section["panel_typical"]
        )
        assert ctx["catalogue_checked"] == 1
        assert ctx["catalogue_imputed"] == 1

    def test_imputed_panel_finding_is_not_in_genotype_unmeasured(
        self, full_result, settings
    ):
        ctx = build_context(
            full_result.model_copy(update={"panel": [self._imputed()]}), settings
        )
        assert self._imputed().id not in {f.id for f in ctx["genotype_unmeasured"]}

    def test_imputed_panel_finding_does_not_become_a_card(self, full_result, settings):
        ctx = build_context(
            full_result.model_copy(update={"panel": [self._imputed()]}), settings
        )
        assert not ctx["genotype_cards"]

    def test_a_section_with_only_imputed_catalogue_rows_is_not_empty(
        self, full_result, settings
    ):
        ctx = build_context(
            full_result.model_copy(update={"panel": [self._imputed()]}), settings
        )
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.NUTRITION
        )
        assert section["empty"] is False

    def test_section_with_only_not_on_chip_is_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs123",
            name="Metabolism SNP",
            gene="MET1",
            category=Category.METABOLISM,
            tier="supported",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.METABOLISM
        )
        assert section["empty"] is True

    def test_section_with_named_not_on_chip_is_not_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs123",
            name="Metabolism SNP",
            gene="MET1",
            category=Category.METABOLISM,
            tier="supported",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
            named=True,
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.METABOLISM
        )
        assert section["empty"] is False
        html = render(result, settings)
        assert "Metabolism" in html
        assert "Could not be checked on this input:" in html
        assert "Metabolism SNP" in html

    def test_section_with_unmeasured_curiosity_is_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs-curiosity-unmeasured",
            name="Curiosity Unmeasured",
            gene="CUR1",
            category=Category.BRAIN_NERVOUS,
            tier="curiosity",
            genotype="0/0",
            interpretation="Not on chip",
            status=PanelStatus.NOT_ON_CHIP,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.BRAIN_NERVOUS
        )
        assert section["empty"] is True

    def test_section_with_measured_curiosity_is_not_empty(self, provenance, settings):
        finding = PanelFinding(
            id="rs-curiosity-measured",
            name="Curiosity Measured",
            gene="CUR2",
            category=Category.BRAIN_NERVOUS,
            tier="curiosity",
            genotype="0/1",
            interpretation="Measured curiosity",
            status=PanelStatus.MEASURED,
            citation="Paper 2020",
        )
        result = AnalysisResult(provenance=provenance, panel=[finding])
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.BRAIN_NERVOUS
        )
        assert section["empty"] is False

    def test_haplogroups_sets_fitness_section_not_empty(self, provenance, settings):

        result = AnalysisResult(
            provenance=provenance,
            haplogroups=HaplogroupResult(
                mt_haplogroup="H1",
                mt_sites_used=10,
                mt_tool="Haplogrep",
                y_haplogroup="R1b",
                y_sites_used=10,
                y_tool="yhaplo",
            ),
        )
        ctx = build_context(result, settings)
        section = next(
            s for s in ctx["categories"] if s["category"] is Category.FITNESS_TRAITS
        )
        assert section["empty"] is False
        html = render(result, settings)
        assert "Haplogroups — for interest only" in html

    def test_medications_empty_flag_with_uncallable_or_callable_pgx(
        self, provenance, settings
    ):
        uncallable_only = AnalysisResult(
            provenance=provenance,
            pgx=[
                PgxFinding(
                    gene="CYP2D6",
                    uncallable_reason="Structural variation",
                    drugs=["codeine"],
                )
            ],
        )
        ctx1 = build_context(uncallable_only, settings)
        meds1 = next(
            s for s in ctx1["categories"] if s["category"] is Category.MEDICATIONS
        )
        assert meds1["empty"] is False

        callable_pgx = AnalysisResult(
            provenance=provenance,
            pgx=[
                PgxFinding(
                    gene="CYP2C19",
                    diplotype="*1/*2",
                    phenotype="Intermediate metabolizer",
                    drugs=["clopidogrel"],
                )
            ],
        )
        ctx2 = build_context(callable_pgx, settings)
        meds2 = next(
            s for s in ctx2["categories"] if s["category"] is Category.MEDICATIONS
        )
        assert meds2["empty"] is False

        tagged_pgx = AnalysisResult(
            provenance=provenance,
            pgx=[
                PgxFinding(
                    gene="HLA-B*57:01",
                    diplotype="Non-carrier",
                    phenotype="Normal risk",
                    drugs=["abacavir"],
                    is_tagged=True,
                )
            ],
        )
        ctx3 = build_context(tagged_pgx, settings)
        meds3 = next(
            s for s in ctx3["categories"] if s["category"] is Category.MEDICATIONS
        )
        assert meds3["empty"] is False

    def test_no_recommendation_comes_from_an_imputed_catalogue_row(
        self, full_result, settings
    ):
        result = full_result.model_copy(
            update={
                "panel": [self._imputed()],
                "clinical": [],
                "pgx": [],
                "prs": [],
                "provenance": full_result.provenance.model_copy(
                    update={"build_detected": False}
                ),
            }
        )
        ctx = build_context(result, settings)
        assert ctx["recommendations"] == []

    def test_html_imputed_block_only_when_nonempty(self, full_result, settings):
        empty = render(full_result.model_copy(update={"panel": []}), settings)
        present = render(
            full_result.model_copy(update={"panel": [self._imputed()]}), settings
        )
        assert "Catalogue — imputed, lower confidence" not in empty
        assert "Catalogue — imputed, lower confidence" in present


class TestArchivedPanelCollapse:
    def test_not_on_chip_is_not_a_finding_row(self, full_result, settings):
        full_result.panel = [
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
        html = render(full_result, settings)
        assert "UnmeasuredTagSNP" not in html
        assert "<code>not_on_chip</code>" not in html
        assert "1 catalogue entry not measured on this chip." in html
        assert "<h2>Nutrition</h2>" not in html

    def test_exception_is_lead_table_row(self, full_result, settings):
        full_result.panel = [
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
        html = render(full_result, settings)
        assert "ExceptionSNP" in html
        typical_details = [
            m.group(0)
            for m in re.finditer(r'<details class="rec-more">[\s\S]*?</details>', html)
            if "typical genotype" in m.group(0)
        ]
        assert not any("ExceptionSNP" in d for d in typical_details)
        assert "supported" in html

    def test_typical_measured_is_inside_details(self, full_result, settings):
        full_result.panel = [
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
        html = render(full_result, settings)
        assert "TypicalSNP" in html
        typical_details = [
            m.group(0)
            for m in re.finditer(r'<details class="rec-more">[\s\S]*?</details>', html)
            if "typical genotype" in m.group(0)
        ]
        assert len(typical_details) == 1
        assert "TypicalSNP" in typical_details[0]


class TestPharmacogenomicCard:
    """The card is handed to someone else, so it has to stand on its own: no

    dose language, every uncallable gene visible, and no disagreement with the
    main report about which genes exist.
    """

    def test_card_is_a_standalone_document(self, full_result, settings):
        card = render_card(full_result, settings)
        assert card.startswith("<!doctype html>")
        assert "</html>" in card

    def test_card_makes_no_external_requests(self, full_result, settings):
        """A card handed to a pharmacist must not fetch anything, ever."""
        card = render_card(full_result, settings)
        for marker in ("http://", "https://", "//cdn", "<script", "@import", "<link"):
            assert marker not in card, marker

    def test_callable_gene_shows_diplotype_phenotype_and_drugs(
        self, full_result, settings
    ):
        card = render_card(full_result, settings)
        assert "CYP2C19" in card
        assert "*1/*2" in card
        assert "Intermediate Metabolizer" in card
        assert "clopidogrel" in card

    def test_uncallable_gene_appears_with_its_reason(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "CYP2D6" in card
        assert "CYP2D6 activity depends on gene deletions" in card
        assert "CYP2D6 activity depends on gene deletions..." not in card

    def test_uncallable_gene_lists_its_affected_drugs(self, full_result, settings):
        """The likely mistake is copying report.html.j2's uncallable table, which

        omits drugs entirely — a prescriber needs to see codeine/tramadol listed
        against CYP2D6 even though it could not be called.
        """
        card = render_card(full_result, settings)
        assert "codeine" in card
        assert "tramadol" in card

    def test_card_states_no_dose(self, full_result, settings):
        """No dose, dose change or drug-substitution text may appear; `recommendations`

        strings carry exactly that language and must never be rendered on the card.
        """
        card = render_card(full_result, settings)
        assert "25 mg" not in card
        assert "Reduce the starting dose" not in card
        assert re.search(r"\d+\s?mg", card) is None
        assert "no dosing advice" in card.lower()

    def test_card_and_report_agree_on_every_gene(self, full_result, settings):
        html = render(full_result, settings)
        card = render_card(full_result, settings)
        for f in full_result.pgx:
            assert f.gene in html
            assert f.gene in card

    def test_ancestry_notes_render_for_mismatch_and_pair(self, full_result, settings):
        scores = [
            PRSFinding(
                pgs_id="A",
                trait="Trait",
                score=1,
                percentile=40,
                ancestry_used="EAS",
                ancestry_match="mismatched",
                dev_ancestry="European",
                weight_mass_coverage=0.9,
                variants_total=10,
                variants_matched=10,
            ),
            PRSFinding(
                pgs_id="B",
                trait="Trait",
                score=1,
                percentile=65,
                ancestry_used="EAS",
                ancestry_match="matched",
                weight_mass_coverage=0.9,
                variants_total=10,
                variants_matched=10,
            ),
        ]
        result = full_result.model_copy(
            update={
                "prs": scores,
                "ancestry": full_result.ancestry.model_copy(
                    update={"superpopulation": "EAS"}
                ),
            }
        )
        html = render(result, settings)
        assert "may be miscalibrated" in html
        assert "European" in html and "East Asian" in html
        assert "25 percentile points" in html
        assert html.count("25 percentile points") == 1

    def test_matched_score_has_no_mismatch_caveat(self, full_result, settings):
        score = PRSFinding(
            pgs_id="A",
            trait="Trait",
            score=1,
            percentile=50,
            ancestry_used="EUR",
            ancestry_match="matched",
            weight_mass_coverage=0.9,
            variants_total=10,
            variants_matched=10,
        )
        assert "may be miscalibrated" not in render(
            full_result.model_copy(update={"prs": [score]}), settings
        )

    def test_card_says_it_is_not_a_clinical_test(self, full_result, settings):
        card = render_card(full_result, settings)
        assert "This is not a medical test" in card
        assert "not an accredited" in card.lower()
        assert "do not file" in card.lower()

    def test_card_renders_tagged_negative_in_tagged_section_with_proxy_evidence(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="HLA-B*57:01",
                diplotype="rs2395029 T (tagged)",
                phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
                drugs=["abacavir"],
                tagged=True,
                tag_negative=True,
            )
        ]
        card = render_card(full_result, settings)
        assert "Tagged proxy results (not sequenced types)" in card
        assert "proxy SNP, not a sequenced type" in card
        assert "HLA-B*57:01" in card
        # Callable section shows empty state
        assert "No gene could be called from this data" in card

    def test_card_medication_list_with_unmatched_and_empty_cell_caveat(
        self, full_result, settings
    ):
        full_result.profile = Profile(medications=["clopidogrel", "Panadol"])
        card = render_card(full_result, settings)
        assert "Reported medications" in card
        assert "Panadol" in card
        assert "listed, name not recognised" in card
        assert "clopidogrel" in card
        assert 'An empty "Currently taking" cell' in card

    def test_card_has_no_dark_mode_block(self, full_result, settings):
        """The card is print-first; a dark-mode block would print as an unreadable

        grey slab and waste toner.
        """
        card = render_card(full_result, settings)
        assert "prefers-color-scheme" not in card

    def test_external_text_is_escaped(self, full_result, settings):
        full_result.pgx[0].phenotype = "<img src=x onerror=alert(1)>"
        card = render_card(full_result, settings)
        assert "<img src=x" not in card
        assert "&lt;img" in card

    def test_card_is_written_to_the_sample_directory(self, full_result, settings):
        path = write_card(full_result, settings)
        assert path is not None
        assert path.name == "pgx-card.html"
        assert path.exists()

    def test_no_card_when_pharmacogenomics_did_not_run(self, provenance, settings):
        """An empty card handed to a pharmacist would read as "nothing found",

        which is exactly the absent-result-read-as-normal error the rest of the
        pgx handling exists to prevent.
        """
        result = AnalysisResult(provenance=provenance)
        assert write_card(result, settings) is None
        assert not (settings.sample_dir("testsample") / "pgx-card.html").exists()

    def test_write_card_removes_a_stale_card(self, provenance, settings):
        sample_dir = settings.sample_dir("testsample")
        sample_dir.mkdir(parents=True, exist_ok=True)
        stale_card = sample_dir / "pgx-card.html"
        stale_card.write_text("stale card from previous run", encoding="utf-8")
        assert stale_card.exists()

        result = AnalysisResult(provenance=provenance)
        assert write_card(result, settings) is None
        assert not stale_card.exists()

    def test_write_all_includes_the_card(self, full_result, settings):
        paths = write_all(full_result, settings)
        assert "pgx-card.html" in {p.name for p in paths}
        assert "gp-card.html" in {p.name for p in paths}


class TestFdaLabelFlagsCard:
    """Issue #291: FDA boxed-warning / dosage-section flags on the PGx card."""

    def test_flagged_pair_renders_boxed_warning_gene_and_tga_caveat(
        self, full_result, settings
    ):
        card = render_card(full_result, settings)
        assert "boxed warning" in card
        assert "CYP2C19" in card
        assert "Therapeutic Goods Administration" in card
        assert pgx.FDA_LABEL_CAVEAT in card

    def test_no_flagged_pair_omits_boxed_warning_and_caveat(
        self, full_result, settings
    ):
        full_result.pgx = [
            PgxFinding(
                gene="CYP3A5",
                diplotype="*1/*1",
                phenotype="Normal Metabolizer",
                drugs=["tacrolimus"],
            ),
        ]
        card = render_card(full_result, settings)
        assert "boxed warning" not in card
        assert "Regulator labels" not in card
        assert "Therapeutic Goods Administration" not in card
        assert pgx.FDA_LABEL_CAVEAT not in card
        assert "CYP3A5" in card
        assert "Genes that could be called" in card

    def test_flag_lines_lead_with_the_gene_not_the_drug(self, full_result, settings):
        full_result.pgx = [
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
        card = render_card(full_result, settings)
        lines = [
            re.sub(r"<[^>]+>", "", item).strip()
            for item in re.findall(r"<li>(.*?)</li>", card, flags=re.I | re.S)
            if "boxed warning" in item.lower() or "dosage section" in item.lower()
        ]
        assert lines
        drugs = {"clopidogrel", "abacavir", "warfarin"}
        genes = []
        for line in lines:
            lowered = line.lower()
            idx = lowered.find(": boxed warning")
            if idx < 0:
                idx = lowered.find(": dosage section")
            lead = line[:idx].strip().lstrip("- ").strip() if idx >= 0 else line
            assert lead not in drugs
            genes.append(lead)
        assert genes == ["CYP2C19", "HLA-B*57:01", "VKORC1"]


class TestChunk16PgxCard:
    """Issue #242: three-line summary, drug truncation, compact untested table."""

    @pytest.fixture
    def chunk16_result(self, provenance: Provenance) -> AnalysisResult:
        """Synthetic fixture: one notable callable, two typical callable, one tagged
        negative, and nineteen uncallable genes. One callable gene has twelve drugs."""
        callable_notable = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate metabolizer",
            drugs=["clopidogrel"],
            recommendations=["Consider alternative"],
            origin=GenotypeOrigin.MEASURED,
        )
        callable_typical1 = PgxFinding(
            gene="CYP2C9",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=[f"drug{i:02d}" for i in range(1, 13)],
            origin=GenotypeOrigin.MEASURED,
        )
        callable_typical2 = PgxFinding(
            gene="VKORC1",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            drugs=["warfarin"],
            origin=GenotypeOrigin.MEASURED,
        )
        tagged_neg = PgxFinding(
            gene="HLA-B*57:01",
            diplotype="negative",
            phenotype="Negative",
            drugs=["abacavir"],
            tagged=True,
            tag_negative=True,
            origin=GenotypeOrigin.MEASURED,
        )
        from gene_analyser.pgx import REFERENCE_ALLELE_SENTENCE

        uncallable = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason=(
                    f"23 of the 23 positions that define GENE{i:02d}'s star alleles were not observed in "
                    f"this input. {REFERENCE_ALLELE_SENTENCE} The diplotype is withheld."
                ),
                defining_positions_total=23,
                defining_positions_missing=23,
                drugs=["aspirin"],
            )
            for i in range(1, 20)
        ]
        return AnalysisResult(
            provenance=provenance,
            pgx=[
                callable_notable,
                callable_typical1,
                callable_typical2,
                tagged_neg,
                *uncallable,
            ],
        )

    def test_summary_counts_match_the_fixture(self, chunk16_result, settings):
        card = render_card(chunk16_result, settings)
        assert (
            "3 genes read: CYP2C19 Intermediate metabolizer, 2 with the usual result."
            in card
        )
        assert "1 tag SNP negative (not clearance)." in card
        assert (
            "19 genes untested; a dedicated pharmacogenomic panel is needed before any of their drugs."
            in card
        )
        summary_pos = card.index("3 genes read: CYP2C19 Intermediate metabolizer")
        table_pos = card.index("<table")
        assert summary_pos < table_pos

    def test_drug_cell_truncates_at_eight_with_a_pointer(
        self, chunk16_result, settings
    ):
        card = render_card(chunk16_result, settings)
        assert "drug08" in card
        assert "drug09" not in card
        assert "and 4 more (full list in report.html)" in card
        report_html = render(chunk16_result, settings)
        assert "drug09" in report_html

    def test_reference_allele_footnote_appears_once(self, chunk16_result, settings):
        from gene_analyser import pgx

        card = render_card(chunk16_result, settings)
        assert card.count(pgx.REFERENCE_ALLELE_SENTENCE) == 1

    def test_rows_read_notable_then_tagged_then_typical_then_untested(
        self, chunk16_result, settings
    ):
        tagged_pos = PgxFinding(
            gene="HLA-A*31:01",
            diplotype="positive",
            phenotype="Positive",
            drugs=["carbamazepine"],
            tagged=True,
            tag_negative=False,
            origin=GenotypeOrigin.MEASURED,
        )
        chunk16_result.pgx.append(tagged_pos)
        card = render_card(chunk16_result, settings)

        cyp2c19_pos = card.index("CYP2C19")
        typical_pos = card.index("CYP2C9")
        tagged_heading_pos = card.index("Tagged proxy results")
        untested_heading_pos = card.index("Genes that could NOT be called")

        assert cyp2c19_pos < typical_pos < untested_heading_pos
        assert cyp2c19_pos < tagged_heading_pos < untested_heading_pos

        hla_a_pos = card.index("HLA-A*31:01")
        hla_b_pos = card.index("HLA-B*57:01")
        assert hla_a_pos < hla_b_pos

    def test_untested_rows_are_one_short_reason_and_a_position_count(
        self, chunk16_result, settings
    ):
        from gene_analyser import pgx

        card = render_card(chunk16_result, settings)
        for i in range(1, 20):
            assert f"GENE{i:02d}" in card
        assert card.count("0 of 23") == 19
        tr_matches = re.findall(r"<tr>(.*?)</tr>", card, re.DOTALL)
        for tr in tr_matches:
            assert pgx.REFERENCE_ALLELE_SENTENCE not in tr
        why_cells = re.findall(
            r"<td>Not enough of this gene was on the chip</td>", card
        )
        assert len(why_cells) == 19
        for cell in why_cells:
            inner = cell.replace("<td>", "").replace("</td>", "")
            assert len(inner) <= 60

    def test_one_callable_and_nineteen_untested_stays_short(self, provenance, settings):
        callable_one = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate metabolizer",
            drugs=["clopidogrel"],
            origin=GenotypeOrigin.MEASURED,
        )
        from gene_analyser.pgx import REFERENCE_ALLELE_SENTENCE

        uncallable = [
            PgxFinding(
                gene=f"GENE{i:02d}",
                uncallable_reason=(
                    f"23 of the 23 positions that define GENE{i:02d}'s star alleles were not observed in "
                    f"this input. {REFERENCE_ALLELE_SENTENCE} The diplotype is withheld."
                ),
                defining_positions_total=23,
                defining_positions_missing=23,
                drugs=["aspirin"],
            )
            for i in range(1, 20)
        ]
        res = AnalysisResult(
            provenance=provenance,
            pgx=[callable_one, *uncallable],
        )
        card = render_card(res, settings)
        visible_text = re.sub(r"<[^>]+>", " ", card)
        visible_text = " ".join(visible_text.split())
        # Budget is about 15% above the measured fixture (4811 chars), standing in
        # for "fits two A4 pages at the existing CSS", which was checked by printing.
        # If a later change trips it, the fix is to shorten the card, not to raise the number.
        assert len(visible_text) < 5600


class TestGpCard:
    """The printable GP handoff card for carrier and confirmatory findings.

    A physical A4 sheet with black-and-white photocopy-safe styling, no
    medicines/PGx rows, and up to 3 action items from discuss_actions.
    """

    def test_brca1_confirmatory_appears_and_pgx_does_not(self, full_result, settings):
        html = render_gp_card(full_result, settings)
        assert html.startswith("<!doctype html>")
        assert "</html>" in html
        assert "Carrier and confirmatory findings" in html
        assert "BRCA1" in html
        assert "Hereditary breast ovarian cancer syndrome" in html
        assert "not a diagnostic result" in html.lower()

        # PGx items stay on pgx-card.html
        assert "CYP2C19" not in html
        assert "clopidogrel" not in html
        assert "CYP2D6" not in html
        assert "codeine" not in html
        assert "tramadol" not in html
        assert "uncallable" not in html.lower()

    def test_omitted_when_nothing_to_hand_over(self, full_result, settings):
        full_result.clinical = []
        path = write_gp_card(full_result, settings)
        assert path is None
        assert not (settings.sample_dir("testsample") / "gp-card.html").exists()

        rendered_html = render(full_result, settings)
        assert 'href="gp-card.html"' not in rendered_html
        assert "`gp-card.html`" not in render_markdown(full_result, settings)

        ctx = build_context(full_result, settings)
        assert ctx["gp_card_name"] == ""
        assert ctx["gp_handoff"] == []

    def test_write_gp_card_removes_a_stale_card(self, full_result, settings):
        sample_dir = settings.sample_dir("testsample")
        sample_dir.mkdir(parents=True, exist_ok=True)
        stale = sample_dir / "gp-card.html"
        stale.write_text("stale GP card from earlier run", encoding="utf-8")
        assert stale.exists()

        full_result.clinical = []
        assert write_gp_card(full_result, settings) is None
        assert not stale.exists()

    def test_quiet_carrier_cftr_het_appears(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                chrom="7",
                pos=117559590,
                ref="ATCT",
                alt="A",
                rsid="rs121908745",
                genotype="0/1",
                zygosity="heterozygous",
                gene="CFTR",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Cystic fibrosis"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        path = write_gp_card(full_result, settings)
        assert path is not None
        assert path.name == "gp-card.html"
        assert path.exists()

        html = render_gp_card(full_result, settings)
        assert "CFTR" in html or "Cystic fibrosis" in html
        assert "Carrier:" in html or "cystic fibrosis" in html.lower()
        assert "CYP2C19" not in html

    def test_hfe_het_writes_a_card_with_quiet_carrier_wording(
        self, full_result, settings
    ):
        """Issue #228: the quiet carrier now leads and is handed off; the
        wording stays quiet and the source is the measured call, not a list."""
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        recs = recommend.build(full_result, settings)
        hfe_recs = [r for r in recs if r.gene == "HFE"]
        assert len(hfe_recs) == 1
        assert hfe_recs[0].category is RecCategory.FAMILY
        assert "planning a family" in hfe_recs[0].action.lower()
        assert hfe_recs[0].actionability_source == "measured pathogenic call"
        path = write_gp_card(full_result, settings)
        assert path is not None
        html = path.read_text(encoding="utf-8")
        assert hfe_recs[0].headline in html
        assert "planning a family" in html.lower()
        assert (settings.sample_dir("testsample") / "gp-card.html").exists()

    def test_three_item_cap_and_overflow(self, full_result, settings):
        genes = [
            ("BRCA1", "17", 43044295, "Hereditary breast ovarian cancer syndrome"),
            ("BRCA2", "13", 32315474, "Hereditary breast ovarian cancer condition two"),
            ("TP53", "17", 7673802, "Li-Fraumeni syndrome"),
            ("MLH1", "3", 37034841, "Lynch syndrome"),
        ]
        full_result.clinical = [
            ClinicalFinding(
                gene=g,
                chrom=ch,
                pos=pos,
                ref="C",
                alt="T",
                genotype="1/1",
                zygosity="homozygous_alt",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=[cond],
                origin=GenotypeOrigin.MEASURED,
            )
            for g, ch, pos, cond in genes
        ]
        ctx = build_context(full_result, settings)
        assert len(ctx["gp_handoff"]) == 3
        assert ctx["gp_handoff_further"] == 1

        html = render_gp_card(full_result, settings)
        assert "Hereditary breast ovarian cancer syndrome" in html
        assert "Hereditary breast ovarian cancer condition two" in html
        assert "Lynch syndrome" in html
        assert "Li-Fraumeni syndrome" not in html
        assert "Further 1 finding is in the full report." in html

    def test_no_external_urls_inline_css_only(self, full_result, settings):
        html = render_gp_card(full_result, settings)
        assert "http://" not in html
        assert "https://" not in html
        assert "<link" not in html.lower()
        assert "<script" not in html.lower()
        assert "prefers-color-scheme" not in html

    def test_escaping(self, full_result, settings):
        full_result.clinical[0].conditions = ["<img src=x onerror=alert(1)>"]
        html = render_gp_card(full_result, settings)
        assert "<img src=x" not in html
        assert "&lt;img" in html

    def test_write_all_behaviour(self, full_result, settings):
        paths = write_all(full_result, settings)
        names = {p.name for p in paths}
        assert "gp-card.html" in names
        assert "pgx-card.html" in names
        assert "report.html" in names
        assert "report.md" in names

        # When clinical is empty, gp-card is omitted but pgx-card remains
        full_result.clinical = []
        paths_no_clinical = write_all(full_result, settings)
        names_no_clinical = {p.name for p in paths_no_clinical}
        assert "gp-card.html" not in names_no_clinical
        assert "pgx-card.html" in names_no_clinical

    def test_report_file_links(self, full_result, settings):
        html = render(full_result, settings)
        assert 'href="gp-card.html"' in html
        assert "<code>gp-card.html</code>" in html
        md = render_markdown(full_result, settings)
        assert "`gp-card.html`" in md

        full_result.clinical = []
        html_no_gp = render(full_result, settings)
        assert "gp-card.html" not in html_no_gp
        md_no_gp = render_markdown(full_result, settings)
        assert "gp-card.html" not in md_no_gp

    def test_rare_confirmatory_item_shows_frequency_plausibility_and_test_type(
        self, plausibility_result, settings
    ):
        html = render_gp_card(plausibility_result, settings)
        assert "Population frequency: 1e-05 (gnomAD v4.1 exomes)" in html
        assert "a misread is more likely than a real carrier call" in html
        assert GP_TEST_NUCLEAR in html

    def test_common_confirmatory_item_has_no_plausibility_sentence(
        self, plausibility_result, settings
    ):
        html = render_gp_card(plausibility_result, settings)
        assert "Population frequency: 0.02 (ClinVar AF_EXAC)" in html
        assert GP_TEST_NUCLEAR in html
        assert html.count("a misread is more likely than a real carrier call") == 1

    def test_mt_item_names_mitochondrial_sequencing(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                chrom="MT",
                pos=1555,
                ref="A",
                alt="G",
                rsid="rs267606617",
                genotype="1",
                zygosity="homoplasmic",
                gene="MT-RNR1",
                clinical_significance="Pathogenic",
                review_stars=3,
                conditions=["Aminoglycoside-induced sensorineural deafness"],
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        html = render_gp_card(full_result, settings)
        assert GP_TEST_MT in html
        assert "targeted variant confirmation" not in html

    def test_quiet_carrier_keeps_its_three_lines(self, full_result, settings):
        full_result.clinical = [
            ClinicalFinding(
                rsid="rs1800562",
                chrom="6",
                pos=26_092_913,
                ref="G",
                alt="A",
                genotype="0/1",
                zygosity="heterozygous",
                gene="HFE",
                clinical_significance="Pathogenic",
                review_stars=4,
                conditions=["Hereditary hemochromatosis"],
                clinvar_variation_id="VCV000000009",
                origin=GenotypeOrigin.MEASURED,
            )
        ]
        html = render_gp_card(full_result, settings)
        assert "Confirmatory test that settles this" not in html
        assert "a misread is more likely than a real carrier call" not in html
        assert "Population frequency:" in html
        assert "planning a family" in html.lower()
        assert "Next step:" in html

    def test_item_without_a_clinical_link_gets_no_test_line(
        self, full_result, settings, monkeypatch
    ):
        unlinked_rec = Recommendation(
            category=RecCategory.CONFIRMATORY,
            title="Unlinked variant finding",
            meaning="Carrier of an unlinked variant.",
            action="Discuss with GP.",
            rationale="Unlinked variant rationale.",
            source="Test source",
            citation="Test citation",
            grade=EvidenceGrade.SUPPORTED,
            actionability=Actionability.ACTIONABLE,
            finding_ref="rs999999999",
        )
        monkeypatch.setattr(
            "gene_analyser.recommend.build",
            lambda res, s: [unlinked_rec],
        )
        html = render_gp_card(full_result, settings)
        assert "Unlinked variant finding" in html
        assert "Confirmatory test that settles this" not in html

    def test_gp_card_keeps_banner_print_css_and_medicines_pointer(
        self, full_result, settings
    ):
        full_result.provenance.synthetic = True
        html = render_gp_card(full_result, settings)
        assert SYNTHETIC_BANNER in html
        assert "@page" in html
        assert "Medicines are not on this page" in html


class TestGenotypeCardsPlacement:
    def test_cards_render_after_look_into_this_and_outside_rest_of_report(
        self, full_result, settings
    ):
        full_result.panel = [
            _story_finding(genotype="1/1", noteworthy_genotypes=["1/1"])
        ]
        html = render(full_result, settings)
        md = render_markdown(full_result, settings)

        assert "<h2>Look into this</h2>" in html
        assert '<details class="report-section" id="chapter-nutrition"' in html
        assert '<details class="report-section" id="appendix"' in html

        nutrition_start = html.index(
            '<details class="report-section" id="chapter-nutrition"'
        )
        nutrition_end = html.index("</details>", nutrition_start)
        nutrition_inner = html[nutrition_start:nutrition_end]
        assert 'class="snp-card"' in nutrition_inner
        assert "Story SNP" in nutrition_inner

        look_into_this_idx = html.index("<h2>Look into this</h2>")
        appendix_idx = html.index('<details class="report-section" id="appendix"')
        assert look_into_this_idx < nutrition_start < appendix_idx

        assert "Look into this" in md
        assert "Your genotypes" not in [
            line[3:] for line in md.splitlines() if re.match(r"^## (?!#)", line)
        ]
        assert "Worth knowing" in md
        assert "<summary>Data quality</summary>" in md
        assert "## Nutrition" in md

        look = md.index("Look into this")
        worth = md.index("## Worth knowing")
        nutrition = md.index("## Nutrition")
        assert look < worth < nutrition
        assert "### GENE" not in md[look:worth]
        assert "### GENE" in md[nutrition:]
        assert nutrition < md.index("<summary>Data quality</summary>")


class TestNamedGenotypeCardsAndLists:
    """Issue #237 / Chunk 11: cards only for noteworthy/unresolved-with-story,
    collapsed Also-checked and Could-not-be-checked lines."""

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

    def test_three_findings_card_and_named_lists(
        self, full_result, settings, three_findings
    ):
        result = full_result.model_copy(update={"panel": three_findings})
        ctx = build_context(result, settings)

        # Card count: exactly one card (finding 2)
        assert len(ctx["genotype_cards"]) == 1
        assert ctx["genotype_cards"][0]["finding"].id == "rs-noteworthy"

        section = next(
            s for s in ctx["categories"] if s["category"] is Category.HEART_BLOOD
        )
        assert [f.id for f in section["also_checked"]] == ["rs-ref-story"]
        assert [f.id for f in section["could_not_check"]] == ["rs-named-gap"]
        assert section["panel_typical_rest"] == []

        html = render(result, settings)

        # Only noteworthy card renders as a snp-card
        cards = re.findall(r'<article class="snp-card"[^>]*>', html)
        assert len(cards) == 1
        assert 'data-snp="rs-noteworthy"' in cards[0]
        assert "Noteworthy Variant" in html

        chapter = html.split("<h2>Heart, blood and circulation</h2>", 1)[1].split(
            "</details>", 1
        )[0]
        cards_part = chapter[: chapter.index('<p class="note also-checked">')]
        assert "Noteworthy Variant" in cards_part
        assert "Ref Story Variant" not in cards_part
        assert "Famous Gap Variant" not in cards_part

        # Also checked paragraph
        also_match = re.search(
            r'<p class="note also-checked">(.*?)</p>', chapter, re.DOTALL
        )
        assert also_match is not None
        also_p = also_match.group(1)
        assert "Ref Story Variant" in also_p
        assert "Noteworthy Variant" not in also_p
        assert "Famous Gap Variant" not in also_p

        hit_match = re.search(
            r'<span class="checked-hit"[^>]*data-snp="rs-ref-story"[^>]*>', also_p
        )
        assert hit_match is not None
        hit_tag = hit_match.group(0)
        assert "data-search=" in hit_tag
        for token in (
            "rs-ref-story",
            "gene1",
            "ref story variant",
            "a story headline",
            "study observed a finding in a large cohort",
        ):
            assert token in hit_tag.lower()

        # Could not be checked paragraph
        could_match = re.search(
            r'<p class="note could-not-check">(.*?)</p>', chapter, re.DOTALL
        )
        assert could_match is not None
        could_p = could_match.group(1)
        assert "Famous Gap Variant" in could_p
        assert "Ref Story Variant" not in could_p
        assert "Noteworthy Variant" not in could_p

        gap_match = re.search(
            r'<span class="checked-hit"[^>]*data-snp="rs-named-gap"[^>]*>', could_p
        )
        assert gap_match is not None
        gap_tag = gap_match.group(0)
        assert "data-search=" in gap_tag
        for token in ("rs-named-gap", "gene3", "famous gap variant"):
            assert token in gap_tag.lower()

        # Finding 3 reason in fold outside the one-liner
        assert "Famous Gap Variant — Variant not assayed on this array" in chapter

        # Coverage reports 2 measured, 1 not on this chip
        assert "Catalogue: 2 measured, 0 imputed, 1 not on this chip." in html

    def test_not_an_all_clear_sentence_present_for_typical_only(
        self, full_result, settings
    ):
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
        result = full_result.model_copy(update={"panel": [f1]})
        html = render(result, settings)
        assert (
            "That is not an all-clear — this catalogue does not test every variant."
            in html
        )
        # Exactly once in the chapter
        assert (
            html.count(
                "That is not an all-clear — this catalogue does not test every variant."
            )
            == 1
        )


class TestChunk14CardCopyDensity:
    """Issue #240: Copy density and card layout in HTML report."""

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
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        counts = shared_caveat_counts(action_slice)
        assert counts[recommend.NOT_DIAGNOSTIC] == 1

    def test_exactly_one_details_fold_per_card(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        assert action_slice.count('<details class="rec-more rec-fold">') == 5

    def test_fold_contains_record_id_and_citation(self, five_card_result):
        from markupsafe import escape as jinja_escape

        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        ctx = build_context(five_card_result, s)
        cards = ctx["worth_acting_on"]
        assert len(cards) == 5
        for r in cards:
            marker = f"<code>{r.source}</code>"
            assert marker in action_slice
            assert str(jinja_escape(r.citation)) in action_slice

        fold_start = action_slice.index('<details class="rec-more rec-fold">')
        fold_end = action_slice.index("</details>", fold_start)
        first_fold = action_slice[fold_start:fold_end]
        assert f"<code>{cards[0].source}</code>" in first_fold
        assert str(jinja_escape(cards[0].citation)) in first_fold

    def test_appendix_contains_dr2_and_grch(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        appendix_slice = slices["appendix"]
        assert "DR2" in appendix_slice
        assert "GRCh" in appendix_slice

    def test_card_text_not_lost(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        slices = html_section_slices(html)
        action_slice = slices["look-into-this"]
        assert recommend.NOT_DIAGNOSTIC in action_slice
        fold_start = action_slice.index('<details class="rec-more rec-fold">')
        fold_end = action_slice.index("</details>", fold_start)
        first_fold = action_slice[fold_start:fold_end]
        assert recommend.NOT_DIAGNOSTIC not in first_fold
        assert "Frequency caveat text for card" in first_fold

    def test_about_this_file_no_action(self, five_card_result):
        s = report_settings()
        html = render(five_card_result, s)
        assert "No action. Listed so this is not silent." not in html
        assert html.count("No action from anything here.") == 1

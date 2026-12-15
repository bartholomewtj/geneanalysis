"""The FHIR R4 Genomics Reporting export (`gene_analyser.fhir`).

Structural and invariant checks that run offline, without Java. Conformance
to the IG's profiles is checked separately with the official HL7 FHIR
Validator (see the README's "FHIR export" section); these tests pin the
rules that make the export honest, which no validator knows about.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gene_analyser import fhir, pgx
from gene_analyser.config import Settings
from gene_analyser.models import (
    AnalysisResult,
    GenotypeOrigin,
    PgxFinding,
    Provenance,
    SourceKind,
)
from gene_analyser.report import write_all

from .rich_fixture import rich_result

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

SAMPLE_ID = "alice-smith-private"


def _result(*, synthetic: bool = False, pgx: list[PgxFinding] | None = None):
    return AnalysisResult(
        provenance=Provenance(
            sample_id=SAMPLE_ID,
            source="23andMe",
            source_files=["alice_smith_genome.txt"],
            synthetic=synthetic,
            pharmcat_version="3.0.1",
            analysed_at=datetime(2026, 8, 21, 9, 30, 15, 123456, tzinfo=UTC),
        ),
        pgx=pgx if pgx is not None else _findings(),
    )


def _findings() -> list[PgxFinding]:
    return [
        PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*2",
            phenotype="Intermediate Metabolizer",
            activity_score="1.0",
            drugs=["clopidogrel", "citalopram"],
            cpic_level_a_drugs=["clopidogrel"],
            recommendations=["Use an alternative antiplatelet agent."],
            defining_positions_total=12,
            defining_positions_missing=0,
        ),
        PgxFinding(
            gene="SLCO1B1",
            diplotype="*1/*5",
            phenotype="Decreased Function",
            drugs=["simvastatin"],
            origin=GenotypeOrigin.IMPUTED,
            defining_positions_total=4,
            defining_positions_missing=0,
        ),
        PgxFinding(
            gene="VKORC1",
            diplotype="rs9923231 C/T",
            phenotype="Intermediate Warfarin Sensitivity",
            drugs=["warfarin"],
            defining_positions_total=1,
            defining_positions_missing=0,
        ),
        PgxFinding(
            gene="CYP2C9",
            diplotype="*1/*1",  # Never audited: a reference call may be assumed.
            phenotype="Normal Metabolizer",
            drugs=["phenytoin"],
        ),
        PgxFinding(
            gene="CYP2D6",
            diplotype="*1/*1",  # PharmCAT printed one; the refusal must win.
            phenotype="Normal Metabolizer",
            uncallable_reason="CYP2D6 activity depends on copy number.",
            drugs=["codeine"],
        ),
        PgxFinding(
            gene="DPYD",
            phenotype="Indeterminate",
            drugs=["fluorouracil"],
        ),
        PgxFinding(
            gene="HLA-B*57:01",
            diplotype="rs2395029 T/T",
            phenotype=pgx.HLA_B_5701_NEGATIVE_PHENOTYPE,
            drugs=["abacavir"],
            tagged=True,
            tag_negative=True,
        ),
    ]


def _resources(bundle: dict) -> list[dict]:
    return [entry["resource"] for entry in bundle["entry"]]


def _report(bundle: dict) -> dict:
    (report,) = [
        r for r in _resources(bundle) if r["resourceType"] == "DiagnosticReport"
    ]
    return report


def _observations(bundle: dict, profile: str) -> list[dict]:
    return [
        r
        for r in _resources(bundle)
        if r["resourceType"] == "Observation" and profile in r["meta"]["profile"]
    ]


def _genes(observation: dict) -> set[str]:
    """Genes an Observation is about: gene-studied on a Genotype, the leading
    gene of the conclusion string on a TherapeuticImplication (whose profile
    has no gene-studied slice)."""
    components = observation.get("component", [])
    studied = {
        c["valueCodeableConcept"]["text"]
        for c in components
        if c["code"]["coding"][0]["code"] == fhir.LOINC_GENE_STUDIED
    }
    if studied or fhir.PROFILE_THERAPEUTIC not in observation["meta"]["profile"]:
        return studied
    return {
        fhir.hgnc_symbol(c["valueString"].split(" ", 1)[0])
        for c in components
        if c["code"]["coding"][0]["code"] == "conclusion-string"
    }


def _codes(concept: dict) -> set[tuple[str, str]]:
    return {(c["system"], c["code"]) for c in concept.get("coding", [])}


def _notes(report: dict, code: str) -> list[str]:
    return [
        ext["valueAnnotation"]["text"]
        for ext in report.get("extension", [])
        if ext["url"] == fhir.EXT_REPORT_NOTE
        and ext["valueAnnotation"]["extension"][0]["valueCodeableConcept"]["coding"][0][
            "code"
        ]
        == code
    ]


@pytest.fixture
def bundle() -> dict:
    return fhir.build_bundle(_result())


class TestShape:
    def test_collection_bundle_of_one_report_and_its_observations(self, bundle):
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "collection"
        kinds = [r["resourceType"] for r in _resources(bundle)]
        assert kinds.count("DiagnosticReport") == 1
        assert set(kinds) == {"DiagnosticReport", "Observation"}

    def test_report_uses_the_genomic_report_profile_and_codes(self, bundle):
        report = _report(bundle)
        assert report["meta"]["profile"] == [fhir.PROFILE_REPORT]
        assert _codes(report["code"]) == {(fhir.LOINC, "51969-4")}
        assert _codes(report["category"][0]) == {(fhir.CS_V2_0074, "GE")}

    def test_every_observation_carries_both_required_categories(self, bundle):
        for obs in _resources(bundle)[1:]:
            cats = set().union(*(_codes(c) for c in obs["category"]))
            assert (fhir.CS_OBS_CATEGORY, "laboratory") in cats
            assert (fhir.CS_V2_0074, "GE") in cats

    def test_genotype_observation_codes(self, bundle):
        (cyp2c19,) = [
            o
            for o in _observations(bundle, fhir.PROFILE_GENOTYPE)
            if "CYP2C19" in _genes(o)
        ]
        assert _codes(cyp2c19["code"]) == {(fhir.LOINC, "84413-4")}
        assert cyp2c19["valueCodeableConcept"] == {"text": "CYP2C19 *1/*2"}
        gene = cyp2c19["component"][0]["valueCodeableConcept"]
        assert _codes(gene) == {(fhir.HGNC, "HGNC:2621")}

    def test_metabolizer_phenotype_is_loinc_coded_with_the_cpic_term_kept(self, bundle):
        (implication,) = [
            o
            for o in _observations(bundle, fhir.PROFILE_THERAPEUTIC)
            if "CYP2C19" in _genes(o)
        ]
        (value,) = [
            c["valueCodeableConcept"]
            for c in implication["component"]
            if c["code"]["coding"][0]["code"] == "therapeutic-implication"
        ]
        assert _codes(value) == {(fhir.LOINC, "LA10317-8")}
        assert value["text"] == "Intermediate Metabolizer"
        drugs = {
            c["valueCodeableConcept"]["text"]
            for c in implication["component"]
            if c["code"]["coding"][0]["code"] == fhir.LOINC_MEDICATION_ASSESSED
        }
        assert drugs == {"clopidogrel", "citalopram"}

    def test_a_phenotype_without_an_exact_loinc_answer_stays_text(self, bundle):
        (vkorc1,) = [
            o
            for o in _observations(bundle, fhir.PROFILE_THERAPEUTIC)
            if "VKORC1" in _genes(o)
        ]
        (value,) = [
            c["valueCodeableConcept"]
            for c in vkorc1["component"]
            if c["code"]["coding"][0]["code"] == "therapeutic-implication"
        ]
        assert value == {"text": "Intermediate Warfarin Sensitivity"}

    def test_implication_is_derived_from_its_genotype(self, bundle):
        full_urls = {e["fullUrl"]: e["resource"] for e in bundle["entry"]}
        for implication in _observations(bundle, fhir.PROFILE_THERAPEUTIC):
            (ref,) = implication["derivedFrom"]
            target = full_urls[ref["reference"]]
            assert fhir.PROFILE_GENOTYPE in target["meta"]["profile"]
            assert _genes(target) == _genes(implication)
            # The profile defines no gene-studied slice on an implication.
            assert fhir.LOINC_GENE_STUDIED not in json.dumps(implication)

    def test_every_reference_resolves_inside_the_bundle(self, bundle):
        full_urls = {e["fullUrl"] for e in bundle["entry"]}
        report = _report(bundle)
        refs = [r["reference"] for r in report["result"]]
        assert set(refs) == full_urls - {bundle["entry"][0]["fullUrl"]}
        for entry in bundle["entry"]:
            assert entry["fullUrl"] == "urn:uuid:" + entry["resource"]["id"]

    def test_dosing_recommendations_are_not_exported(self, bundle):
        assert "alternative antiplatelet" not in json.dumps(bundle).lower()

    def test_hgnc_table_covers_every_gene_the_export_names(self):
        for gene in ("CYP2C19", "HLA-B*57:01", "MT-RNR1", "IFNL3"):
            assert fhir.hgnc_symbol(gene) in fhir.HGNC_IDS


class TestRefusals:
    def test_a_refused_gene_is_never_a_result(self, bundle):
        for obs in _resources(bundle)[1:]:
            assert "CYP2D6" not in _genes(obs)

    def test_a_refused_gene_is_named_in_the_not_reported_note(self, bundle):
        (note,) = [
            n for n in _notes(_report(bundle), "test-methodology") if "untested" in n
        ]
        assert "CYP2D6: CYP2D6 activity depends on copy number." in note
        assert "DPYD: No diplotype was called." in note

    def test_a_gene_with_no_diplotype_is_never_a_result(self, bundle):
        for obs in _resources(bundle)[1:]:
            assert "DPYD" not in _genes(obs)

    def test_refused_diplotype_text_does_not_leak(self, bundle):
        # CYP2D6's PharmCAT diplotype must not appear anywhere as a value.
        for obs in _resources(bundle)[1:]:
            assert "*1/*1" not in json.dumps(obs)

    def test_a_tag_snp_is_a_genotype_without_a_therapeutic_implication(self, bundle):
        tagged = [
            o
            for o in _observations(bundle, fhir.PROFILE_GENOTYPE)
            if "HLA-B" in _genes(o)
        ]
        assert len(tagged) == 1
        assert not [
            o
            for o in _observations(bundle, fhir.PROFILE_THERAPEUTIC)
            if "HLA-B" in _genes(o)
        ]
        note = " ".join(n["text"] for n in tagged[0]["note"])
        assert "not clearance" in note
        conclusions = [
            c["valueString"]
            for c in tagged[0]["component"]
            if c["code"]["coding"][0]["code"] == "conclusion-string"
        ]
        assert conclusions == [pgx.HLA_B_5701_NEGATIVE_PHENOTYPE]
        value = tagged[0]["valueCodeableConcept"]["text"]
        assert value == "HLA-B*57:01 tag SNP rs2395029 T/T (not a HLA-B type)"
        method = tagged[0]["method"]["text"]
        assert "not a PharmCAT 3.0.1 star-allele call" in method

    def test_an_unaudited_call_is_never_a_result(self, bundle):
        assert not [o for o in _resources(bundle)[1:] if "CYP2C9" in _genes(o)]
        (note,) = [
            n for n in _notes(_report(bundle), "test-methodology") if "CYP2C9" in n
        ]
        assert f"CYP2C9: {fhir.UNAUDITED_REASON}" in note

    def test_a_call_with_missing_positions_is_never_a_result(self):
        finding = PgxFinding(
            gene="CYP2C19",
            diplotype="*1/*1",
            phenotype="Normal Metabolizer",
            defining_positions_total=12,
            defining_positions_missing=1,
        )
        assert not fhir.exportable(finding)

    def test_all_genes_refused_says_so_rather_than_an_empty_normal(self):
        refused = [f for f in _findings() if not fhir.exportable(f)]
        bundle = fhir.build_bundle(_result(pgx=refused))
        report = _report(bundle)
        assert "result" not in report
        assert len(bundle["entry"]) == 1
        assert report["conclusion"].count("No pharmacogenomic gene could be called")
        assert "not a normal result" in report["conclusion"]


class TestProvenance:
    @staticmethod
    def _gene_obs(bundle, gene):
        return [o for o in _resources(bundle)[1:] if gene in _genes(o)]

    def test_imputed_origin_is_stated_on_every_observation(self, bundle):
        observations = self._gene_obs(bundle, "SLCO1B1")
        assert len(observations) == 2
        for obs in observations:
            assert obs["method"]["text"].startswith("Imputed:")
            assert any("not observations" in n["text"] for n in obs["note"])

    def test_measured_origin_is_stated_and_names_the_caller(self, bundle):
        for obs in self._gene_obs(bundle, "CYP2C19"):
            assert obs["method"]["text"].startswith("Measured:")
            assert "PharmCAT 3.0.1" in obs["method"]["text"]
            assert "consumer genotyping array" in obs["method"]["text"]
            (note,) = obs["note"]
            assert note["text"].startswith("Origin: measured. Not a medical test")

    def test_mixed_origin_is_not_flattened_to_measured(self):
        finding = PgxFinding(
            gene="TPMT",
            diplotype="*1/*3A",
            phenotype="Intermediate Metabolizer",
            origin=GenotypeOrigin.MIXED,
            defining_positions_total=8,
            defining_positions_missing=0,
        )
        bundle = fhir.build_bundle(_result(pgx=[finding]))
        observations = _resources(bundle)[1:]
        assert len(observations) == 2
        for obs in observations:
            assert obs["method"]["text"].startswith("Mixed:")
            assert obs["note"][0]["text"].startswith("Origin: mixed")

    def test_method_names_the_input_kind(self):
        result = _result()
        result.provenance.source_kind = SourceKind.WGS
        bundle = fhir.build_bundle(result)
        (genotype, *_rest) = _resources(bundle)[1:]
        assert "whole-genome sequencing" in genotype["method"]["text"]


class TestDisclaimer:
    def test_conclusion_carries_the_not_a_medical_test_disclaimer(self, bundle):
        conclusion = _report(bundle)["conclusion"]
        assert conclusion.startswith("This is not a medical test.")
        assert "accredited laboratory" in conclusion

    def test_disclaimer_is_also_a_coded_test_disclaimer_note(self, bundle):
        (note,) = _notes(_report(bundle), "test-disclaimer")
        assert note == fhir.disclaimer(_result())

    def test_nothing_is_filed_as_a_final_result(self, bundle):
        assert {r["status"] for r in _resources(bundle)} == {"preliminary"}

    def test_every_observation_carries_the_caution_on_its_own(self, bundle):
        observations = _resources(bundle)[1:]
        assert observations
        for obs in observations:
            assert fhir.OBSERVATION_CAUTION in obs["note"][0]["text"]

    def test_the_bundle_says_not_to_file_it_in_a_clinical_record(self, bundle):
        for resource in _resources(bundle):
            display = resource["subject"]["display"]
            assert "do not file this bundle in a clinical record" in display
            assert "on import" not in display


class TestPrivacy:
    def test_subject_is_a_placeholder_and_no_patient_is_exported(self, bundle):
        for resource in _resources(bundle):
            assert resource["resourceType"] != "Patient"
            subject = resource["subject"]
            assert subject["type"] == "Patient"
            assert "reference" not in subject
            assert "identifier" not in subject

    def test_sample_id_and_file_names_are_not_exported(self, bundle):
        text = json.dumps(bundle)
        assert SAMPLE_ID not in text
        assert "alice" not in text.lower()

    def test_real_input_is_not_tagged_as_test_data(self, bundle):
        assert "HTEST" not in json.dumps(bundle)

    def test_synthetic_input_is_tagged_and_bannered(self):
        bundle = fhir.build_bundle(_result(synthetic=True))
        assert bundle["meta"]["tag"][0]["code"] == "HTEST"
        for resource in _resources(bundle):
            assert resource["meta"]["tag"][0]["code"] == "HTEST"
        report = _report(bundle)
        assert report["conclusion"].startswith(
            "Synthetic demo data: not a real genome."
        )
        # Synthetic input may name its (fake) source file; real input never does.
        assert any(
            "alice_smith_genome.txt" in n for n in _notes(report, "test-methodology")
        )


class TestDeterminism:
    def test_same_result_gives_byte_identical_output(self):
        assert fhir.render(_result()) == fhir.render(_result())

    def test_different_results_get_different_identifiers(self):
        first = fhir.build_bundle(_result())
        changed = _findings()
        changed[0].diplotype = "*2/*2"
        second = fhir.build_bundle(_result(pgx=changed))
        assert first["identifier"] != second["identifier"]
        assert {e["fullUrl"] for e in first["entry"]}.isdisjoint(
            {e["fullUrl"] for e in second["entry"]}
        )

    def test_input_order_does_not_change_output(self):
        reordered = _result(pgx=list(reversed(_findings())))
        assert fhir.render(reordered) == fhir.render(_result())
        bundle = fhir.build_bundle(reordered)
        genes = [
            next(iter(_genes(o))) for o in _observations(bundle, fhir.PROFILE_GENOTYPE)
        ]
        assert genes == sorted(genes)

    def test_naive_analysis_time_is_read_as_utc_without_microseconds(self):
        result = _result()
        result.provenance.analysed_at = datetime(2026, 8, 21)
        assert fhir.build_bundle(result)["timestamp"] == "2026-08-21T00:00:00+00:00"

    def test_output_is_lf_json_with_trailing_newline(self):
        text = fhir.render(_result())
        assert text.endswith("}\n")
        assert "\r" not in text
        json.loads(text)

    def test_narrative_escapes_markup(self):
        finding = PgxFinding(
            gene="CYP2C9",
            diplotype="*1/<b>*3</b>",
            phenotype="Intermediate Metabolizer",
        )
        bundle = fhir.build_bundle(_result(pgx=[finding]))
        for resource in _resources(bundle):
            assert "<b>" not in resource["text"]["div"]


class TestWriting:
    @pytest.fixture
    def settings(self, tmp_path: Path) -> Settings:
        return Settings(data_dir=tmp_path / "data", results_dir=tmp_path / "results")

    def test_written_beside_the_card(self, settings):
        path = fhir.write(_result(), settings)
        assert path == settings.sample_dir(SAMPLE_ID) / "pgx.fhir.json"
        assert json.loads(path.read_text(encoding="utf-8"))["type"] == "collection"

    def test_no_pgx_stage_writes_nothing_and_removes_a_stale_bundle(self, settings):
        stale = settings.sample_dir(SAMPLE_ID) / "pgx.fhir.json"
        stale.parent.mkdir(parents=True)
        stale.write_text("{}", encoding="utf-8")
        assert fhir.write(_result(pgx=[]), settings) is None
        assert not stale.exists()

    def test_write_all_includes_the_bundle(self, settings):
        result = rich_result()
        names = {p.name for p in write_all(result, settings)}
        assert {"pgx-card.html", "pgx.fhir.json"} <= names
        result.pgx = []
        names = {p.name for p in write_all(result, settings)}
        assert "pgx.fhir.json" not in names


DEMO = REPO_ROOT / "docs" / "demo" / fhir.FILENAME


def test_committed_demo_matches_a_fresh_render():
    """docs/demo/pgx.fhir.json is regenerated by scripts/render_fhir_demo.py.

    Skipped where docs/ is not mounted (the Windows test container); CI checks
    out the whole repository and runs it for real.
    """
    if not DEMO.exists():
        pytest.skip("docs/demo is not present in this mount")
    import render_fhir_demo

    assert DEMO.read_text(encoding="utf-8") == render_fhir_demo.render()


def test_committed_demo_is_synthetic_and_reports_no_refused_gene():
    if not DEMO.exists():
        pytest.skip("docs/demo is not present in this mount")
    bundle = json.loads(DEMO.read_text(encoding="utf-8"))
    assert bundle["meta"]["tag"][0]["code"] == "HTEST"
    reported = set().union(*(_genes(o) for o in _resources(bundle)[1:]))
    assert reported == {"ABCG2", "CYP2C19", "HLA-B"}

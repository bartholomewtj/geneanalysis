"""Export the pharmacogenomic results as an HL7 FHIR R4 Genomics Reporting bundle.

One interoperability touchpoint, written beside `pgx-card.html` as
`pgx.fhir.json`: a `collection` Bundle holding one GenomicReport
(DiagnosticReport) plus, per called gene, a Genotype Observation and a
TherapeuticImplication Observation, profiled against the HL7 Genomics
Reporting Implementation Guide pinned in `IG_PACKAGE`. It is validated with
the official HL7 FHIR Validator; `tests/test_fhir.py` holds the offline
structural checks that run in CI.

The export says no more than the PGx card does, and the card's refusals carry
over unchanged:

- **A refused gene is never a result.** A gene with `uncallable_reason`
  (CYP2D6, HLA typing, incomplete coverage) gets no Observation at all, even
  if PharmCAT printed a diplotype for it. The IG has no slot for "not tested"
  on a Genotype, and an Observation with a placeholder value is exactly the
  absent-result-read-as-normal error the card exists to prevent. Such genes
  are listed by name and reason in a `test-methodology` coded note on the
  report instead.
- **A gene with no diplotype is not a result either**, for the same reason.
- **An unaudited call is not a result.** A star-allele call whose defining
  positions were never checked against the input (`defining_positions_missing`
  is None: no PharmCAT match data, or an older `pgx.json`) may have assumed
  the reference allele at positions the chip never read, so it is withheld
  like a refused gene. Only a call audited as complete (0 missing) exports.
- **A tag SNP is a Genotype only.** The chip-tag proxies (HLA-B*57:01,
  MT-RNR1) carry their wording as a conclusion string and never produce a
  TherapeuticImplication: a negative tag is "this SNP not detected", not a
  normal phenotype, and coding it as one would read as clearance.
- **Imputed and measured never blend.** Every Observation states its origin
  in `method.text` and, when imputed, in a note.
- **The disclaimer travels with the data**, in `DiagnosticReport.conclusion`,
  a `test-disclaimer` coded note and a note on every Observation, because a
  FHIR resource is routinely read without the page it came from.

Status is `preliminary`, not `final`: nothing here was confirmed by an
accredited laboratory, and a receiving system should not file it as a final
lab result. The patient is a placeholder reference: no name, identifier or
sample id is exported. The bundle is for reading and testing interoperability,
not for filing: like the PGx card, it must not be filed in a clinical record.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import atomicio
from .config import Settings
from .models import AnalysisResult, GenotypeOrigin, PgxFinding
from .source_words import source_words

logger = logging.getLogger(__name__)

FILENAME = "pgx.fhir.json"

FHIR_VERSION = "4.0.1"
IG_VERSION = "3.0.0"  # Genomics Reporting STU3, the current published release
IG_PACKAGE = f"hl7.fhir.uv.genomics-reporting#{IG_VERSION}"

_IG = "http://hl7.org/fhir/uv/genomics-reporting"
PROFILE_REPORT = f"{_IG}/StructureDefinition/genomic-report"
PROFILE_GENOTYPE = f"{_IG}/StructureDefinition/genotype"
PROFILE_THERAPEUTIC = f"{_IG}/StructureDefinition/therapeutic-implication"
EXT_REPORT_NOTE = f"{_IG}/StructureDefinition/genomic-report-note"
EXT_ANNOTATION_CODE = f"{_IG}/StructureDefinition/annotation-code"
CS_TBD = f"{_IG}/CodeSystem/tbd-codes-cs"
CS_ANNOTATION = f"{_IG}/CodeSystem/coded-annotation-types-cs"

LOINC = "http://loinc.org"
HGNC = "http://www.genenames.org"
CS_OBS_CATEGORY = "http://terminology.hl7.org/CodeSystem/observation-category"
CS_V2_0074 = "http://terminology.hl7.org/CodeSystem/v2-0074"
CS_ACT_REASON = "http://terminology.hl7.org/CodeSystem/v3-ActReason"

LOINC_GENETIC_REPORT = "51969-4"
LOINC_GENOTYPE = "84413-4"
LOINC_GENE_STUDIED = "48018-6"
LOINC_MEDICATION_ASSESSED = "51963-7"

DISCLAIMER = (
    "This is not a medical test. {not_diagnostic} {small_fraction}, and "
    "imputed genotypes are statistical guesses, not observations. Do not use "
    "any result here to "
    "start, stop or change a medicine without confirmation by an accredited "
    "laboratory and interpretation by a clinician."
)

# HGNC identifiers for every gene PharmCAT reports, checked against the HGNC
# REST service (rest.genenames.org) when this table was written. A gene that
# is missing here still exports, with its symbol as text and no HGNC coding,
# rather than with a guessed identifier.
HGNC_IDS: dict[str, str] = {
    "ABCG2": "HGNC:74",
    "CACNA1S": "HGNC:1397",
    "CFTR": "HGNC:1884",
    "CYP2B6": "HGNC:2615",
    "CYP2C19": "HGNC:2621",
    "CYP2C9": "HGNC:2623",
    "CYP2D6": "HGNC:2625",
    "CYP3A4": "HGNC:2637",
    "CYP3A5": "HGNC:2638",
    "CYP4F2": "HGNC:2645",
    "DPYD": "HGNC:3012",
    "G6PD": "HGNC:4057",
    "HLA-A": "HGNC:4931",
    "HLA-B": "HGNC:4932",
    "IFNL3": "HGNC:18365",
    "MT-RNR1": "HGNC:7470",
    "NUDT15": "HGNC:23063",
    "RYR1": "HGNC:10483",
    "SLCO1B1": "HGNC:10959",
    "TPMT": "HGNC:12014",
    "UGT1A1": "HGNC:12530",
    "VKORC1": "HGNC:23663",
}

# CPIC phenotype terms (as PharmCAT prints them) that have an exact LOINC
# answer in the IG's extensible `genetic-therapeutic-implications-vs`. Exact
# matches only: "Likely Intermediate Metabolizer", "Indeterminate",
# "Intermediate Warfarin Sensitivity" and the like keep their CPIC wording as
# text with no coding, because the nearest LOINC answer would say something
# the call does not.
PHENOTYPE_LOINC: dict[str, tuple[str, str]] = {
    "ultrarapid metabolizer": ("LA10315-2", "Ultrarapid metabolizer"),
    "rapid metabolizer": ("LA25390-8", "Rapid metabolizer"),
    "normal metabolizer": ("LA25391-6", "Normal metabolizer"),
    "intermediate metabolizer": ("LA10317-8", "Intermediate metabolizer"),
    "poor metabolizer": ("LA9657-3", "Poor metabolizer"),
    "increased function": ("LA25392-4", "Increased function"),
    "normal function": ("LA25393-2", "Normal function"),
    "decreased function": ("LA25395-7", "Decreased function"),
    "poor function": ("LA25394-0", "Poor function"),
}

PLACEHOLDER_SUBJECT: dict[str, Any] = {
    "type": "Patient",
    "display": (
        "Placeholder patient: no identity is exported. Not a laboratory result: "
        "do not file this bundle in a clinical record."
    ),
}

OBSERVATION_CAUTION = (
    "Not a medical test: from a consumer genotyping array analysed outside an "
    "accredited laboratory. Do not file as a laboratory result, and confirm "
    "with an accredited laboratory before acting on it."
)

_ORIGIN_LABEL = {
    GenotypeOrigin.MEASURED: "Origin: measured",
    GenotypeOrigin.IMPUTED: "Origin: imputed",
    GenotypeOrigin.MIXED: "Origin: mixed (partly imputed)",
}

_SYNTHETIC_BANNER = "Synthetic demo data: not a real genome"


def hgnc_symbol(gene: str) -> str:
    """The HGNC symbol behind a report row: `HLA-B*57:01` is a row about HLA-B."""
    return gene.split("*", 1)[0].strip()


UNAUDITED_REASON = (
    "Star-allele coverage was not audited for this run, so the call may assume "
    "the reference allele at positions this input never measured."
)


def exportable(finding: PgxFinding) -> bool:
    """True when the gene carries a call the export may state as a result.

    A star-allele call must also have been audited as complete. A tag SNP is a
    single measured position and has no star-allele coverage to audit.
    """
    if finding.uncallable_reason or not finding.diplotype:
        return False
    return finding.tagged or finding.defining_positions_missing == 0


def not_reported_reason(finding: PgxFinding) -> str:
    if finding.uncallable_reason:
        return finding.uncallable_reason
    if not finding.diplotype:
        return "No diplotype was called."
    return UNAUDITED_REASON


def _seed(result: AnalysisResult) -> str:
    """A content hash that makes every UUID in the bundle deterministic.

    Same result in, byte-identical bundle out; a different result gets
    different UUIDs. The sample id is deliberately not hashed: it is often a
    name, and a hash of a short name is a lookup table away from the name.
    """
    payload = {
        "analysed_at": _instant(result.provenance.analysed_at),
        "source_kind": str(result.provenance.source_kind),
        "pgx": [
            f.model_dump(mode="json") for f in sorted(result.pgx, key=lambda f: f.gene)
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _urn(seed: str, *parts: str) -> str:
    return "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join((seed, *parts))))


def _instant(moment: datetime) -> str:
    """FHIR instant: seconds precision with a zone. Naive times are read as UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).replace(microsecond=0).isoformat()


def _coding(system: str, code: str, display: str | None = None) -> dict[str, Any]:
    coding: dict[str, Any] = {"system": system, "code": code}
    if display:
        coding["display"] = display
    return coding


def _concept(system: str, code: str, display: str | None = None) -> dict[str, Any]:
    return {"coding": [_coding(system, code, display)]}


def _categories() -> list[dict[str, Any]]:
    return [
        _concept(CS_OBS_CATEGORY, "laboratory", "Laboratory"),
        _concept(CS_V2_0074, "GE", "Genetics"),
    ]


def _narrative(*paragraphs: str) -> dict[str, Any]:
    body = "".join(f"<p>{html.escape(p, quote=False)}</p>" for p in paragraphs)
    return {
        "status": "generated",
        "div": f'<div xmlns="http://www.w3.org/1999/xhtml">{body}</div>',
    }


def _gene_studied(gene: str) -> dict[str, Any]:
    symbol = hgnc_symbol(gene)
    hgnc_id = HGNC_IDS.get(symbol)
    value: dict[str, Any] = (
        {"coding": [_coding(HGNC, hgnc_id, symbol)], "text": symbol}
        if hgnc_id
        else {"text": symbol}
    )
    return {
        "code": _concept(LOINC, LOINC_GENE_STUDIED, "Gene studied [ID]"),
        "valueCodeableConcept": value,
    }


def _conclusion_string(text: str) -> dict[str, Any]:
    return {
        "code": _concept(CS_TBD, "conclusion-string", "Conclusion Text"),
        "valueString": text,
    }


def _origin_method(finding: PgxFinding, result: AnalysisResult) -> str:
    words = source_words(result.provenance.source_kind)
    caller = "PharmCAT"
    if result.provenance.pharmcat_version:
        caller = f"PharmCAT {result.provenance.pharmcat_version}"
    if finding.tagged:
        return (
            "Measured: a single tag SNP measured directly on "
            f"{words.source_phrase} and looked up by geneanalysis; not a "
            f"{caller} star-allele call."
        )
    if finding.origin is GenotypeOrigin.IMPUTED:
        return (
            f"Imputed: called by {caller} from genotypes statistically inferred "
            "from a reference panel, not observed."
        )
    if finding.origin is GenotypeOrigin.MIXED:
        return (
            f"Mixed: called by {caller} from positions partly measured on "
            f"{words.source_phrase} and partly imputed from a reference panel."
        )
    return (
        f"Measured: called by {caller} from positions measured directly on "
        f"{words.source_phrase}."
    )


def _caution_note(finding: PgxFinding) -> dict[str, Any]:
    """The note every Observation carries, so it is never read without it."""
    label = "Origin: measured" if finding.tagged else _ORIGIN_LABEL[finding.origin]
    return {"text": f"{label}. {OBSERVATION_CAUTION}"}


def _origin_notes(finding: PgxFinding) -> list[dict[str, Any]]:
    if finding.origin is GenotypeOrigin.MEASURED:
        return []
    return [
        {
            "text": (
                "Imputed genotypes are statistical guesses, not observations. "
                "Confirm with an accredited laboratory before acting on this."
            )
        }
    ]


def _tag_notes(finding: PgxFinding) -> list[dict[str, Any]]:
    if not finding.tagged:
        return []
    text = (
        "Chip-tag proxy, not a star-allele call: one SNP stands in for the "
        "allele, and other variants in this gene were not tested."
    )
    if finding.tag_negative:
        text += " A negative tag is not clearance."
    return [{"text": text}]


def _genotype(
    finding: PgxFinding, result: AnalysisResult, urn: str, when: str
) -> dict[str, Any]:
    diplotype = finding.diplotype or ""
    symbol = hgnc_symbol(finding.gene)
    if finding.tagged:
        # A tag row is one SNP standing in for one allele, not a type of the
        # whole gene: the value says so, so a system indexing by gene does not
        # file it as that gene's genotype.
        display = f"{finding.gene} tag SNP {diplotype} (not a {symbol} type)"
    else:
        display = (
            diplotype if diplotype.startswith(finding.gene) else f"{symbol} {diplotype}"
        )
    components = [_gene_studied(finding.gene)]
    if finding.tagged and finding.phenotype:
        components.append(_conclusion_string(finding.phenotype))
    resource: dict[str, Any] = {
        "resourceType": "Observation",
        "id": urn.removeprefix("urn:uuid:"),
        "meta": {"profile": [PROFILE_GENOTYPE]},
        "text": _narrative(
            f"{finding.gene} genotype: {diplotype}.",
            _origin_method(finding, result),
        ),
        "status": "preliminary",
        "category": _categories(),
        "code": _concept(LOINC, LOINC_GENOTYPE, "Genotype display name"),
        "subject": PLACEHOLDER_SUBJECT,
        "effectiveDateTime": when,
        "issued": when,
        "valueCodeableConcept": {"text": display},
        "method": {"text": _origin_method(finding, result)},
        "component": components,
    }
    resource["note"] = [
        _caution_note(finding),
        *_origin_notes(finding),
        *_tag_notes(finding),
    ]
    return resource


def _phenotype_concept(phenotype: str) -> dict[str, Any]:
    match = PHENOTYPE_LOINC.get(phenotype.strip().casefold())
    if match is None:
        return {"text": phenotype}
    code, display = match
    return {"coding": [_coding(LOINC, code, display)], "text": phenotype}


def _therapeutic_implication(
    finding: PgxFinding,
    result: AnalysisResult,
    urn: str,
    genotype_urn: str,
    when: str,
) -> dict[str, Any]:
    phenotype = finding.phenotype or ""
    conclusion = f"{finding.gene} {finding.diplotype}: {phenotype} (CPIC term)"
    if finding.activity_score:
        conclusion += f", activity score {finding.activity_score}"
    # No gene-studied component: the TherapeuticImplication profile defines no
    # such slice (it belongs to Genotype). The gene is reached via derivedFrom
    # and named in the conclusion string.
    components: list[dict[str, Any]] = [
        {
            "code": _concept(
                CS_TBD, "therapeutic-implication", "Therapeutic Implication"
            ),
            "valueCodeableConcept": _phenotype_concept(phenotype),
        },
        _conclusion_string(conclusion + "."),
    ]
    components.extend(
        {
            "code": _concept(
                LOINC, LOINC_MEDICATION_ASSESSED, "Medication assessed [ID]"
            ),
            "valueCodeableConcept": {"text": drug},
        }
        for drug in sorted(set(finding.drugs))
    )
    resource: dict[str, Any] = {
        "resourceType": "Observation",
        "id": urn.removeprefix("urn:uuid:"),
        "meta": {"profile": [PROFILE_THERAPEUTIC]},
        "text": _narrative(f"{conclusion}.", _origin_method(finding, result)),
        "status": "preliminary",
        "category": _categories(),
        "code": _concept(CS_TBD, "therapeutic-implication", "Therapeutic Implication"),
        "subject": PLACEHOLDER_SUBJECT,
        "effectiveDateTime": when,
        "issued": when,
        "method": {"text": _origin_method(finding, result)},
        "derivedFrom": [{"reference": genotype_urn}],
        "component": components,
    }
    resource["note"] = [_caution_note(finding), *_origin_notes(finding)]
    return resource


def _coded_note(code: str, display: str, text: str) -> dict[str, Any]:
    return {
        "url": EXT_REPORT_NOTE,
        "valueAnnotation": {
            "extension": [
                {
                    "url": EXT_ANNOTATION_CODE,
                    "valueCodeableConcept": _concept(CS_ANNOTATION, code, display),
                }
            ],
            "text": text,
        },
    }


def disclaimer(result: AnalysisResult) -> str:
    words = source_words(result.provenance.source_kind)
    return DISCLAIMER.format(
        not_diagnostic=words.not_diagnostic, small_fraction=words.small_fraction
    )


def build_bundle(result: AnalysisResult) -> dict[str, Any]:
    """The Bundle as plain dicts, ready for `json.dumps`. Pure and deterministic."""
    seed = _seed(result)
    when = _instant(result.provenance.analysed_at)
    findings = sorted(result.pgx, key=lambda f: f.gene)
    reported = [f for f in findings if exportable(f)]
    withheld = [f for f in findings if not exportable(f)]
    synthetic = result.provenance.synthetic

    observations: list[dict[str, Any]] = []
    for finding in reported:
        genotype_urn = _urn(seed, "genotype", finding.gene)
        observations.append(
            {
                "fullUrl": genotype_urn,
                "resource": _genotype(finding, result, genotype_urn, when),
            }
        )
        if finding.tagged or not finding.phenotype:
            continue
        implication_urn = _urn(seed, "therapeutic-implication", finding.gene)
        observations.append(
            {
                "fullUrl": implication_urn,
                "resource": _therapeutic_implication(
                    finding, result, implication_urn, genotype_urn, when
                ),
            }
        )

    n_called = sum(1 for f in reported if not f.tagged)
    n_tagged = sum(1 for f in reported if f.tagged)
    summary = (
        f"{n_called} gene{'' if n_called == 1 else 's'} called, "
        f"{n_tagged} tag SNP{'' if n_tagged == 1 else 's'} reported, "
        f"{len(withheld)} gene{'' if len(withheld) == 1 else 's'} not reported "
        "(see the test-methodology note)."
    )
    if not reported:
        summary = (
            "No pharmacogenomic gene could be called from this input. "
            + summary
            + " An empty result list is not a normal result."
        )
    caution = disclaimer(result)
    conclusion = f"{caution} {summary}"
    if synthetic:
        conclusion = f"{_SYNTHETIC_BANNER}. {conclusion}"

    caller = "PharmCAT"
    if result.provenance.pharmcat_version:
        caller = f"PharmCAT {result.provenance.pharmcat_version}"
    words = source_words(result.provenance.source_kind)
    methodology = (
        f"Star-allele diplotypes called by {caller} from {words.source_phrase} "
        "and reported in CPIC/PharmVar nomenclature; phenotypes are CPIC terms. "
        "Each Observation states in method.text whether its genotype was "
        "measured or imputed. Dosing recommendations are not exported."
    )
    if synthetic and result.provenance.source_files:
        # Source file names are written only for synthetic input, where they
        # cannot identify anyone. The demo exemption in scripts/hooks/pre-commit
        # keys on this line.
        methodology += " Source: " + ", ".join(result.provenance.source_files) + "."

    extensions = [
        _coded_note("test-disclaimer", "Test Disclaimer", caution),
        _coded_note("test-methodology", "Test Methodology", methodology),
    ]
    if withheld:
        lines = "; ".join(f"{f.gene}: {not_reported_reason(f)}" for f in withheld)
        extensions.append(
            _coded_note(
                "test-methodology",
                "Test Methodology",
                "Not reported as results, because this input cannot support "
                f"a call (treat as untested): {lines}",
            )
        )

    report_urn = _urn(seed, "report")
    narrative = [conclusion]
    if withheld:
        narrative.append(
            "Not reported (untested): " + ", ".join(f.gene for f in withheld) + "."
        )
    report: dict[str, Any] = {
        "resourceType": "DiagnosticReport",
        "id": report_urn.removeprefix("urn:uuid:"),
        "meta": {"profile": [PROFILE_REPORT]},
        "text": _narrative(*narrative),
        "extension": extensions,
        "status": "preliminary",
        "category": [_concept(CS_V2_0074, "GE", "Genetics")],
        "code": _concept(LOINC, LOINC_GENETIC_REPORT, "Genetic analysis report"),
        "subject": PLACEHOLDER_SUBJECT,
        "effectiveDateTime": when,
        "issued": when,
        "result": [{"reference": entry["fullUrl"]} for entry in observations],
        "conclusion": conclusion,
    }
    if not report["result"]:
        del report["result"]

    bundle: dict[str, Any] = {
        "resourceType": "Bundle",
        "identifier": {"system": "urn:ietf:rfc:3986", "value": _urn(seed, "bundle")},
        "type": "collection",
        "timestamp": when,
        "entry": [{"fullUrl": report_urn, "resource": report}, *observations],
    }
    if synthetic:
        test_tag = [_coding(CS_ACT_REASON, "HTEST", "test health data")]
        bundle["meta"] = {"tag": test_tag}
        for entry in bundle["entry"]:
            entry["resource"]["meta"]["tag"] = test_tag
    return bundle


def render(result: AnalysisResult) -> str:
    """The bundle as UTF-8 JSON text with a trailing newline, LF only."""
    return json.dumps(build_bundle(result), indent=2, ensure_ascii=False) + "\n"


def write(
    result: AnalysisResult, settings: Settings, *, out_path: Path | None = None
) -> Path | None:
    """Write `pgx.fhir.json` beside the PGx card, or None when there is no PGx stage.

    Mirrors `report.write_card`: when the `pharmaco` stage did not run there is
    nothing to export, and a leftover bundle from an earlier run is removed so
    it cannot be imported next to a report whose stage did not run.
    """
    destination = out_path or (
        settings.sample_dir(result.provenance.sample_id) / FILENAME
    )
    if not result.pgx:
        logger.info("No pharmacogenomic findings; FHIR bundle not written.")
        if destination.exists():
            destination.unlink()
            logger.warning(
                "Removed leftover %s from an earlier run so it cannot be "
                "imported next to a report whose pharmacogenomics stage did "
                "not run.",
                destination,
            )
        return None
    atomicio.write_text(destination, render(result))
    logger.info("FHIR bundle written to %s", destination)
    return destination

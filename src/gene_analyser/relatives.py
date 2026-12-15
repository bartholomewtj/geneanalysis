"""Read-only family cross-checks against a second local results folder.

A second family sample is a plausibility check no database can match:
mitochondrial DNA passes unchanged from mother to child, so a homoplasmic
call present in a child and absent in the mother is an artefact; and a rare
heterozygous pathogenic call a parent also carries is far more likely real
than one seen in the child alone.

This module is **not** import-thin: it imports pysam via `lookup` and
`clinvar`. `report.py` and `results.py` must not import it. The relative's
sample id is kept off every model this module returns, so a rendered report
can never name them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import clinvar, lookup, results
from .config import Settings
from .models import (
    AnalysisResult,
    ClinicalFinding,
    FamilyCrossCheck,
    FamilyCrossChecks,
    GenotypeOrigin,
    RelativeCallCheck,
)

RELATIONS = ("mother", "father", "sibling", "child")

CallStatus = Literal["shared", "absent", "not_assayed"]

MATERNAL_ARTIFACT_REASON = (
    "absent in the maternal sample; mitochondrial DNA is inherited unchanged"
)
SHARED_LINE = "also present in {relation}; a shared call is unlikely to be a misread"
ABSENT_LINE = "not present in {relation}"
NOT_ASSAYED_LINE = "{relation}'s data does not cover this position"
BOTH_PARENTS_ABSENT_LINE = (
    "Neither parent carries this call. That makes a misread more likely than a "
    "real result, though a change that arose new in this person is also "
    "possible; only a laboratory test can tell the two apart."
)
MT_LINE_CONSISTENT = (
    "The maternal line matches: both samples sit on the same mitochondrial branch."
)
MT_LINE_MISMATCH = (
    "The maternal line does not match: the two samples sit on different "
    "mitochondrial branches. Either these two people are not mother and child, "
    "or one of the files is not who it is labelled as. Mitochondrial calls were "
    "not cross-checked because of this."
)
MT_LINE_UNCHECKED = (
    "The maternal line could not be checked: the haplogroups stage did not run "
    "for one or both samples."
)
NO_GENOTYPES_NOTE = (
    "No measured genotypes were available for the {relation}, so nothing could "
    "be cross-checked against them."
)
SEX_MISMATCH_NOTE = (
    "The sample given as the {relation} looks {found} from its X/Y probes, "
    "not {expected}. Most often that means the wrong file was supplied. Sex "
    "inference is not reliable for everyone, so it is a check on the files, "
    "not a statement about either person."
)

_EXPECTED_SEX = {"mother": "female", "father": "male"}
_MT_CONTIGS = ("MT", "M", "chrM", "chrMT")


class RelativeError(RuntimeError):
    """A relative sample cannot be used for a cross-check."""


@dataclass
class LoadedRelative:
    relation: str
    result: AnalysisResult
    genotyped: Path | None  # results/<rel>/genotyped.grch38.vcf.gz, if present


def load_relative(sample: str, relation: str, settings: Settings) -> LoadedRelative:
    """Load a second sample's results folder read-only.

    Never touches `imputed.grch38.vcf.gz`. The sample id is used only to
    locate the folder; it is not stored on the models this returns to the
    report.
    """
    relation = (relation or "").strip().casefold()
    if relation not in RELATIONS:
        raise RelativeError(
            f"Unknown relation {relation!r}. Use one of: {', '.join(RELATIONS)}."
        )
    out = settings.sample_dir(sample)
    if not out.is_dir() or not (out / "provenance.json").exists():
        raise RelativeError(
            f"No analysed sample for the {relation} at {out}. Run the "
            "pipeline for that export first."
        )
    result = results.load_result(out)
    genotyped = out / "genotyped.grch38.vcf.gz"
    return LoadedRelative(
        relation=relation,
        result=result,
        genotyped=genotyped if genotyped.exists() else None,
    )


def mt_lines_consistent(a: str | None, b: str | None) -> bool | None:
    """True when two Phylotree labels are the same branch, or one a sub-branch.

    `None` when either label is missing, so the caller can fail closed rather
    than guess. A plain `startswith` is right here because Phylotree labels
    are hierarchical strings (`H2a2a1` sits on `H2a2`).
    """
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right:
        return None
    left_n = left.casefold()
    right_n = right.casefold()
    if left_n == right_n or left_n.startswith(right_n) or right_n.startswith(left_n):
        return True
    return False


def _records_at(vcf: Path, chrom: str, pos: int):
    names = _MT_CONTIGS if results.is_mt_chrom(chrom) else (chrom,)
    for name in names:
        found = False
        for rec in lookup.fetch_at(vcf, name, pos):
            found = True
            yield rec
        if found:
            return


def _call_status(
    vcf: Path | None, chrom: str, pos: int, ref: str, alt: str
) -> CallStatus:
    """Classify the relative's genotype at one primary call.

    ALT='.' is an assayed homozygous-reference observation, not missing data.
    A record whose REF does not match is a different representation and is
    not guessed at.
    """
    if vcf is None:
        return "not_assayed"
    saw_absent = False
    for rec in _records_at(vcf, chrom, pos):
        if rec.ref != ref:
            continue
        if not rec.samples:
            continue
        gt = rec.samples[0].get("GT")
        if gt is None or all(a is None for a in gt):
            continue
        alts = rec.alts or ()
        try:
            allele_index = list(alts).index(alt) + 1
        except ValueError:
            saw_absent = True
            continue
        if allele_index in gt:
            return "shared"
        saw_absent = True
    return "absent" if saw_absent else "not_assayed"


def _call_ref(finding: ClinicalFinding) -> str:
    return finding.rsid or f"{finding.chrom}:{finding.pos}{finding.ref}>{finding.alt}"


def _status_line(status: CallStatus, relation: str) -> str:
    if status == "shared":
        return SHARED_LINE.format(relation=relation)
    if status == "absent":
        return ABSENT_LINE.format(relation=relation)
    return NOT_ASSAYED_LINE.format(relation=relation)


def _row(
    finding: ClinicalFinding, status: CallStatus, relation: str
) -> RelativeCallCheck:
    return RelativeCallCheck(
        ref=_call_ref(finding),
        gene=finding.gene,
        condition=finding.conditions[0] if finding.conditions else None,
        status=status,
        line=_status_line(status, relation),
    )


def _mt_findings(result: AnalysisResult) -> list[ClinicalFinding]:
    return [
        f
        for f in result.clinical
        if (
            f.origin is GenotypeOrigin.MEASURED
            and results.is_mt_chrom(f.chrom)
            and f.zygosity == "homoplasmic"
            and f.evidence_tier != "limited"
        )
    ]


def _het_findings(result: AnalysisResult) -> list[ClinicalFinding]:
    return [
        f
        for f in result.clinical
        if (
            f.origin is GenotypeOrigin.MEASURED
            and f.zygosity == "heterozygous"
            and f.evidence_tier != "limited"
            and clinvar.is_pathogenic(f.clinical_significance)
        )
    ]


def _haplogroup_label(result: AnalysisResult) -> str | None:
    if result.haplogroups is None:
        return None
    return result.haplogroups.mt_haplogroup


def _sex_check(relation: str, relative: AnalysisResult) -> tuple[str, str]:
    expected = _EXPECTED_SEX.get(relation)
    if expected is None:
        return "unknown", ""
    found = relative.effective_prs_sex
    if found is None:
        return "unknown", ""
    if found == expected:
        return "ok", ""
    return "mismatch", SEX_MISMATCH_NOTE.format(
        relation=relation, found=found, expected=expected
    )


def _one_check(primary: AnalysisResult, relative: LoadedRelative) -> FamilyCrossCheck:
    relation = relative.relation
    sex_status, sex_note = _sex_check(relation, relative.result)
    genotypes_available = relative.genotyped is not None
    mt_findings = _mt_findings(primary)
    het_findings = _het_findings(primary)

    mt_line_status: Literal["consistent", "mismatch", "unchecked"] = "unchecked"
    mt_line_note = ""
    if relation == "mother":
        matched = mt_lines_consistent(
            _haplogroup_label(primary), _haplogroup_label(relative.result)
        )
        if matched is None:
            mt_line_status = "unchecked"
            mt_line_note = MT_LINE_UNCHECKED
        elif matched:
            mt_line_status = "consistent"
            mt_line_note = MT_LINE_CONSISTENT
        else:
            mt_line_status = "mismatch"
            mt_line_note = MT_LINE_MISMATCH

    if not genotypes_available:
        mt_calls = (
            [_row(f, "not_assayed", relation) for f in mt_findings]
            if relation == "mother"
            else []
        )
        het_calls = [_row(f, "not_assayed", relation) for f in het_findings]
        return FamilyCrossCheck(
            relation=relation,  # type: ignore[arg-type]
            sex_status=sex_status,  # type: ignore[arg-type]
            sex_note=sex_note,
            mt_line_status=mt_line_status,
            mt_line_note=mt_line_note,
            mt_calls=mt_calls,
            het_calls=het_calls,
            genotypes_available=False,
            no_genotypes_note=NO_GENOTYPES_NOTE.format(relation=relation),
        )

    mt_calls = []
    if relation == "mother":
        for finding in mt_findings:
            status = _call_status(
                relative.genotyped, finding.chrom, finding.pos, finding.ref, finding.alt
            )
            mt_calls.append(_row(finding, status, relation))

    het_calls = []
    for finding in het_findings:
        status = _call_status(
            relative.genotyped, finding.chrom, finding.pos, finding.ref, finding.alt
        )
        het_calls.append(_row(finding, status, relation))

    return FamilyCrossCheck(
        relation=relation,  # type: ignore[arg-type]
        sex_status=sex_status,  # type: ignore[arg-type]
        sex_note=sex_note,
        mt_line_status=mt_line_status,
        mt_line_note=mt_line_note,
        mt_calls=mt_calls,
        het_calls=het_calls,
        genotypes_available=True,
    )


def cross_check(
    result: AnalysisResult, relatives: list[LoadedRelative]
) -> AnalysisResult:
    """Compare the primary sample with already-loaded relatives.

    Pure aside from the relatives' VCF reads. Returns a copy: the maternal
    artefact reason is applied here, after `results.load_result`, so it
    overwrites chunk 03's noisy-sample reason and chunk 18's frequency reason.
    A haplogroup mismatch fails closed and sets no call aside.
    """
    checks = [_one_check(result, relative) for relative in relatives]
    mother = next((c for c in checks if c.relation == "mother"), None)
    father = next((c for c in checks if c.relation == "father"), None)
    both_parents = mother is not None and father is not None

    absent_in_both_parents: list[RelativeCallCheck] = []
    if mother is not None and father is not None:
        mother_absent = {row.ref for row in mother.het_calls if row.status == "absent"}
        father_absent = {row.ref for row in father.het_calls if row.status == "absent"}
        both = mother_absent & father_absent
        seen: set[str] = set()
        for row in mother.het_calls:
            if row.ref in both and row.ref not in seen:
                seen.add(row.ref)
                absent_in_both_parents.append(
                    RelativeCallCheck(
                        ref=row.ref,
                        gene=row.gene,
                        condition=row.condition,
                        status="absent",
                        line=BOTH_PARENTS_ABSENT_LINE,
                    )
                )

    family = FamilyCrossChecks(
        checks=checks,
        both_parents=both_parents,
        absent_in_both_parents=absent_in_both_parents,
    )

    artifact_refs: set[str] = set()
    for check in checks:
        if check.relation != "mother":
            continue
        if check.mt_line_status == "mismatch":
            continue
        for row in check.mt_calls:
            if row.status == "absent":
                artifact_refs.add(row.ref)

    if artifact_refs:
        clinical = [
            (
                f.model_copy(update={"artifact_reason": MATERNAL_ARTIFACT_REASON})
                if _call_ref(f) in artifact_refs
                else f
            )
            for f in result.clinical
        ]
    else:
        clinical = result.clinical

    return result.model_copy(update={"clinical": clinical, "family": family})


__all__ = [
    "ABSENT_LINE",
    "BOTH_PARENTS_ABSENT_LINE",
    "LoadedRelative",
    "MATERNAL_ARTIFACT_REASON",
    "MT_LINE_CONSISTENT",
    "MT_LINE_MISMATCH",
    "MT_LINE_UNCHECKED",
    "NO_GENOTYPES_NOTE",
    "NOT_ASSAYED_LINE",
    "RELATIONS",
    "RelativeError",
    "SEX_MISMATCH_NOTE",
    "SHARED_LINE",
    "cross_check",
    "load_relative",
    "mt_lines_consistent",
]

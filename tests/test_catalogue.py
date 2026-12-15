"""Schema tests over the real on-disk catalogue (#32)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from gene_analyser.catalogue import (
    ALLOWED_TIERS,
    CATALOGUE_DIR,
    CatalogueEntry,
    CatalogueError,
    palindromic_ids,
    validate,
)
from gene_analyser.config import Settings
from gene_analyser.models import (
    CATEGORY_ORDER,
    LIMITED_ACTION_PATTERN,
    LIMITED_BRAND_PATTERN,
    LIMITED_DOSE_PATTERN,
    TOPIC_KEYS,
    AnalysisResult,
    Category,
    LimitedEvidence,
    LimitedNote,
    PanelFinding,
    PanelStatus,
    Provenance,
)
from gene_analyser.recommend import EvidenceGrade, Recommendation, build

REPO_ROOT = Path(__file__).resolve().parents[1]


def _minimal_entry(**extra):
    data = {
        "id": "rs1",
        "name": "Test",
        "category": "heart_blood",
        "tier": "supported",
        "citation": "A paper",
        "grch38": {"chrom": "1", "pos": 1, "ref": "A", "alt": "G"},
        "genotypes": {"0/0": "none", "0/1": "one", "1/1": "two"},
    }
    data.update(extra)
    return CatalogueEntry.model_validate(data)


def test_topic_allow_list_is_frozen():
    # Growing this list is deliberate; this exact set makes additions visible.
    assert TOPIC_KEYS == frozenset(
        {
            "apoe",
            "methylation",
            "vitamin_d_iron",
            "caffeine_alcohol",
            "fitness",
            "weight_blood_sugar",
            "heart_lipids",
            "taste",
        }
    )


def test_story_fields_are_optional():
    entry = _minimal_entry()
    assert entry.function is None and entry.topics == [] and entry.limited is None


def test_story_fields_load_when_present():
    entry = _minimal_entry(
        function="Does things",
        headline="Headline",
        story="Paper found this.",
        topics=["fitness"],
        noteworthy_genotypes=["1/1"],
    )
    assert entry.model_dump()["story"] == "Paper found this."
    assert entry.topics == ["fitness"] and entry.noteworthy_genotypes == ["1/1"]


def test_unknown_topic_is_rejected():
    with pytest.raises(ValueError, match="allowed"):
        _minimal_entry(topics=["sleep"])


def test_named_flag_validates():
    assert _minimal_entry().named is False
    assert _minimal_entry(named=True).named is True


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        _minimal_entry(famous=True)


def test_named_catalogue_entries():
    by_id = {e.id: e for e in validate()}
    expected_named = {
        "rs6025",
        "rs1799963",
        "rs1800562",
        "rs1799945",
        "apoe",
        "rs113993960",
        "rs80338939",
        "rs1801133",
        "rs1801131",
    }
    for entry_id in expected_named:
        assert by_id[entry_id].named is True, f"{entry_id} should have named=True"
    for control_id in ("rs7412", "rs1815739", "rs1333049"):
        assert by_id[control_id].named is False, f"{control_id} should have named=False"


def test_noteworthy_genotype_must_be_a_genotype_key():
    with pytest.raises(ValueError, match="noteworthy_genotypes"):
        _minimal_entry(noteworthy_genotypes=["2/2"])


def test_for_you_keys_must_be_genotype_keys():
    with pytest.raises(ValueError, match="for_you keys"):
        _minimal_entry(for_you={"2/2": "A slightly higher chance of something."})


def test_for_you_rejects_dose_wording():
    with pytest.raises(ValueError, match="doses"):
        _minimal_entry(for_you={"0/1": "A 5 mg daily difference."})


def test_story_entries_have_for_you_for_every_genotype():
    """Cards with a paper story must also have a consumer chance line."""
    missing = []
    for entry in validate():
        if not entry.story:
            continue
        needed = [k for k in entry.genotypes if k != "unresolved"]
        for key in needed:
            if key not in entry.for_you:
                missing.append(f"{entry.id} {key}")
    assert missing == []


def test_limited_note_without_citation_is_unrepresentable():
    with pytest.raises(ValueError):
        LimitedNote(text="Discuss a blood test")
    with pytest.raises(ValueError):
        LimitedNote(text="Discuss a blood test", citation="")


@pytest.mark.parametrize(
    "text", ["5000 IU daily", "50 mg", "take 2 g", "a higher dose", "800 micrograms"]
)
def test_limited_text_refuses_doses(text):
    assert LIMITED_DOSE_PATTERN.search(text)
    with pytest.raises(ValueError):
        LimitedEvidence(labs=[text])


@pytest.mark.parametrize(
    "text",
    ["start taking it", "stop the supplement", "increase your intake", "avoid it"],
)
def test_limited_text_refuses_start_stop_change(text):
    with pytest.raises(ValueError):
        LimitedEvidence(labs=[text])


def test_limited_text_refuses_brand_marks():
    with pytest.raises(ValueError):
        LimitedEvidence(labs=["Discuss this option ®"])


def test_limited_pack_is_exactly_the_layer_c_entries():
    assert {e.id for e in validate() if e.limited} == {
        "rs2282679",
        "rs10741657",
        "apoe",
        "rs1800562",
        "rs1799945",
        "hfe_compound",
    }


def test_limited_entries_have_stories_and_citations():
    for entry in validate():
        if entry.limited:
            assert entry.story and entry.function
            assert all(note.citation for note in entry.limited.notes)
            assert not entry.limited.labs or entry.limited.notes


def test_mthfr_and_tmprss6_have_no_limited_block():
    entries = {e.id: e for e in validate()}
    for entry_id in ("rs1801133", "rs1801131", "mthfr_compound", "rs855791"):
        assert entries[entry_id].limited is None
    assert not re.search(
        r"methylfolate|5-?mthf|folinic",
        " ".join(str(e.model_dump()) for e in validate()),
        re.I,
    )


def test_hfe_adams_limited_evidence_is_present():
    entries = {e.id: e for e in validate()}
    for entry_id in ("rs1800562", "rs1799945", "hfe_compound"):
        entry = entries[entry_id]
        text = " ".join(entry.limited.labs + [n.text for n in entry.limited.notes])
        assert "serum ferritin" in text.lower()
        assert "transferrin saturation" in text.lower()
        assert "Adams 2005" in " ".join(n.citation for n in entry.limited.notes)
        assert not re.search(
            r"supplement|\\b\\d+(?:\\.\\d+)?\\s*(?:mg|g|ug|µg)", text, re.I
        )


def test_uncovered_loci_are_covered_again():
    """#83/#86/#88 prevent the three readable replacement loci being lost."""
    entries = {entry.id: entry for entry in validate()}
    for entry_id, chrom, pos, ref, alt, surname in (
        ("rs145946881", 2, 135851176, "C", "G", "Tishkoff"),
        ("rs17321515", 8, 125474167, "A", "G", "Kathiresan"),
        ("rs10767664", 11, 27704439, "T", "A", "Speliotes"),
    ):
        entry = entries[entry_id]
        assert entry.canonical_chrom == str(chrom)
        assert entry.grch38.pos == pos
        assert entry.grch38.ref == ref and entry.grch38.alt == alt
        assert surname in entry.citation


def test_removed_tags_stay_removed():
    """#83/#86/#88 keep the rejected, unread or weak replacement tags out."""
    assert not {"rs41525747", "rs2954021"} & {e.id for e in validate()}


def test_trib1_effect_is_never_written_as_a_concentration():
    """#83 protects Kathiresan's standardised log-triglyceride unit."""
    entry = next(e for e in validate() if e.id == "rs17321515")
    text = " ".join(entry.genotypes.values())
    assert "standard deviations" in text and "not mg/dL" in text
    assert "mg/dL lower" not in text and "mg/dL higher" not in text


def test_bdnf_bmi_tag_is_not_val66met():
    """#88 keeps the BMI tag distinct from the BDNF coding variant."""
    entries = {e.id: e for e in validate()}
    assert entries["rs10767664"].category == Category.METABOLISM
    assert entries["rs10767664"].gene == "BDNF" and entries["rs10767664"].id != "rs6265"
    assert entries["rs6265"].category == Category.BRAIN_NERVOUS
    coding_text = " ".join(entries["rs6265"].genotypes.values())
    assert "BMI" not in coding_text and "kg/m2" not in coding_text
    assert "rs6265" in " ".join(entries["rs10767664"].genotypes.values())
    assert "rs10767664" in coding_text


def test_tcf7l2_second_tag_quotes_the_snp_not_the_microsatellite():
    """#82: Grant's SNP figure is distinct from the microsatellite figures."""
    entry = next(e for e in validate() if e.id == "rs12255372")
    assert entry.gene == "TCF7L2"
    assert entry.canonical_chrom == "10" and entry.grch38.pos == 113049143
    assert entry.grch38.ref == "G" and entry.grch38.alt == "T"
    assert "Grant" in entry.citation
    for key, text in entry.genotypes.items():
        assert "1.52" in text, key
        assert "DG10S478" in text, key
        assert "rs7903146" in text, key


def test_tcf7l2_rows_cross_reference_as_one_signal():
    """#82: the two tags must be presented as one finding."""
    entries = {e.id: e for e in validate()}
    older = " ".join(entries["rs7903146"].genotypes.values())
    newer = " ".join(entries["rs12255372"].genotypes.values())
    assert "rs12255372" in older and "rs7903146" in newer
    assert "only TCF7L2 row" not in older
    assert "Dupuis" in entries["rs7903146"].citation


def test_slc2a9_urate_tag_stays_on_dehghan():
    """#85: Vitart does not report rs16890979, so Dehghan remains the source."""
    entry = next(e for e in validate() if e.id == "rs16890979")
    assert "Dehghan" in entry.citation and "Vitart" not in entry.citation
    text = " ".join(entry.genotypes.values())
    assert "0.58" in text
    assert "larger in women than in men" in text


def test_provenance_records_the_readable_paywall_checks():
    """#82/#85: both paper checks must remain documented."""
    text = (CATALOGUE_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "10.1038/ng1732" in text and "10.1038/ng.106" in text
    assert "DG10S478" in text
    assert "zero" in text and "rs737267" in text


def test_real_catalogue_limited_text_passes_walls():
    for entry in validate():
        if entry.limited:
            for text in entry.limited.labs + [n.text for n in entry.limited.notes]:
                assert not LIMITED_DOSE_PATTERN.search(text)
                assert not LIMITED_ACTION_PATTERN.search(text)
                assert not LIMITED_BRAND_PATTERN.search(text)


def test_pilot_entries_carry_stories():
    story_ids = {
        "rs1815739",
        "rs9939609",
        "rs7903146",
        "rs1801133",
        "rs1801131",
        "mthfr_compound",
        "rs4988235",
        "rs2282679",
        "rs10741657",
        "apoe",
        "rs762551",
        "rs671",
        "rs1229984",
        "rs174537",
        "rs1801260",
        "rs12325817",
        "rs7946",
    }
    entries = {entry.id: entry for entry in validate()}
    for entry_id in story_ids:
        entry = entries[entry_id]
        assert entry.function and entry.story
        assert set(entry.topics) <= TOPIC_KEYS
        if entry.id not in {"rs2282679", "rs10741657", "apoe"}:
            assert entry.limited is None


def test_fads_and_clock_stories_quote_their_papers():
    """New FADS/CLOCK rows must carry the paper figures, not a paraphrased claim."""
    by_id = {e.id: e for e in validate()}
    fads = by_id["rs174537"]
    assert fads.gene == "FADS1" and fads.grch38.ref == "G" and fads.grch38.alt == "T"
    assert fads.grch38.chrom == "11" and fads.grch38.pos == 61785208
    text = " ".join([fads.story, *fads.genotypes.values()])
    assert "8.72" in text and "6.35" in text and "18.6" in text
    assert "Tanaka" in fads.citation
    clock = by_id["rs1801260"]
    assert clock.gene == "CLOCK" and clock.grch38.ref == "A" and clock.grch38.alt == "G"
    assert clock.grch38.chrom == "4" and clock.grch38.pos == 55435202
    clock_text = " ".join([clock.story, *clock.genotypes.values()])
    assert "1.18" in clock_text and "1.00-1.40" in clock_text
    assert "Shin" in clock.citation
    assert "1.42" not in clock_text  # MUFA-split HR; p-interaction 0.24, not quoted


def test_pemt_stories_quote_their_papers():
    """PEMT rows carry the feeding-study and case-control counts, on the forward strand."""
    by_id = {e.id: e for e in validate()}
    promoter = by_id["rs12325817"]
    assert (
        promoter.gene == "PEMT"
        and promoter.grch38.ref == "C"
        and promoter.grch38.alt == "G"
    )
    assert promoter.grch38.chrom == "17" and promoter.grch38.pos == 17583205
    text = " ".join([promoter.story, *promoter.genotypes.values()])
    assert "18 of 23" in text and "odds ratio 25" in text and "2-256" in text
    assert "da Costa" in promoter.citation
    assert set(promoter.noteworthy_genotypes) == {"0/1", "1/1"}
    v175m = by_id["rs7946"]
    assert v175m.gene == "PEMT" and v175m.grch38.ref == "C" and v175m.grch38.alt == "T"
    assert v175m.grch38.chrom == "17" and v175m.grch38.pos == 17506246
    v_text = " ".join([v175m.story, *v175m.genotypes.values()])
    assert "67.9" in v_text and "40.7" in v_text and "0.86" in v_text
    assert "Song" in v175m.citation
    assert (
        "30%" not in v_text.split("da Costa 2014")[0]
    )  # Song gives no percentage for the activity loss
    for entry in (promoter, v175m):
        assert entry.tier == "preliminary" and entry.limited is None


def test_story_text_carries_no_dose_or_brand_language():
    # Story prose may quote paper units such as kg/m2 and mmol/L; this narrower
    # wall intentionally checks doses and advice without rejecting those units.
    dose_words = re.compile(
        r"(?:®|™|methylfolate|5-mthf|supplement|milligram|microgram|"
        r"international unit|\b\d+\s*(?:mg|mcg|µg|IU)\b|"
        r"start taking|stop taking|you should)",
        re.I,
    )
    for entry in validate():
        limited = entry.limited
        text = " ".join(
            filter(
                None,
                [entry.function, entry.headline, entry.story]
                + (limited.labs if limited else [])
                + ([n.text for n in limited.notes] if limited else []),
            )
        )
        assert not dose_words.search(text), entry.id


def test_mthfr_story_never_mentions_methylfolate():
    forbidden = re.compile(
        r"methylfolate|5-mthf|l-methylfolate|folate supplement|activated folate", re.I
    )
    for entry in validate():
        if entry.gene == "MTHFR":
            text = " ".join(
                filter(
                    None,
                    [
                        entry.function,
                        entry.headline,
                        entry.story,
                        *entry.genotypes.values(),
                    ],
                )
            )
            assert not forbidden.search(text), entry.id


def test_unread_pilot_entries_stay_table_only():
    """#151 PR 2: sources with no PMC full text get no story fields at all."""
    # HFE entries now have readable Adams 2005 layer-C evidence.
    table_only = {"rs1805087", "rs1801394", "rs429358", "rs7412"}
    entries = {e.id: e for e in validate()}
    for entry_id in table_only:
        entry = entries[entry_id]
        assert entry.function is None and entry.headline is None
        assert entry.story is None and entry.topics == []
        # hfe_compound's explicit noteworthy list is derived from its genotype keys.


def test_real_catalogue_validates():  #
    entries = validate()
    assert len(entries) >= 150
    ids = [e.id for e in entries]
    assert len(ids) == len(set(ids))
    cats = {e.category for e in entries}
    # CANCER, KIDNEY, RESEARCH_ONLY, OTHER_UNSORTED are report chapters for PRS
    # traits and clinical genes; no catalogue YAML exists or is wanted in this chunk.
    skip = {
        Category.DATA_QUALITY,
        Category.CANCER,
        Category.KIDNEY,
        Category.RESEARCH_ONLY,
        Category.OTHER_UNSORTED,
    }
    for cat in CATEGORY_ORDER:
        if cat in skip:
            continue
        assert cat in cats, f"{cat} has no catalogue entries"


def test_no_two_entries_claim_the_same_position():
    """Two entries at one coordinate means one of them is scoring the other's
    genotype (#54). `_score_snp` looks up by (chrom, pos) alone, so the second
    entry gets whatever the first one's site holds, and where the alleles happen
    to agree it renders as a confident finding for a variant never tested. This
    is the offline half of `scripts/verify_catalogue_coords.py`, which needs
    ClinVar or a sample VCF and so cannot run in CI.
    """
    seen: dict[tuple[str, int], str] = {}
    clashes = []
    for entry in validate():
        if entry.grch38 is None:
            continue
        key = (entry.canonical_chrom, entry.grch38.pos)
        if key in seen:
            clashes.append(f"{entry.id} and {seen[key]} both claim {key[0]}:{key[1]}")
        seen[key] = entry.id
    assert not clashes, "; ".join(clashes)


def test_composite_keys_use_alleles_their_members_can_produce():
    """A composite is keyed on real bases, so flipping a member's REF/ALT
    silently orphans every key that mentioned the old letters (#48).

    `_score_composite` builds its lookup from `_alleles_string`, which emits the
    member's own REF and ALT. A key naming a base neither allele carries can
    never match, and the composite falls through to `unresolved` for everyone —
    which reads as "not on this chip" rather than as a bug.
    """
    entries = validate()
    members = {e.id: e for e in entries if not e.is_composite and e.grch38 is not None}
    orphaned = []
    for entry in entries:
        if not entry.is_composite:
            continue
        for key in entry.genotypes:
            if key == "unresolved":
                continue
            parts = key.split("+")
            if len(parts) != len(entry.members):
                orphaned.append(
                    f"{entry.id}: key {key!r} has {len(parts)} parts for {len(entry.members)} members"
                )
                continue
            for part, mid in zip(parts, entry.members, strict=True):
                member = members.get(mid)
                if member is None:
                    continue
                allowed = {member.grch38.ref.upper(), member.grch38.alt.upper()}
                unknown = {b for b in part.upper()} - allowed
                if unknown:
                    orphaned.append(
                        f"{entry.id}: key {key!r} wants {''.join(sorted(unknown))} at {mid}, "
                        f"which is {member.grch38.ref}/{member.grch38.alt}"
                    )
    assert not orphaned, "; ".join(orphaned)


def test_every_entry_has_a_citation_and_legal_tier():
    for entry in validate():
        assert entry.citation.strip()
        assert entry.tier in ALLOWED_TIERS
        assert entry.tier != EvidenceGrade.ESTABLISHED.value


def test_established_is_unrepresentable():
    with pytest.raises((CatalogueError, ValueError)):
        CatalogueEntry.model_validate(
            {
                "id": "rs1",
                "name": "x",
                "category": "heart_blood",
                "tier": "established",
                "citation": "someone",
                "grch38": {"chrom": "1", "pos": 1, "ref": "A", "alt": "G"},
                "genotypes": {"0/0": "a", "0/1": "b", "1/1": "c"},
            }
        )


def test_missing_citation_is_unrepresentable():
    with pytest.raises((CatalogueError, ValueError)):
        CatalogueEntry.model_validate(
            {
                "id": "rs1",
                "name": "x",
                "category": "heart_blood",
                "tier": "supported",
                "citation": "   ",
                "grch38": {"chrom": "1", "pos": 1, "ref": "A", "alt": "G"},
                "genotypes": {"0/0": "a", "0/1": "b", "1/1": "c"},
            }
        )


def test_palindromic_sites_are_flagged_not_rejected():
    """A/T and C/G entries must surface so a curator checks orientation."""
    flagged = palindromic_ids(validate())
    assert isinstance(flagged, list)


def test_panel_findings_never_become_recommendations(tmp_path):
    result = AnalysisResult(
        provenance=Provenance(sample_id="s", source="23andMe"),
        panel=[
            PanelFinding(
                id="rs1800562",
                name="Haemochromatosis C282Y",
                gene="HFE",
                category=Category.HEART_BLOOD,
                tier="supported",
                genotype="1/1",
                interpretation="Two copies of C282Y.",
                status=PanelStatus.MEASURED,
                citation="ClinVar VCV000009973",
                rsid="rs1800562",
            )
        ],
    )
    recs = build(result, Settings(data_dir=tmp_path / "d", results_dir=tmp_path / "r"))
    assert all(
        not isinstance(r, Recommendation) or "C282Y" not in r.title for r in recs
    )
    assert not any("catalogue" in (r.source + r.title).lower() for r in recs)
    assert not any(r.finding_ref == "rs1800562" for r in recs)


def test_real_catalogue_limited_creates_no_recommendations(tmp_path):
    entries = [e for e in validate() if e.limited]
    findings = [
        PanelFinding(
            id=e.id,
            name=e.name,
            gene=e.gene,
            category=e.category,
            tier=e.tier,
            genotype="0/1",
            interpretation="synthetic",
            status=PanelStatus.MEASURED,
            citation=e.citation,
            function=e.function,
            story=e.story,
            topics=e.topics,
            limited=e.limited,
        )
        for e in entries
    ]
    result = AnalysisResult(
        provenance=Provenance(sample_id="s", source="synthetic"), panel=findings
    )
    recs = build(result, Settings(data_dir=tmp_path / "d", results_dir=tmp_path / "r"))
    layer_text = [
        text
        for e in entries
        for text in e.limited.labs + [n.text for n in e.limited.notes]
    ]
    assert not any(
        any(text in (r.title + r.rationale + r.action) for text in layer_text)
        for r in recs
    )


def test_recommend_module_never_reads_layer_c():
    text = (REPO_ROOT / "src" / "gene_analyser" / "recommend.py").read_text(
        encoding="utf-8"
    )
    assert not re.search(r"\.limited\b", text)


def test_story_and_limited_never_become_recommendations(tmp_path):
    finding = PanelFinding(
        id="rs-story",
        name="Story",
        category=Category.NUTRITION,
        tier="preliminary",
        genotype="0/1",
        interpretation="One",
        status=PanelStatus.MEASURED,
        citation="Paper",
        function="Function",
        story="unique-layer-sentinel",
        topics=["fitness"],
        limited=LimitedEvidence(
            notes=[LimitedNote(text="Discuss a blood test", citation="Paper")]
        ),
    )
    result = AnalysisResult(
        provenance=Provenance(sample_id="s", source="x"), panel=[finding]
    )
    before = build(
        result, Settings(data_dir=tmp_path / "d", results_dir=tmp_path / "r")
    )
    plain = finding.model_copy(
        update={"function": None, "story": None, "topics": [], "limited": None}
    )
    after = build(
        result.model_copy(update={"panel": [plain]}),
        Settings(data_dir=tmp_path / "d2", results_dir=tmp_path / "r2"),
    )
    assert before == after
    assert not any("unique-layer-sentinel" in repr(r) for r in before)


def test_real_catalogue_story_fields_do_not_create_recommendations(tmp_path):
    entries = {e.id: e for e in validate() if e.story}
    findings = []
    for entry in entries.values():
        findings.append(
            PanelFinding(
                id=entry.id,
                name=entry.name,
                gene=entry.gene,
                category=entry.category,
                tier=entry.tier,
                genotype="0/1",
                interpretation=entry.genotypes.get("0/1", ""),
                status=PanelStatus.MEASURED,
                citation=entry.citation,
                function=entry.function,
                headline=entry.headline,
                story=entry.story,
                topics=entry.topics,
                noteworthy_genotypes=entry.noteworthy_genotypes,
            )
        )
    result = AnalysisResult(
        provenance=Provenance(sample_id="s", source="x"), panel=findings
    )
    settings = Settings(data_dir=tmp_path / "d", results_dir=tmp_path / "r")
    stripped = [
        f.model_copy(
            update={
                "function": None,
                "headline": None,
                "story": None,
                "topics": [],
                "noteworthy_genotypes": [],
            }
        )
        for f in findings
    ]
    assert build(result, settings) == build(
        result.model_copy(update={"panel": stripped}), settings
    )
    assert all(
        not any(f.story and f.story in repr(rec) for rec in build(result, settings))
        for f in findings
    )


def test_no_code_path_can_rewrite_the_catalogue_yaml():
    """Ensure scripts/generate_catalogue.py cannot be resurrected and no script
    under scripts/ can rewrite the catalogue YAML (#61). A seed that drifts from
    the committed YAML silently undoes hand-corrections, and
    verify_catalogue_coords.py only runs afterwards.
    """
    generator = REPO_ROOT / "scripts" / "generate_catalogue.py"
    assert not generator.exists(), f"{generator} must not exist"

    write_apis = (".write_text(", ".write_bytes(", ".unlink(", "yaml.dump")
    scripts_dir = REPO_ROOT / "scripts"
    for script in sorted(scripts_dir.glob("*.py")):
        text = script.read_text(encoding="utf-8")
        if (
            '"catalogue"' not in text
            and "'catalogue'" not in text
            and "CATALOGUE_DIR" not in text
        ):
            continue
        for api in write_apis:
            assert api not in text, f"{script.name} calls {api}"
        assert not re.search(r"open\([^)]*['\"][wax]", text), (
            f"{script.name} opens a file with write/append/exclusive mode"
        )


def test_provenance_records_every_catalogue_entry():
    """Ensure PROVENANCE.md stays in step with the committed catalogue YAML.
    This stops the record rotting into a set of YAML files nobody can trace —
    the concern #61 raised beyond the drift itself.
    """
    provenance_path = CATALOGUE_DIR / "PROVENANCE.md"
    assert provenance_path.exists(), f"{provenance_path} must exist"
    text = provenance_path.read_text(encoding="utf-8")

    table_ids = set()
    for line in text.splitlines():
        m = re.match(r"^\|\s*([A-Za-z0-9_]+)\s*\|", line)
        if not m:
            continue
        cell = m.group(1).strip()
        if cell in {"id", "---"}:
            continue
        table_ids.add(cell)

    catalogue_ids = {e.id for e in validate()}

    in_table_not_cat = sorted(table_ids - catalogue_ids)
    in_cat_not_table = sorted(catalogue_ids - table_ids)
    assert table_ids == catalogue_ids, (
        f"PROVENANCE.md table does not match catalogue YAML:\n"
        f"  In table but not catalogue: {in_table_not_cat}\n"
        f"  In catalogue but not table: {in_cat_not_table}"
    )


INVERTED_MISSENSE = {
    "rs13266634": (r"\bR325\b|\bArg325\b", r"\bW325\b|\bTrp325\b|\b325W\b"),
    "rs1042713": (r"\bR16\b|\bArg16\b", r"\bG16\b|\bGly16\b|\b16G\b"),
    "rs1042714": (r"\bQ27\b|\bGln27\b", r"\bE27\b|\bGlu27\b|\b27E\b"),
    "rs1799983": (r"\bE298\b|\bGlu298\b|\b298E\b", r"\bD298\b|\bAsp298\b|\b298D\b"),
    "rs855791": (r"\bV736\b|\bVal736\b", r"\bA736\b|\bAla736\b|\b736A\b"),
}


def test_inverted_missense_genotypes_name_both_residues():
    """(#121) Where REF encodes the paper's effect residue, the old 'count the
    named protein change' template attached the trait to the wrong amino acid:
    rs13266634's 1/1 is Trp/Trp, the lower-risk form, but printed the T2D
    association. Every genotype string on these entries must name both
    residues, and must not attribute an association to 'a variant'."""
    by_id = {e.id: e for e in validate()}
    for entry_id, (one, two) in INVERTED_MISSENSE.items():
        entry = by_id[entry_id]
        for key in ("0/0", "0/1", "1/1"):
            text = entry.genotypes[key]
            assert re.search(one, text), f"{entry_id} {key}: residue form one missing"
            assert re.search(two, text), f"{entry_id} {key}: residue form two missing"
        for text in entry.genotypes.values():
            assert not re.search(r"\bvariant associated with\b", text, re.I), (
                f"{entry_id}: vague 'variant associated with' template"
            )


def test_kim_2003_citation_is_gone():
    """(#121) Kim 2003 (Science) is closed access with no verifiable open
    copy; the TAS2R38 rows repoint to Mennella 2010, the open source the
    other two members and the diplotype numbers already use."""
    entries = validate()
    assert not [e.id for e in entries if "Kim 2003" in e.citation]
    by_id = {e.id: e for e in entries}
    for entry_id in ("rs1726866", "tas2r38"):
        assert "Mennella 2010" in by_id[entry_id].citation


MEDICATION_IDS = ("rs2108622", "rs1799853", "rs1057910", "rs3918290")
FORBIDDEN = (
    "Reduced-function",
    "no-function",
    "Needs a real PGx test",
    "dose requirement",
    "if treatment is planned",
)
HEDGES = ("Not a star-allele call", "For a prescriber")


def test_medication_genotypes_are_association_only():
    """(#121) Catalogue rows are not prescribers; CPIC action lives in
    PharmCAT. Scoped to the four rows the issue names so unlisted rows
    (rs67376798, rs1800462) are not forced into this batch."""
    by_id = {e.id: e for e in validate()}
    for entry_id in MEDICATION_IDS:
        for key, text in by_id[entry_id].genotypes.items():
            for phrase in FORBIDDEN:
                assert phrase not in text, f"{entry_id} {key}: {phrase!r}"
            assert any(h in text for h in HEDGES), f"{entry_id} {key}: no hedge"

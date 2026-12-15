"""Tests for the curated Australian preventive screening guidelines (issue #47).

The risk is a curated data file drifting into advice the rest of the codebase
refuses to give, or into a URL that breaks the report's no-external-requests
guarantee. The tests below assert the schema validator enforces these rules at
load time, and verify the shipped `au_screening.yaml` entries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gene_analyser import catalogue
from gene_analyser.guidelines import (
    GRADES,
    LISTS_DIR,
    GuidelineEntry,
    GuidelineListError,
    applies,
    load_au_screening,
    sex_specific_programs,
)


class TestShippedGuidelines:
    """Validate the shipped au_screening.yaml against domain constraints."""

    def test_shipped_file_loads_and_validates(self):
        """The curated YAML must load cleanly without schema errors."""
        curated = load_au_screening()
        assert curated.citation.strip()
        assert curated.url.strip()
        assert curated.notes.strip()
        assert len(curated.entries) >= 5
        assert curated.entry_count == len(curated.entries)

    def test_every_shipped_entry_has_practice_grade(self):
        """A guideline entry must be established or supported, never a genetic grade."""
        curated = load_au_screening()
        for entry in curated.entries:
            assert entry.grade in GRADES
            assert entry.grade in ("established", "supported")
            assert entry.grade not in ("preliminary", "curiosity", "insufficient")

    def test_no_shipped_prose_contains_scheme_urls(self):
        """Rendered reports forbid external URL schemes; the data file must not carry them."""
        curated = load_au_screening()
        for entry in curated.entries:
            for text in (entry.action, entry.rationale, entry.citation, *entry.caveats):
                assert "http://" not in text, f"{entry.id}: http:// found in prose"
                assert "https://" not in text, f"{entry.id}: https:// found in prose"

    def test_no_shipped_entry_contains_dosage(self):
        """Recommendations must not prescribe doses (e.g. '500mg')."""
        curated = load_au_screening()
        for entry in curated.entries:
            assert not any(
                w in entry.action.lower() for w in ("500mg", "100mg", " daily dose")
            )
            assert not any(
                w in entry.rationale.lower() for w in ("500mg", "100mg", " daily dose")
            )

    def test_no_lung_cancer_screening_in_shipped_list(self):
        """Lung screening turns on smoking pack-years not in profile.json; we do not invent it."""
        curated = load_au_screening()
        assert not any("lung" in entry.id.lower() for entry in curated.entries)
        assert not any("lung" in entry.title.lower() for entry in curated.entries)

    def test_every_shipped_action_uses_ask_gp_wording(self):
        """Every shipped guideline action must use the standard GP wording."""
        curated = load_au_screening()
        for entry in curated.entries:
            assert entry.action == "Ask your GP whether this program applies to you."

    def test_no_command_verbs_in_shipped_actions(self):
        """No command verbs or instructions should appear in shipped guideline actions."""
        curated = load_au_screening()
        for entry in curated.entries:
            action_lower = entry.action.lower()
            for phrase in (
                "do the free test",
                "book a",
                "complete the",
                "have a cervical",
                "ask your gp for",
            ):
                assert phrase not in action_lower, (
                    f"{entry.id}: contains command phrase {phrase!r}"
                )


class TestPackagingTrap:
    """Curated YAML must not land in catalogue/ where it would break catalogue validation."""

    def test_lists_dir_is_not_catalogue_dir(self):
        assert LISTS_DIR != catalogue.CATALOGUE_DIR

    def test_au_screening_is_not_in_catalogue(self):
        assert not list(catalogue.CATALOGUE_DIR.glob("au_screening.yaml"))


class TestSchemaValidation:
    """Schema rejects invalid fields, missing keys, or rule violations."""

    def _write_yaml(self, directory: Path, content: str) -> None:
        (directory / "au_screening.yaml").write_text(content, encoding="utf-8")

    def test_rejects_wrong_entry_count(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 2
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "entry_count 2 does not match 1 entries" in str(excinfo.value)

    def test_rejects_duplicate_id(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 2
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
  - id: item-one
    program: Program 2
    title: Title 2
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "duplicate id in list" in str(excinfo.value)

    def test_rejects_age_min_greater_than_age_max(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 75
    age_max: 50
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "age_min 75 > age_max 50" in str(excinfo.value)

    def test_rejects_unknown_sex(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: unknown
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "invalid sex 'unknown'" in str(excinfo.value)

    def test_rejects_preliminary_grade(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: preliminary
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "invalid grade 'preliminary'" in str(excinfo.value)

    def test_rejects_empty_caveats(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: source.gov.au
    caveats: []
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "caveats cannot be empty" in str(excinfo.value)

    def test_rejects_scheme_url_in_citation(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Talk to your GP.
    rationale: Because of your age.
    citation: https://health.gov.au/screening
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "citation contains URL scheme" in str(excinfo.value)

    def test_rejects_dosage_in_action(self, tmp_path: Path):
        self._write_yaml(
            tmp_path,
            """
name: test
version: v1
citation: source.gov.au
url: https://source.gov.au
notes: test notes
entry_count: 1
entries:
  - id: item-one
    program: Program 1
    title: Title 1
    interval: every 2 years
    age_min: 50
    age_max: 70
    sex: any
    grade: established
    action: Take 500mg daily.
    rationale: Because of your age.
    citation: source.gov.au
    caveats:
      - Assume no symptoms.
""",
        )
        with pytest.raises(GuidelineListError) as excinfo:
            load_au_screening(tmp_path)
        assert "action contains dosage" in str(excinfo.value)


class TestAppliesMatcher:
    """Test boundary age matching and sex filtering in applies()."""

    def _sample_entry(self, age_min=45, age_max=74, sex="any") -> GuidelineEntry:
        return GuidelineEntry(
            id="test-entry",
            program="Test Program",
            title="Test Title",
            interval="every 2 years",
            age_min=age_min,
            age_max=age_max,
            sex=sex,
            grade="established",
            action="Talk to your GP.",
            rationale="Because of your age.",
            citation="test.gov.au",
            caveats=["Assume no symptoms."],
        )

    def test_age_boundary_inclusive(self):
        entry = self._sample_entry(age_min=45, age_max=74, sex="any")
        assert applies(entry, 45, None) is True
        assert applies(entry, 74, None) is True
        assert applies(entry, 44, None) is False
        assert applies(entry, 75, None) is False

    def test_sex_any_matches_all_sex_values(self):
        entry = self._sample_entry(sex="any")
        assert applies(entry, 50, None) is True
        assert applies(entry, 50, "female") is True
        assert applies(entry, 50, "male") is True
        assert applies(entry, 50, "intersex") is True
        assert applies(entry, 50, "undisclosed") is True

    def test_sex_female_matches_female_only(self):
        entry = self._sample_entry(sex="female")
        assert applies(entry, 50, "female") is True
        assert applies(entry, 50, "male") is False
        assert applies(entry, 50, None) is False
        assert applies(entry, 50, "intersex") is False
        assert applies(entry, 50, "undisclosed") is False

    def test_sex_male_matches_male_only(self):
        entry = self._sample_entry(sex="male")
        assert applies(entry, 50, "male") is True
        assert applies(entry, 50, "female") is False
        assert applies(entry, 50, None) is False
        assert applies(entry, 50, "intersex") is False
        assert applies(entry, 50, "undisclosed") is False

    def test_sex_specific_programs_names_entries(self):
        programs = sex_specific_programs()
        assert "BreastScreen Australia" in programs
        assert "National Cervical Screening Program" in programs
        assert "National Bowel Cancer Screening Program" not in programs

"""Tests for medication-name matching (issue #44).

Synthetic medication strings and drug lists only -- nothing here reads a real
profile.
"""

from __future__ import annotations

from gene_analyser import medications


class TestMatch:
    def test_case_insensitive(self):
        out = medications.match(["WARFARIN"], ["warfarin"])
        assert out == [medications.DrugMatch(medication="WARFARIN", drug="warfarin")]

    def test_dose_and_form_suffix(self):
        out = medications.match(["escitalopram 10mg tablet"], ["escitalopram"])
        assert len(out) == 1
        assert out[0].drug == "escitalopram"

    def test_salt_suffix(self):
        out = medications.match(["amitriptyline hydrochloride"], ["amitriptyline"])
        assert len(out) == 1

    def test_salt_that_is_part_of_the_name_is_not_destroyed(self):
        """'sodium valproate' must resolve to 'valproic acid', not to the
        empty string once the 'sodium' salt token is stripped."""
        out = medications.match(["sodium valproate"], ["valproic acid"])
        assert len(out) == 1
        assert out[0].drug == "valproic acid"

    def test_combination_product(self):
        out = medications.match(
            ["sulfamethoxazole + trimethoprim"], ["sulfamethoxazole"]
        )
        assert len(out) == 1
        assert out[0].medication == "sulfamethoxazole + trimethoprim"
        assert out[0].drug == "sulfamethoxazole"

    def test_au_synonym_rifampicin(self):
        out = medications.match(["rifampicin"], ["rifampin"])
        assert len(out) == 1

    def test_au_synonym_sulphamethoxazole(self):
        out = medications.match(["sulphamethoxazole"], ["sulfamethoxazole"])
        assert len(out) == 1

    def test_au_synonym_tioguanine(self):
        out = medications.match(["tioguanine"], ["thioguanine"])
        assert len(out) == 1

    def test_au_synonym_dexamfetamine(self):
        out = medications.match(["dexamfetamine"], ["amphetamine"])
        assert len(out) == 1

    def test_no_false_positive_similar_drug_names(self):
        out = medications.match(["nortriptyline"], ["amitriptyline"])
        assert out == []
        matched_drugs = {m.drug for m in out}
        assert "amitriptyline" not in matched_drugs

    def test_no_false_positive_unrelated_drug(self):
        cpic_drugs = [
            "clopidogrel",
            "warfarin",
            "simvastatin",
            "codeine",
            "azathioprine",
        ]
        out = medications.match(["metformin"], cpic_drugs)
        assert out == []
        matched_drugs = {m.drug for m in out}
        assert not (matched_drugs & set(cpic_drugs))

    def test_multi_word_drug_name_matches_whole(self):
        out = medications.match(
            ["peginterferon alfa-2b"], ["peginterferon alfa-2b"]
        )
        assert len(out) == 1

    def test_brand_name_is_not_matched(self):
        """Documented behaviour, not a gap: brand names are deliberately not
        mapped, so a brand-only entry lands in `unmatched()`."""
        drugs = ["paracetamol", "acetaminophen"]
        out = medications.match(["Panadol"], drugs)
        assert out == []
        assert medications.unmatched(["Panadol"], drugs) == ["Panadol"]


class TestUnmatched:
    def test_preserves_order_and_omits_matched(self):
        meds = ["warfarin", "metformin", "clopidogrel"]
        drugs = ["warfarin", "clopidogrel"]
        assert medications.unmatched(meds, drugs) == ["metformin"]

    def test_all_unmatched_when_nothing_matches(self):
        meds = ["metformin", "panadol"]
        assert medications.unmatched(meds, ["warfarin"]) == meds

    def test_empty_when_everything_matches(self):
        meds = ["warfarin", "clopidogrel"]
        assert medications.unmatched(meds, meds) == []


class TestDisplayAu:
    def test_glyburide_displays_glibenclamide(self):
        res = medications.display_au("glyburide")
        assert "glibenclamide" in res
        assert res == "glibenclamide (glyburide)"

    def test_acetaminophen_displays_paracetamol(self):
        res = medications.display_au("acetaminophen")
        assert "paracetamol" in res
        assert res == "paracetamol (acetaminophen)"

    def test_combination_displays_paracetamol(self):
        res = medications.display_au("acetaminophen / caffeine / dihydrocodeine")
        assert "paracetamol (acetaminophen)" in res
        assert res == "paracetamol (acetaminophen) / caffeine / dihydrocodeine"

    def test_unmapped_returns_itself(self):
        assert medications.display_au("warfarin") == "warfarin"

    def test_display_extras_are_not_in_au_synonyms(self):
        assert "paracetamol" not in medications.AU_SYNONYMS
        assert "acetaminophen" not in medications.AU_SYNONYMS
        assert "adrenaline" not in medications.AU_SYNONYMS
        assert "epinephrine" not in medications.AU_SYNONYMS
        assert "meclozine" not in medications.AU_SYNONYMS
        assert "meclizine" not in medications.AU_SYNONYMS

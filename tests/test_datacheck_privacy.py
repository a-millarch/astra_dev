"""Privacy safeguards of the profile writer (``astra.datacheck.privacy``).

A profile leaves the secure environment, so these tests guard the rules it
must obey: no identifiers, no free text, no count over fewer than
``min_cell`` patients.
"""

import json

import pandas as pd
import pytest

from astra.datacheck import privacy
from astra.datacheck import synthetic as syn


def _walk(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _walk(value, f"{path}[{i}]")
    else:
        yield path, node


class TestVocabCounts:
    def test_small_cells_are_pooled(self):
        values = pd.Series(["A"] * 50 + ["B"] * 20 + ["rare1"] * 3 + ["rare2"] * 4)
        pids = pd.Series(range(len(values)))
        out = privacy.vocab_counts(values, pids, min_cell=5)
        assert set(out["values"]) == {"A", "B"}
        assert out["other"] == {"rows": 7, "patients": 7, "n_values": 2}

    def test_pool_itself_is_never_a_small_cell(self):
        """If the pooled rest has fewer than min_cell patients, the smallest
        exported value joins it — otherwise it could be found by subtraction."""
        values = pd.Series(["A"] * 50 + ["B"] * 6 + ["rare"] * 2)
        out = privacy.vocab_counts(values, pd.Series(range(len(values))), min_cell=5)
        assert set(out["values"]) == {"A"}
        assert out["other"]["patients"] == 8

    def test_counts_distinct_patients(self):
        values = pd.Series(["A"] * 40 + ["B"] * 40 + ["C"] * 4)
        pids = pd.Series([1, 2] * 20 + list(range(100, 140)) + [200, 201, 202, 203])
        out = privacy.vocab_counts(values, pids, min_cell=5)      # A: 40 rows, two patients
        assert "A" not in out["values"] and "B" in out["values"]
        assert out["other"] == {"rows": 44, "patients": 6, "n_values": 2}

    def test_identifier_like_labels_are_not_exported(self):
        hexid = "a3f9" * 16
        values = pd.Series([hexid] * 30 + ["0101701234"] * 30 + ["Puls"] * 30)
        out = privacy.vocab_counts(values, pd.Series(range(90)), min_cell=5)
        assert set(out["values"]) == {"Puls"}
        assert out["other"]["n_values"] == 2

    def test_kept_values_survive_top_n(self):
        values = pd.Series([f"v{i}" for i in range(20) for _ in range(10 + i)] + ["keep"] * 6)
        out = privacy.vocab_counts(values, pd.Series(range(len(values))), min_cell=5,
                                   top_n=3, keep={"keep"})
        assert "keep" in out["values"] and len(out["values"]) == 4


class TestSmallHelpers:
    def test_safe_pair(self):
        assert privacy.safe_pair(3, 100, 5) == {"k": None, "n": 100}
        assert privacy.safe_pair(0, 100, 5) == {"k": 0, "n": 100}
        assert privacy.safe_pair(98, 100, 5) == {"k": 98, "n": 100}
        assert privacy.safe_pair(2, 3, 5) == {"k": None, "n": None}

    def test_mask_shape_removes_content(self):
        assert privacy.mask_shape("120/80 (2)") == "999/99 (9)"
        assert privacy.mask_shape("ikke målt") == "aaaa aaaa"

    def test_exception_description_has_no_message(self):
        try:
            float("170 cm")                       # message would embed the value
        except ValueError as exc:
            described = privacy.describe_exception(exc)
        assert described["exc_type"] == "ValueError"
        assert "170" not in json.dumps(described)


class TestWriteProfile:
    def test_refuses_small_cohort(self, tmp_path):
        profile = {"meta": {"config": {"min_cohort": 20}}, "cohort": {"n": 7}}
        with pytest.raises(privacy.PrivacyError, match="fewer than 20"):
            privacy.write_profile(profile, tmp_path / "p.json", identifiers=[])
        assert not (tmp_path / "p.json").exists()

    def test_fails_closed_when_an_identifier_is_present(self, tmp_path):
        ident = "9f8e7d6c5b4a" * 5
        profile = {"meta": {"config": {"min_cohort": 1}}, "cohort": {"n": 50},
                   "tables": {"X": {"vocab": {ident[:20]: 12}}}}
        with pytest.raises(privacy.PrivacyError, match="identifier"):
            privacy.write_profile(profile, tmp_path / "p.json", identifiers=[ident])
        assert not (tmp_path / "p.json").exists()


class TestFullProfileIsClean:
    @pytest.fixture(scope="class")
    def profile_and_inputs(self, dc_profile):
        tables = syn.make_raw_tables(120, 30, seed=5, days=90, with_notes=True)
        return dc_profile(tables, "privacy")

    def test_no_identifier_and_no_note_text(self, profile_and_inputs, tmp_path):
        profile, inputs = profile_and_inputs
        path = privacy.write_profile(profile, tmp_path / "p.json", inputs.base["CPR_hash"])
        text = path.read_text(encoding="utf-8")
        assert privacy.find_identifiers(text, inputs.base["CPR_hash"]) == 0
        assert "Traumemodtagelse" not in text            # free text of Notater.Note
        assert profile["tables"]["Notater"]["present"]

    def test_no_patient_count_below_min_cell(self, profile_and_inputs):
        profile, _ = profile_and_inputs
        k = profile["meta"]["config"]["min_cell"]
        checked = 0
        for path, value in _walk(profile):
            leaf = path.rsplit("/", 1)[-1]
            if leaf in ("patients", "n_patients", "k") and value is not None:
                assert value == 0 or value >= k, f"{path} = {value}"
                checked += 1
        assert checked > 100

    def test_no_histogram_cell_below_min_cell(self, profile_and_inputs):
        profile, _ = profile_and_inputs
        k = profile["meta"]["config"]["min_cell"]

        def summaries(node):
            if isinstance(node, dict):
                if "cells" in node and "kind" in node:
                    yield node
                for value in node.values():
                    yield from summaries(value)
        found = list(summaries(profile))
        assert len(found) > 50
        for s in found:
            assert all(cell[2] >= k for cell in s["cells"])

    def test_dates_are_months_only(self, profile_and_inputs):
        profile, _ = profile_and_inputs
        text = privacy.serialise(profile)
        import re
        days = [d for d in re.findall(r"20\d\d-\d\d-\d\d", text) if d != profile["meta"]["created"]]
        assert days == []

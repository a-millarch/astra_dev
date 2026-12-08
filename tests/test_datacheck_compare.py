"""Comparison of two profiles (``astra.datacheck.compare``).

Two questions: does the comparison stay quiet when candidate and reference
come from the same population (no false alarms), and does each kind of
curation difference a realtime feed could introduce produce its finding
without lighting up unrelated tables?
"""

import copy

import numpy as np
import pandas as pd
import pytest

from astra.datacheck import synthetic as syn
from astra.datacheck.compare import (
    DEFAULT_THRESHOLDS, compare_profiles, get_thresholds, summarise,
)
from astra.datacheck.report import write_report


def _flagged(findings, **conditions):
    sel = findings[findings["flag"].isin(["severe", "warning"])]
    for col, text in conditions.items():
        sel = sel[sel[col].astype(str).str.contains(text, regex=False)]
    return sel


def _severe(findings, **conditions):
    return _flagged(findings[findings["flag"] == "severe"], **conditions)


@pytest.fixture(scope="module")
def compare_to_reference(dc_reference, dc_profile):
    def run(tables, label="candidate", **kwargs):
        profile, _ = dc_profile(tables, label, **kwargs)
        return compare_profiles(dc_reference, profile)
    return run


class TestNoFalseAlarms:
    @pytest.mark.parametrize("n,n_other,seed,days", [
        (300, 60, 12, 180),
        (200, 300, 14, 120),       # many non-trauma patients in the feed
        (500, 10, 15, 300),
    ])
    def test_same_population_raises_nothing(self, compare_to_reference, n, n_other, seed, days):
        findings = compare_to_reference(syn.make_raw_tables(n, n_other, seed=seed, days=days))
        flagged = _flagged(findings)
        assert flagged.empty, flagged[["flag", "section", "table", "item", "metric"]].to_string()

    def test_findings_have_the_documented_columns(self, compare_to_reference, dc_candidate_tables):
        findings = compare_to_reference(dc_candidate_tables)
        assert list(findings.columns[:9]) == ["flag", "section", "table", "item", "metric",
                                              "reference", "candidate", "difference", "note"]
        assert set(summarise(findings)) == {"severe", "warning", "inconclusive", "insufficient",
                                            "within_range", "info", "ok"}


class TestDetection:
    def test_renamed_parameter(self, compare_to_reference, dc_candidate_tables):
        tables = syn.rename_value(dc_candidate_tables, "VitaleVaerdier", "Vital_parametre", "Puls", "Pulse")
        f = compare_to_reference(tables)
        assert not _severe(f, section="vocabulary", item="Puls -> HR").empty
        assert not _severe(f, section="features", table="VitaleVaerdier", item="HR").empty
        rename = _flagged(f, metric="possible rename")
        assert list(rename["candidate"]) == ["Pulse"]
        assert _flagged(f, table="Labsvar").empty and _flagged(f, table="Medicin").empty

    def test_unit_change(self, compare_to_reference, dc_candidate_tables):
        tables = syn.rescale_values(dc_candidate_tables, "Labsvar", "BestOrd", "HÆMOGLOBIN;B",
                                    "Resultatværdi", 1.611)
        f = compare_to_reference(tables)
        hb = _severe(f, section="features", item="HEMOGLOBIN")
        assert not hb.empty
        assert hb["note"].str.contains("haemoglobin mmol/L -> g/dL").any()
        assert _flagged(f, section="features", item="LACTATE").empty
        assert _flagged(f, table="VitaleVaerdier").empty

    def test_missing_table(self, compare_to_reference, dc_candidate_tables):
        f = compare_to_reference(syn.drop_table(dc_candidate_tables, "EWS"))
        table = _severe(f, section="tables", table="EWS")
        assert len(table) == 1 and "EWS score channel empty" in table["note"].iloc[0]
        assert not _severe(f, section="features", item="EWS_SCORE").empty
        assert _flagged(f, table="Labsvar").empty

    def test_date_only_timestamps(self, compare_to_reference, dc_candidate_tables):
        tables = syn.date_only_timestamps(dc_candidate_tables, "Labsvar", "Prøvetagningstidspunkt")
        f = compare_to_reference(tables)
        assert not _severe(f, section="schema", table="Labsvar", metric="midnight").empty
        assert _flagged(f, table="VitaleVaerdier").empty

    def test_value_column_delivered_as_numbers(self, compare_to_reference, dc_candidate_tables):
        """filter_labs applies .str to Resultatværdi: numeric dtype crashes the pipeline."""
        f = compare_to_reference(syn.numeric_values(dc_candidate_tables, "Labsvar", "Resultatværdi"))
        crash = _severe(f, section="features", table="Labsvar", item="as delivered")
        assert len(crash) == 1
        assert "AttributeError" in crash["note"].iloc[0] and "filter_labs" in crash["note"].iloc[0]
        # after text normalisation the values themselves are unchanged
        assert _flagged(f, section="features", table="Labsvar", metric="psi").empty

    def test_clock_shift(self, compare_to_reference, dc_candidate_tables):
        """All timestamps two hours late, as with UTC vs local time: relative
        times are unchanged, only the hour-of-day pattern reveals it."""
        f = compare_to_reference(syn.shift_timestamps(dc_candidate_tables, 2))
        shift = _severe(f, metric="hour-of-day shift")
        assert len(shift) >= 2 and set(shift["candidate"]) == {2}
        assert _flagged(f, section="features").empty

    def test_sparser_measurements(self, compare_to_reference, dc_candidate_tables):
        f = compare_to_reference(syn.thin_table(dc_candidate_tables, "VitaleVaerdier", 0.3))
        assert not _severe(f, section="coverage", table="VitaleVaerdier", item="rows per patient").empty
        # values did not change: first value per patient stays quiet, and
        # per-patient medians are at most a warning that points at density
        vitals = f[(f["section"] == "features") & (f["table"] == "VitaleVaerdier") & (f["metric"] == "psi")]
        assert vitals[vitals["item"].str.contains("first value")]["flag"].isin(["ok", "inconclusive"]).all()
        medians = vitals[vitals["item"].str.contains("per-patient median")]
        assert not (medians["flag"] == "severe").any()
        assert medians[medians["flag"] == "warning"]["note"].str.contains("measurement density").all()
        assert _flagged(f, table="Labsvar").empty

    def test_ongoing_admissions_are_kept_and_reported(self, compare_to_reference, dc_candidate_tables):
        f = compare_to_reference(syn.open_stays(dc_candidate_tables, 0.3, seed=1), as_of="2030-12-31")
        n = f[(f["section"] == "cohort") & (f["item"] == "admissions")]
        assert n["candidate"].iloc[0] == 300
        open_rows = f[(f["section"] == "cohort") & (f["item"] == "funnel: open_last_patients")]
        assert open_rows["candidate"].iloc[0] > 0
        assert _flagged(f, section="features", metric="psi").empty

    def test_feed_without_procedure_table(self, dc_reference, dc_profile):
        """Procedurer is not a model input: its absence is recorded, and the
        only flag is that the cohort was built by another rule."""
        tables = syn.drop_table(syn.make_raw_tables(300, 0, seed=12, days=180), "Procedurer")
        profile, _ = dc_profile(tables, "no_procedures", period="2030-01:2030-12")
        f = compare_profiles(dc_reference, profile)
        table = f[(f["section"] == "tables") & (f["table"] == "Procedurer")]
        assert list(table["flag"]) == ["info"]
        flagged = _flagged(f)
        assert list(flagged["item"]) == ["cohort definition"], flagged[["flag", "section", "item"]].to_string()
        assert "first admission" in flagged["note"].iloc[0]

    def test_thinned_candidate_is_insufficient_not_flagged(self, dc_reference, dc_profile):
        """With very few candidate patients nothing can be concluded."""
        profile, _ = dc_profile(syn.make_raw_tables(25, 5, seed=21, days=60), "tiny")
        f = compare_profiles(dc_reference, profile)
        assert _flagged(f, metric="psi").empty
        assert (f["flag"] == "insufficient").sum() > 20


class TestDifferentPeriods:
    def test_non_overlapping_periods_are_stated_not_flagged(self, dc_reference, dc_profile, tmp_path):
        tables = syn.make_raw_tables(300, 60, seed=12, start="2033-02-01", days=180)
        candidate, _ = dc_profile(tables, "later")
        f = compare_profiles(dc_reference, candidate)
        gap = f[f["item"] == "time between the two periods"]
        assert len(gap) == 1 and gap["flag"].iloc[0] == "info" and gap["difference"].iloc[0] >= 12
        assert _flagged(f).empty, _flagged(f)[["flag", "section", "table", "item", "metric"]].to_string()
        text = write_report(f, dc_reference, candidate, tmp_path / "out", plots=False)["report"].read_text(
            encoding="utf-8")
        assert "do not overlap" in text

    def test_overlapping_periods_add_no_row(self, compare_to_reference, dc_candidate_tables):
        f = compare_to_reference(dc_candidate_tables)
        assert f[f["item"] == "time between the two periods"].empty

    def test_partial_edge_months_do_not_lower_the_monthly_rate(self, dc_reference):
        short = copy.deepcopy(dc_reference)
        full = float(np.mean(list(dc_reference["cohort"]["per_month"].values())[1:-1]))
        short["cohort"]["per_month"] = {"2030-01": 6, "2030-02": round(full), "2030-03": round(full),
                                        "2030-04": 7}
        f = compare_profiles(dc_reference, short)
        row = f[(f["section"] == "cohort") & (f["item"] == "admissions per month")]
        assert row["flag"].iloc[0] == "ok" and row["difference"].iloc[0] == pytest.approx(1.0, abs=0.05)


class TestContextAndThresholds:
    def test_context_profile_downgrades_differences_within_its_range(self, dc_reference, dc_profile,
                                                                      dc_candidate_tables):
        tables = syn.rescale_values(dc_candidate_tables, "Labsvar", "BestOrd", "HÆMOGLOBIN;B",
                                    "Resultatværdi", 1.611)
        candidate, _ = dc_profile(tables, "shifted")
        plain = compare_profiles(dc_reference, candidate)
        with_context = compare_profiles(dc_reference, candidate, context=[candidate])
        assert "context_max" in with_context.columns
        n_before = len(plain[plain["flag"].isin(["severe", "warning"]) & plain["difference"].notna()])
        assert n_before > 0
        assert (with_context["flag"] == "within_range").sum() == n_before

    def test_latest_context_profile_is_shown_beside_the_candidate(self, dc_reference, dc_profile,
                                                                  dc_candidate_tables):
        """With periods years apart, the latest historic year shows whether a
        difference was already there when the reference data ended."""
        candidate, _ = dc_profile(dc_candidate_tables, "cand")
        older, _ = dc_profile(syn.make_raw_tables(200, 0, seed=31, start="2029-01-01", days=120), "ctx_2029")
        newer_tables = syn.rename_value(syn.make_raw_tables(200, 0, seed=32, start="2031-08-01", days=120),
                                        "VitaleVaerdier", "Vital_parametre", "Puls", "Pulse")
        newer, _ = dc_profile(newer_tables, "ctx_2031")
        f = compare_profiles(dc_reference, candidate, context=[newer, older])
        described = f[f["item"] == "context profiles"]
        assert described["candidate"].iloc[0] == 2 and "ctx_2031" in described["note"].iloc[0]
        puls = f[(f["section"] == "vocabulary") & f["item"].str.contains("Puls -> HR", regex=False)
                 & (f["metric"] == "patient share")]
        assert puls["candidate"].iloc[0] > 0.9 and puls["context_latest"].iloc[0] == 0.0

    def test_unknown_threshold_is_rejected(self):
        with pytest.raises(ValueError, match="psi_sever"):
            get_thresholds({"psi_sever": 0.3})
        assert get_thresholds({"psi_severe": 0.5})["psi_severe"] == 0.5
        assert get_thresholds()["psi_warn"] == DEFAULT_THRESHOLDS["psi_warn"]

    def test_stricter_threshold_changes_the_flag(self, dc_reference, dc_profile, dc_candidate_tables):
        tables = syn.thin_table(dc_candidate_tables, "Medicin", 0.75)
        candidate, _ = dc_profile(tables, "thin_med")
        loose = compare_profiles(dc_reference, candidate, thresholds={"coverage_warn": 0.9, "coverage_severe": 0.95,
                                                                      "share_ratio_warn": 0.01, "share_ratio_severe": 0.005})
        strict = compare_profiles(dc_reference, candidate, thresholds={"coverage_warn": 0.02, "coverage_severe": 0.05})
        assert len(_flagged(strict, section="features", table="Medicin")) > \
            len(_flagged(loose, section="features", table="Medicin"))

    def test_unsupported_schema_version_is_rejected(self, dc_reference):
        with pytest.raises(ValueError, match="schema_version"):
            compare_profiles(dc_reference, dict(dc_reference, schema_version=99))


class TestReport:
    def test_report_files(self, dc_reference, dc_profile, dc_candidate_tables, tmp_path):
        tables = syn.rescale_values(dc_candidate_tables, "Labsvar", "BestOrd", "HÆMOGLOBIN;B",
                                    "Resultatværdi", 1.611)
        candidate, _ = dc_profile(tables, "cand")
        findings = compare_profiles(dc_reference, candidate)
        paths = write_report(findings, dc_reference, candidate, tmp_path / "out")
        csv = pd.read_csv(paths["findings"])
        assert len(csv) == len(findings) and "summary_path" not in csv.columns
        text = paths["report"].read_text(encoding="utf-8")
        assert "## Severe" in text and "HEMOGLOBIN" in text and "## Cohort" in text
        pngs = list((tmp_path / "out" / "plots").glob("*.png"))
        assert pngs and all(p.with_suffix(".csv").exists() for p in pngs)   # numbers beside every plot

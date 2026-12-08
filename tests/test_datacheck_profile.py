"""Profiling and loaders (``astra.datacheck.profile``, ``.loaders``).

Covers the pieces that only run inside the secure environments: value-format
classification, the historic loader (interim pickles), the Spark collector
(with a pandas-backed stand-in) and the import weight that decides whether
the code can run in Databricks at all.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from astra.datacheck import synthetic as syn
from astra.datacheck.contract import TABLES, consumed_feature, load_metadata
from astra.datacheck.loaders import (
    build_realtime_inputs, collect_spark_tables, load_historic, sources_from_mapping,
)
from astra.datacheck.profile import classify_values, profile_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestClassifyValues:
    def test_formats_and_parsed_numbers(self):
        text = pd.Series(["120", "36.8", "3,1", "120/80", "<0.5", "> 20", "97 (0)",
                          "121/78 (1)", "", None, "ikke målt", "-2.1"])
        cls, num = classify_values(text)
        assert list(cls) == ["numeric", "numeric", "decimal_comma", "sys_dia", "cmp_prefix",
                             "cmp_prefix", "paren_score", "paren_score", "empty", "empty",
                             "other", "numeric"]
        assert list(num[:8]) == [120.0, 36.8, 3.1, 120.0, 0.5, 20.0, 97.0, 121.0]
        assert num[8:11].isna().all() and num.iloc[11] == -2.1


class TestConsumedFeature:
    def test_mappings_and_config_drops(self, dc_cfg):
        f = lambda t, c, v: consumed_feature(t, c, v, dc_cfg)
        assert f("VitaleVaerdier", "Vital_parametre", "Puls") == "HR"
        assert f("VitaleVaerdier", "Vital_parametre", "BT") == "SBP"
        assert f("VitaleVaerdier", "Vital_parametre", "ART mean inv BT") is None     # MAP is dropped
        assert f("VitaleVaerdier", "Vital_parametre", "Kernetemperatur") is None
        assert f("Labsvar", "BestOrd", "LAKTAT;P(AB)") == "LACTATE"
        assert f("Labsvar", "BestOrd", "KREATININ;P") is None
        assert f("ITAOversigtsrapport", "ITAOversigt_Måling", "GLASGOW COMA SCORE") == "GCS"
        assert f("ITAOversigtsrapport", "ITAOversigt_Måling", "SAPS 3 SCORE") is None
        assert f("EWS", "EWS_Måling", "BT (score)") == "SBP"
        assert f("Medicin", "Handling", "Ordineret") is None
        assert f("Medicin", "ATC", "J01CR05") == "composite"
        assert f("ADTHaendelser", "Afsnit", "RH INTENSIV 4131") == "ICU"
        assert f("Procedurer", "ProcedureCode", "BWST1F") == "trauma_call"


class TestProfile:
    def test_structure(self, dc_reference):
        p = dc_reference
        assert set(p) == {"schema_version", "meta", "cohort", "tables", "features", "derived", "problems"}
        assert p["problems"] == [] and p["cohort"]["n"] == 900
        assert set(p["tables"]) == set(TABLES)
        assert p["tables"]["Notater"] == {"present": False}
        vit = p["tables"]["VitaleVaerdier"]
        assert set(vit) >= {"schema", "coverage", "vocab", "values"}
        assert vit["vocab"]["Vital_parametre"]["values"]["Puls"]["feature"] == "HR"
        assert vit["values"]["BT"]["formats"]["sys_dia"] == 1.0
        hr = p["features"]["VitaleVaerdier"]["features"]["HR"]
        assert hr["named_rows"] == hr["out_rows"] == hr["numeric_rows"]
        assert "DBP" not in p["features"]["VitaleVaerdier"]["features"]            # dropped by config
        assert p["features"]["Medicin"]["kind"] == "categorical"

    def test_coverage_windows_come_from_bin_intervals(self, dc_reference, dc_cfg):
        windows = dc_reference["tables"]["VitaleVaerdier"]["coverage"]["by_window"]
        assert [w["upto"] for w in windows] == [k for k in dc_cfg["bin_intervals"]
                                                if dc_cfg["bin_intervals"][k] in dc_cfg["bin_freq_include"]]
        at_risk = [w["n"] for w in windows]
        assert at_risk == sorted(at_risk, reverse=True) and at_risk[0] == 900

    def test_horizon_must_be_a_bin_boundary(self, dc_cfg):
        inputs = build_realtime_inputs(syn.make_raw_tables(30, 0, seed=1), dc_cfg,
                                       metadata=syn.SYNTHETIC_METADATA)
        bad = dict(dc_cfg, data_comparison={"primary_horizon": "5h"})
        with pytest.raises(ValueError, match="primary_horizon"):
            profile_dataset(inputs, bad, "x")

    def test_missing_contract_column_is_reported_not_fatal(self, dc_profile):
        tables = syn.make_raw_tables(60, 0, seed=2)
        tables["Medicin"] = tables["Medicin"].drop(columns=["Handling"])
        profile, _ = dc_profile(tables, "nocol")
        assert profile["tables"]["Medicin"]["schema"]["missing_cols"] == ["Handling"]
        assert profile["features"]["Medicin"]["as_delivered"]["status"] == "error"
        assert profile["tables"]["Labsvar"]["present"] and "features" in profile["features"]["Labsvar"]


class TestRealtimePeriod:
    def test_earlier_admissions_stay_out_but_history_is_kept(self, dc_cfg):
        """A feed with its patients' past data also holds their earlier trauma
        admissions; `period` keeps the cohort to the months under test."""
        tables = syn.make_raw_tables(200, 20, seed=13, start="2028-01-01", days=700)
        everything = build_realtime_inputs(tables, dc_cfg, metadata=syn.SYNTHETIC_METADATA)
        recent = build_realtime_inputs(tables, dc_cfg, metadata=syn.SYNTHETIC_METADATA,
                                       period="2029-07:2029-12")
        assert len(everything.base) == 200 and "outside_period" not in everything.funnel
        assert 0 < len(recent.base) < 200
        assert recent.funnel["in_period"] == len(recent.base)
        assert recent.funnel["outside_period"] == 200 - len(recent.base)
        assert (pd.to_datetime(recent.base["start"]) >= "2029-07-01").all()
        assert set(recent.table("Labsvar")["PID"]) <= set(recent.base["PID"])
        # diagnoses from before the period are still available for the comorbidity input
        diag = recent.full_table("Diagnoser")
        assert set(diag["CPR_hash"]) <= set(recent.base["CPR_hash"]) and len(diag) > 0
        profile = profile_dataset(recent, dc_cfg, "recent")
        assert profile["meta"]["period_months"][0] >= "2029-07"
        assert profile["cohort"]["funnel"]["in_period"] == len(recent.base)

    def test_small_funnel_counts_are_suppressed(self, dc_cfg):
        inputs = build_realtime_inputs(syn.make_raw_tables(60, 0, seed=14), dc_cfg,
                                       metadata=syn.SYNTHETIC_METADATA)
        inputs.funnel["outside_period"] = 3
        profile = profile_dataset(inputs, dc_cfg, "x")
        assert profile["cohort"]["funnel"]["outside_period"] is None
        assert profile["cohort"]["funnel"]["matched"] == 60


class TestHistoricLoader:
    def test_reads_interim_layout(self, dc_cfg, tmp_path, monkeypatch):
        """load_historic consumes what `make data` leaves behind: base_df and
        one windowed pickle per raw table."""
        tables = syn.make_raw_tables(80, 20, seed=9, with_notes=True)
        rt = build_realtime_inputs(tables, dc_cfg, metadata=syn.SYNTHETIC_METADATA)
        monkeypatch.chdir(tmp_path)
        os.makedirs("data/interim/concepts")
        os.makedirs("data/raw")
        os.makedirs("data/external")
        base = rt.base.assign(TRAUMATEXT=[i % 4 != 0 for i in range(len(rt.base))])
        base.to_pickle("data/interim/base_df.pkl")
        for name, df in rt.windowed.items():
            if name != "PatientInfo":
                df.to_pickle(f"data/interim/concepts/{name}.pkl")
        tables["Diagnoser"].to_csv("data/raw/Diagnoser.csv", index=False)
        tables["PatientInfo"].to_csv("data/raw/PatientInfo.csv")
        pd.DataFrame({"PID": rt.base["PID"].head(30), "TIMESTAMP": rt.base["start"].head(30),
                      "FEATURE": "ISS_notes", "VALUE": 17.0}).to_pickle("data/interim/concepts/ISS_notes.pkl")
        pd.DataFrame([{"filename": k, "dt_colname": v["dt_col"], "ts_offset": v["offset"]}
                      for k, v in syn.SYNTHETIC_METADATA.items()]).to_csv("data/external/metadata.csv", index=False)
        cfg = dict(dc_cfg, base_df_path="data/interim/base_df.pkl", population_file_path=None)

        matched = load_historic(cfg, cohort_level="matched")
        included = load_historic(cfg, cohort_level="included")
        assert matched.side == "historic" and len(matched.base) == 80
        assert len(included.base) == 60 and included.funnel["included"] == 60     # traumatext rule
        assert callable(matched.windowed["VitaleVaerdier"])                       # loaded lazily

        profile = profile_dataset(matched, cfg, "hist")
        assert profile["problems"] == [] and profile["cohort"]["n"] == 80
        assert profile["derived"]["ISS_notes"]["patients_any"] == {"k": 30, "n": 80}
        assert profile["cohort"]["preexisting_diagnosis"]["k"] > 0
        assert profile["tables"]["PatientInfo"]["present"]

        january = load_historic(cfg, period="2030-01:2030-01")
        assert 0 < len(january.base) < 80
        assert (pd.to_datetime(january.base["start"]).dt.strftime("%Y-%m") == "2030-01").all()

    def test_missing_metadata_is_explained(self, dc_cfg, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="not tracked in git"):
            load_metadata("data/external/no_such_metadata.csv")

    def test_metadata_is_found_in_the_repository_when_cwd_is_elsewhere(self, tmp_path, monkeypatch):
        """A notebook next to the cloned repository has another working directory."""
        import astra.datacheck.contract as contract
        repo = tmp_path / "repo"
        (repo / "data" / "external").mkdir(parents=True)
        pd.DataFrame([{"filename": "Labsvar", "dt_colname": "Prøvetagningstidspunkt", "ts_offset": 0}]
                     ).to_csv(repo / "data" / "external" / "metadata.csv", index=False)
        monkeypatch.setattr(contract, "_REPO_ROOT", repo)
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path / "elsewhere")
        assert load_metadata() == {"Labsvar": {"dt_col": "Prøvetagningstidspunkt", "offset": 0}}

    def test_repository_folder_named_astra_gives_a_clear_error(self, tmp_path):
        """A clone named `astra` beside the notebook: `import astra` finds the
        repository folder first, and `astra.data` would be its data folder."""
        (tmp_path / "astra" / "data" / "external").mkdir(parents=True)     # the "clone": no __init__.py
        script = tmp_path / "check.py"
        script.write_text(textwrap.dedent("""
            import importlib.util
            import astra
            assert astra.__file__ is None                      # the folder, not the package
            pkg = {pkg!r}
            spec = importlib.util.spec_from_file_location(
                "astra.datacheck", pkg + "/__init__.py", submodule_search_locations=[pkg])
            try:
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            except ImportError as exc:
                print("GUARD", exc)
        """).format(pkg=str(REPO_ROOT / "astra" / "datacheck")), encoding="utf-8")
        out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": ""})
        assert "GUARD" in out.stdout and "sys.path.insert" in out.stdout, out.stdout + out.stderr[-600:]


class FakeSparkFrame:
    """Pandas-backed stand-in exposing the DataFrame methods the collector uses."""
    collected = 0

    def __init__(self, df):
        self.df = df

    def filter(self, condition):
        column, value = [part.strip() for part in condition.split("=")]
        return FakeSparkFrame(self.df[self.df[column] == value.strip("'")])

    def select(self, *columns):
        return FakeSparkFrame(self.df[list(columns)])

    def distinct(self):
        return FakeSparkFrame(self.df.drop_duplicates())

    def join(self, other, on, how):
        assert how == "left_semi"
        return FakeSparkFrame(self.df[self.df[on].isin(set(other.df[on]))])

    def toPandas(self):
        FakeSparkFrame.collected += len(self.df)
        return self.df.reset_index(drop=True)


class TestSparkCollector:
    def test_only_trauma_patients_are_collected(self, dc_cfg):
        tables = syn.make_raw_tables(50, 200, seed=10)
        sources = {name: f"catalog.schema.{name.lower()}" for name in tables}
        by_delivery_name = {v: tables[k] for k, v in sources.items()}
        FakeSparkFrame.collected = 0
        collected = collect_spark_tables(lambda t: FakeSparkFrame(by_delivery_name[t]), sources)

        proc = tables["Procedurer"]
        trauma = set(proc.loc[proc.ProcedureCode == "BWST1F", "CPR_hash"])
        assert set(collected) == set(tables)
        for name, df in collected.items():
            assert set(df["CPR_hash"]) <= trauma, name
        assert FakeSparkFrame.collected < 0.5 * sum(len(t) for t in tables.values())

        inputs = build_realtime_inputs(collected, dc_cfg, metadata=syn.SYNTHETIC_METADATA)
        assert len(inputs.base) == 50

    def test_feed_without_procedure_table(self, dc_cfg):
        """Cohort decided upstream: every row is collected, or the rows of a
        given patient list; the profile is then built on first admissions."""
        tables = syn.drop_table(syn.make_raw_tables(50, 0, seed=10), "Procedurer")
        sources = {name: f"catalog.schema.{name.lower()}" for name in tables}
        by_delivery_name = {v: tables[k] for k, v in sources.items()}
        load = lambda t: FakeSparkFrame(by_delivery_name[t])

        collected = collect_spark_tables(load, sources)
        assert all(len(collected[name]) == len(tables[name]) for name in tables)

        # a plain list of ASTRA names: the loader is called with each name
        by_name = collect_spark_tables(lambda t: FakeSparkFrame(tables[t]), list(tables))
        assert set(by_name) == set(tables) and len(by_name["Labsvar"]) == len(tables["Labsvar"])

        some = FakeSparkFrame(tables["PatientInfo"][["CPR_hash"]].head(10))
        subset = collect_spark_tables(load, sources, patients=some)
        assert subset["ADTHaendelser"]["CPR_hash"].nunique() == 10

        inputs = build_realtime_inputs(collected, dc_cfg, metadata=syn.SYNTHETIC_METADATA,
                                       period="2030-01:2030-12")
        assert inputs.cohort_level == "first_admission" and len(inputs.base) == 50
        profile = profile_dataset(inputs, dc_cfg, "no_procedures")
        assert profile["problems"] == [] and profile["tables"]["Procedurer"] == {"present": False}
        assert profile["cohort"]["funnel"]["seed"] == "first admission in period"

    def test_sources_from_the_mapping_table(self):
        """The feed's field mapping already says which delivery table is which."""
        mapping = pd.DataFrame(
            [("rt_vitals", "pt", "CPR_hash"), ("rt_vitals", "ts", "Registreringstidspunkt"),
             ("rt_vitals", "name", "Vital_parametre"), ("rt_vitals", "val", "Værdi"),
             ("rt_ews", "pt", "CPR_hash"), ("rt_ews", "ts", "Målingstidspunkt"),
             ("rt_ews", "name", "EWS_Måling"), ("rt_ews", "val", "Værdi"),
             ("rt_icu", "pt", "CPR_hash"), ("rt_icu", "ts", "Målingstidspunkt"),
             ("rt_icu", "name", "ITAOversigt_Måling"), ("rt_icu", "val", "Værdi"),
             ("cat.sch.rt_adt", "pt", "CPR_hash"), ("cat.sch.rt_adt", "in", "flyt_ind"),
             ("cat.sch.rt_adt", "out", "Flyt_ud"), ("rt_other", "pt", "CPR_hash"),
             ("rt_lab_a", "name", "BestOrd"), ("rt_lab_b", "name", "BestOrd")],
            columns=["delivery_table", "delivery_field", "astra_field"])
        assert sources_from_mapping(mapping, schema="cat.sch") == {
            "VitaleVaerdier": "cat.sch.rt_vitals", "EWS": "cat.sch.rt_ews",
            "ITAOversigtsrapport": "cat.sch.rt_icu", "ADTHaendelser": "cat.sch.rt_adt"}
        assert sources_from_mapping(FakeSparkFrame(mapping))["EWS"] == "rt_ews"

    def test_sources_are_validated(self):
        with pytest.raises(ValueError, match="ADTHaendelser"):
            collect_spark_tables(lambda t: None, {"Labsvar": "x"})
        with pytest.raises(ValueError, match="Vitals"):
            collect_spark_tables(lambda t: None, {"Procedurer": "p", "Vitals": "v"})


class TestEnvironment:
    def _run(self, code):
        return subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)

    def test_profile_side_imports_no_torch_or_azureml(self):
        """The profiler must run in Databricks, where neither is installed."""
        out = self._run(
            "import sys, astra.datacheck.profile, astra.datacheck.loaders\n"
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('torch.', 'azureml'))]\n"
            "assert not bad, bad[:5]")
        assert out.returncode == 0, out.stderr[-600:]

    def test_compare_side_needs_only_numpy_and_pandas(self):
        """compare/report must run on a machine without the ASTRA config or data."""
        out = self._run(
            "import sys, astra.datacheck.compare, astra.datacheck.report, astra.datacheck.privacy\n"
            "bad = [m for m in sys.modules if m in ('astra.utils', 'sklearn', 'yaml', 'torch')]\n"
            "assert not bad, bad")
        assert out.returncode == 0, out.stderr[-600:]

    def test_synthetic_metadata_matches_the_real_file(self):
        path = REPO_ROOT / "data" / "external" / "metadata.csv"
        if not path.is_file():
            pytest.skip("data/external/metadata.csv is not tracked in git and not present here")
        real = load_metadata(str(path))
        for name, entry in syn.SYNTHETIC_METADATA.items():
            assert real[name] == entry, name

    def test_bin_boundaries_helper(self, dc_cfg):
        from astra.evaluation.utils import get_bin_boundaries_minutes
        assert get_bin_boundaries_minutes(
            {"bin_intervals": {"6h": "10min", "24h": "1h", "14D": "12h", "end": "30D"},
             "bin_freq_include": ["10min", "1h"]}) == [360, 1440]
        assert get_bin_boundaries_minutes() == sorted(get_bin_boundaries_minutes())

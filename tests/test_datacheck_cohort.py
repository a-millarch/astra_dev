"""Cohort building and filter isolation (``astra.datacheck.cohort``).

The realtime side re-derives the trauma cohort with the batch functions.
These tests pin the two behaviours of the existing code that would silently
distort a comparison (open admissions, filter side effects) and check that
the realtime path selects the same admissions as the real batch
``create_base_df``.
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest

import astra.data.build_patient_info as bpi
from astra.datacheck import cohort as co
from astra.datacheck import synthetic as syn


def _adt(rows):
    return pd.DataFrame(rows, columns=["CPR_hash", "ADT_haendelse", "Flyt_ind", "Flyt_ud", "Afsnit"])


class TestPrepareAdt:
    def test_last_open_row_takes_as_of(self):
        """Regression: without the fill, the trajectory silently ends at the
        last *closed* row (2 h instead of an ongoing stay)."""
        adt = _adt([
            ("p1", "Indlæggelse", "2030-01-01 10:00:00", "2030-01-01 12:00:00", "RH TRAUMECENTER"),
            ("p1", "Flyt Ind", "2030-01-01 12:00:00", None, "RH INTENSIV 4131"),
        ])
        unfilled = bpi.build_trajectories(adt.assign(
            Flyt_ind=pd.to_datetime(adt.Flyt_ind), Flyt_ud=pd.to_datetime(adt.Flyt_ud)))
        assert unfilled["end"].iloc[0] == pd.Timestamp("2030-01-01 12:00:00")   # the hazard

        prepared, stats = co.prepare_adt(adt, as_of="2030-01-05 00:00:00")
        assert stats["open_last_patients"] == 1 and stats["open_interior_rows"] == 0
        assert bpi.build_trajectories(prepared)["end"].iloc[0] == pd.Timestamp("2030-01-05")

    def test_single_open_row_keeps_the_patient(self):
        adt = _adt([("p1", "Indlæggelse", "2030-01-01 10:00:00", None, "RH TRAUMECENTER")])
        prepared, _ = co.prepare_adt(adt, as_of="2030-01-02 10:00:00")
        traj = bpi.build_trajectories(prepared)
        assert len(traj) == 1 and traj["end"].notna().all()

    def test_interior_open_row_takes_next_start_not_as_of(self):
        """Filling an interior row with as_of would merge a later, separate
        admission into the first trajectory."""
        adt = _adt([
            ("p1", "Indlæggelse", "2030-01-01 10:00:00", None, "RH TRAUMECENTER"),
            ("p1", "Flyt Ind", "2030-01-01 12:00:00", "2030-01-02 12:00:00", "RH INTENSIV 4131"),
            ("p1", "Indlæggelse", "2030-03-01 08:00:00", "2030-03-02 08:00:00", "HGH AKUTMODTAGELSE"),
        ])
        prepared, stats = co.prepare_adt(adt, as_of="2030-06-01")
        assert stats["open_interior_rows"] == 1 and stats["open_last_patients"] == 0
        traj = bpi.build_trajectories(prepared)
        assert len(traj) == 2
        assert traj["end"].max() == pd.Timestamp("2030-03-02 08:00:00")

    def test_input_is_not_modified(self):
        adt = _adt([("p1", "Indlæggelse", "2030-01-01 10:00:00", None, "RH TRAUMECENTER")])
        before = adt.copy()
        co.prepare_adt(adt, as_of="2030-01-02")
        pd.testing.assert_frame_equal(adt, before)


class TestRealtimeBase:
    def test_only_trauma_calls_enter_the_cohort(self, dc_cfg):
        tables = syn.make_raw_tables(80, 40, seed=3)
        base, funnel = co.build_realtime_base(tables, dc_cfg)
        proc = tables["Procedurer"]
        trauma = set(proc.loc[proc.ProcedureCode == "BWST1F", "CPR_hash"])
        assert set(base["CPR_hash"]) == trauma and len(base) == 80
        assert funnel["trauma_calls"] == 80 and funnel["matched"] == 80
        assert {"PID", "start", "end", "AGE", "SEX", "FIRST_HOSPITAL", "HEIGHT", "WEIGHT"} <= set(base.columns)

    def test_open_stays_do_not_lose_patients(self, dc_cfg):
        tables = syn.open_stays(syn.make_raw_tables(80, 0, seed=3), share=0.3, seed=1)
        base, funnel = co.build_realtime_base(tables, dc_cfg, as_of="2030-12-31")
        assert len(base) == 80
        assert funnel["open_last_patients"] > 0
        # deceased patients' ends are shortened by the mortality mask and fall before as_of
        assert 0 < funnel["censored"] <= funnel["open_last_patients"]

    def test_missing_required_table_is_explained(self, dc_cfg):
        tables = syn.drop_table(syn.make_raw_tables(30, 0, seed=3), "Procedurer")
        with pytest.raises(ValueError, match="Procedurer"):
            co.build_realtime_base(tables, dc_cfg)

    def test_receptions_replace_the_procedure_table(self, dc_cfg):
        """A feed without Procedurer: the trauma receptions are given directly."""
        tables = syn.make_raw_tables(80, 40, seed=3)
        expected, _ = co.build_realtime_base(tables, dc_cfg)
        receptions = co.trauma_calls(tables["Procedurer"])
        base, funnel = co.build_realtime_base(syn.drop_table(tables, "Procedurer"), dc_cfg,
                                              receptions=receptions)
        assert funnel["seed"] == co.SEED_RECEPTIONS and funnel["trauma_calls"] == 80
        cols = ["CPR_hash", "start", "end", "AGE", "FIRST_HOSPITAL"]
        pd.testing.assert_frame_equal(base[cols], expected[cols])
        with pytest.raises(ValueError, match="ServiceDate"):
            co.build_realtime_base(tables, dc_cfg, receptions=receptions.rename(columns={"ServiceDate": "t"}))

    def test_first_admission_in_period_without_any_seed(self, dc_cfg):
        """Neither Procedurer nor receptions: each patient's first admission
        starting in the period, for a feed that holds trauma patients only."""
        full = syn.make_raw_tables(80, 0, seed=3)
        expected, _ = co.build_realtime_base(full, dc_cfg)
        tables = syn.drop_table(full, "Procedurer")
        adt = tables["ADTHaendelser"]
        patient = adt["CPR_hash"].iloc[0]
        past = pd.DataFrame([{"CPR_hash": patient, "ADT_haendelse": "Indlæggelse",
                              "Flyt_ind": "2025-03-01 10:00:00", "Flyt_ud": "2025-03-03 10:00:00",
                              "Afsnit": "HGH AKUTMODTAGELSE"}])
        tables["ADTHaendelser"] = pd.concat([past, adt], ignore_index=True)     # past data of the patient

        base, funnel = co.build_realtime_base(tables, dc_cfg, period="2030-01:2030-12")
        assert funnel["seed"] == co.SEED_FIRST_ADMISSION and "trauma_calls" not in funnel
        assert funnel["feed_patients"] == 80 and len(base) == 80
        b = base.set_index("CPR_hash").sort_index()
        e = expected.set_index("CPR_hash").sort_index()
        pd.testing.assert_series_equal(b["start"], e["start"])
        pd.testing.assert_series_equal(b["end"], e["end"])

    def test_matches_batch_create_base_df(self, dc_cfg, tmp_path, monkeypatch):
        """Central assumption: the realtime path selects the same admissions,
        with the same windows and statics, as the batch pipeline."""
        tables = syn.make_raw_tables(60, 20, seed=4)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data" / "raw").mkdir(parents=True)
        for name in ("ADTHaendelser", "PatientInfo", "VitaleVaerdier", "Procedurer"):
            tables[name].to_csv(f"data/raw/{name}.csv")                     # with index, as collectors do
        seed = co.trauma_calls(tables["Procedurer"])
        seed.to_csv("data/raw/population.csv")

        noop = lambda *a, **k: None
        monkeypatch.setattr(bpi, "population_filter_parquet", noop)
        monkeypatch.setitem(sys.modules, "astra.data.collectors",
                            types.SimpleNamespace(population_filter_parquet=noop))
        monkeypatch.setattr(bpi, "add_elixhauser", lambda base, **k: base.assign(ASMT_ELIX=0.0))
        batch_cfg = dict(dc_cfg, single_patient_mode=False,
                         population_file_path="data/raw/population.csv")
        batch = bpi.create_base_df(batch_cfg, result_path=str(tmp_path / "base_df.pkl"))

        realtime, _ = co.build_realtime_base(tables, dc_cfg)
        b = batch.set_index("CPR_hash").sort_index()
        r = realtime.set_index("CPR_hash").sort_index()
        assert list(b.index) == list(r.index) and len(b) == 60
        pd.testing.assert_series_equal(b["start"], r["start"])
        pd.testing.assert_series_equal(b["end"], r["end"])
        for col in ("SEX", "FIRST_HOSPITAL", "type_visitation"):
            assert (b[col] == r[col]).all(), col
        assert (b["AGE"].astype(float) == r["AGE"]).all()
        for col in ("HEIGHT", "WEIGHT"):
            np.testing.assert_allclose(b[col].to_numpy(float), r[col].to_numpy(float), equal_nan=True)
        known = r["deceased_30d"].notna()
        assert (b.loc[known, "deceased_30d"] == r.loc[known, "deceased_30d"]).all()


class TestWindowing:
    def test_rows_outside_the_admission_are_dropped(self, dc_cfg):
        tables = syn.make_raw_tables(40, 10, seed=6)
        base, _ = co.build_realtime_base(tables, dc_cfg)
        late = tables["Labsvar"].iloc[[0]].assign(**{"Prøvetagningstidspunkt": "2035-01-01 00:00:00"})
        late["CPR_hash"] = base["CPR_hash"].iloc[0]
        tables["Labsvar"] = pd.concat([tables["Labsvar"], late], ignore_index=True)
        windowed, unwindowed, pre = co.window_tables(base, tables, syn.SYNTHETIC_METADATA)
        labs = windowed["Labsvar"]
        assert "PID" in labs.columns and labs["Prøvetagningstidspunkt"].max() < pd.Timestamp("2031-01-01")
        assert set(labs["PID"]) <= set(base["PID"])
        assert unwindowed == set()
        assert pre["Labsvar"]["ts_unparseable"] == 0.0

    def test_unparseable_timestamps_are_measured_before_windowing(self, dc_cfg):
        tables = syn.make_raw_tables(40, 0, seed=6)
        base, _ = co.build_realtime_base(tables, dc_cfg)
        labs = tables["Labsvar"].copy()
        labs.loc[labs.index[:len(labs) // 4], "Prøvetagningstidspunkt"] = "not a date"
        tables["Labsvar"] = labs
        _, _, pre = co.window_tables(base, tables, syn.SYNTHETIC_METADATA)
        assert pre["Labsvar"]["ts_unparseable"] == pytest.approx(0.25, abs=0.01)

    def test_table_without_timestamp_column_is_reported_unwindowed(self, dc_cfg):
        tables = syn.make_raw_tables(40, 0, seed=6)
        base, _ = co.build_realtime_base(tables, dc_cfg)
        tables["Labsvar"] = tables["Labsvar"].drop(columns=["Prøvetagningstidspunkt"])
        windowed, unwindowed, _ = co.window_tables(base, tables, syn.SYNTHETIC_METADATA)
        assert unwindowed == {"Labsvar"} and "PID" in windowed["Labsvar"].columns


class TestFilterIsolation:
    def test_profiling_writes_nothing_and_restores_config(self, dc_cfg, dc_profile, tmp_path, monkeypatch):
        """filter_vitals would write data/interim/concepts/InvasiveMonitoring.pkl
        (patient rows) under the default config."""
        import astra.data.filters as filters
        import astra.utils

        assert "InvasiveMonitoring" in dc_cfg["concepts"]          # the write is enabled by default
        monkeypatch.chdir(tmp_path)

        def forbidden(*args, **kwargs):
            raise AssertionError("profiling must not write row-level data")
        monkeypatch.setattr(pd.DataFrame, "to_pickle", forbidden)
        monkeypatch.setattr(pd.DataFrame, "to_csv", forbidden)

        profile, _ = dc_profile(syn.make_raw_tables(60, 10, seed=7), "isolation")
        assert profile["problems"] == []
        assert profile["features"]["InvasiveMonitoring"]["patients_any"]["k"] > 0   # still reported
        assert list(tmp_path.iterdir()) == []
        assert filters.cfg is astra.utils.cfg

    def test_config_is_restored_after_an_error(self, dc_cfg):
        import astra.data.filters as filters
        original = filters.cfg
        with pytest.raises(RuntimeError):
            with co.side_effect_free_filters(dc_cfg):
                assert filters.cfg is not original and filters.cfg["prehospital"] is False
                raise RuntimeError
        assert filters.cfg is original

    def test_filter_error_is_recorded_without_message(self, dc_cfg):
        tables = syn.numeric_values(syn.make_raw_tables(40, 0, seed=8), "Labsvar", "Resultatværdi")
        base, _ = co.build_realtime_base(tables, dc_cfg)
        windowed, _, _ = co.window_tables(base, tables, syn.SYNTHETIC_METADATA)
        with co.side_effect_free_filters(dc_cfg):
            delivered = co.run_filter("Labsvar", windowed, base, normalise=False)
            normalised = co.run_filter("Labsvar", windowed, base, normalise=True)
        assert delivered["status"] == "error"
        assert set(delivered["error"]) == {"exc_type", "where"}
        assert delivered["error"]["exc_type"] == "AttributeError"
        assert normalised["status"] == "ok" and len(normalised["df"]) > 0

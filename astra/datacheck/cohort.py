"""Cohort building, windowing and side-effect-free use of ASTRA's filters.

The realtime feed covers a broader population than the trauma cohort, so the
historic inclusion rule is re-applied here by composing the *existing* batch
functions from ``astra.data.build_patient_info`` (trauma-call seed →
trajectories → match → first contacts → cleanup). The parts of the batch path
that read fixed disk locations or call Azure (ADT loading, PatientInfo merge,
height/weight) are done inline, the same way
``astra.inference.data_prep._build_single_patient_base_df`` does.

Two behaviours of the existing code are handled explicitly:

- **Open admissions.** ``build_trajectories`` silently shortens the trajectory
  of a patient whose last ADT row has no ``Flyt_ud``, and drops a patient with
  a single open row. :func:`prepare_adt` fills end times *before* trajectories
  are built.
- **Filter side effects.** ``filter_vitals`` writes patient rows to
  ``data/interim/concepts/InvasiveMonitoring.pkl`` and several filters read
  prehospital pickles. :func:`side_effect_free_filters` disables both for the
  duration of a profiling run.
"""

import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from astra.datacheck.contract import TABLES, TRAUMA_CALL_CODE
from astra.datacheck.privacy import describe_exception

logger = logging.getLogger(__name__)

TableSource = Union[pd.DataFrame, Callable[[], pd.DataFrame]]

# Concepts with a raw table and a filter; order matters only for readability.
FILTERED_CONCEPTS = ("VitaleVaerdier", "Labsvar", "ITAOversigtsrapport", "EWS",
                     "Medicin", "ADTHaendelser")


@dataclass
class DatasetInputs:
    """Row-level inputs to :func:`astra.datacheck.profile.profile_dataset`.

    Attributes:
        base: one row per admission — ``PID, CPR_hash, start, end`` plus
            statics (``AGE, SEX, FIRST_HOSPITAL, HEIGHT, WEIGHT, DOD, …``).
        windowed: per table, raw columns + ``PID`` limited to the admission
            window (a DataFrame, or a zero-argument callable returning one so
            large tables are loaded one at a time).
        metadata: ``{table: {"dt_col", "offset"}}`` from ``metadata.csv``.
        funnel: cohort funnel counts.
        side: ``"historic"`` or ``"realtime"``.
        cohort_level: ``"matched"`` (trauma call matched to an admission) or
            ``"included"`` (after the configured exclusion profile).
        full: unwindowed cohort rows for tables whose history matters
            (``Diagnoser``).
        derived: long frames ``PID, FEATURE, VALUE`` for concepts without a
            raw table (``ISS_notes``, ``ISS_computed``, ``Events``).
        unwindowed: tables in ``windowed`` that could not be limited to the
            admission window (timestamp column missing).
        pre_window: per table, :func:`pre_window_stats` measured before
            windowing. Empty for inputs that were stored already windowed.
        as_of: extraction time used to close ongoing admissions.
    """
    base: pd.DataFrame
    windowed: Dict[str, TableSource]
    metadata: Dict[str, dict]
    funnel: dict
    side: str
    cohort_level: str = "matched"
    full: Dict[str, TableSource] = field(default_factory=dict)
    derived: Dict[str, pd.DataFrame] = field(default_factory=dict)
    unwindowed: Set[str] = field(default_factory=set)
    pre_window: Dict[str, dict] = field(default_factory=dict)
    as_of: Optional[pd.Timestamp] = None
    extra_meta: dict = field(default_factory=dict)

    def table(self, name: str) -> Optional[pd.DataFrame]:
        src = self.windowed.get(name)
        return src() if callable(src) else src

    def full_table(self, name: str) -> Optional[pd.DataFrame]:
        src = self.full.get(name)
        return src() if callable(src) else src


# ============================================================================
# Helpers
# ============================================================================

def to_naive_datetime(series: pd.Series) -> pd.Series:
    """Parse to datetime and drop any timezone (wall-clock time is kept)."""
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series, format="mixed", errors="coerce")
    if getattr(series.dt, "tz", None) is not None:
        series = series.dt.tz_localize(None)
    return series


def to_text(series: pd.Series) -> pd.Series:
    """Values as strings, nulls kept as nulls (object dtype)."""
    return series.astype(str).where(series.notna(), other=None).astype(object)


# ============================================================================
# ADT and cohort
# ============================================================================

def prepare_adt(adt: pd.DataFrame, as_of=None) -> Tuple[pd.DataFrame, dict]:
    """Parse and sort raw ADT rows and close open stays.

    Mirrors ``load_or_collect_adt`` (parse, +1 s on ``Flyt Ind``, sort) and
    then fills missing ``Flyt_ud``: a row followed by another row of the same
    patient takes that row's ``Flyt_ind`` (as ``filter_adt`` does); only a
    patient's last row takes ``as_of``. Filling an interior row with ``as_of``
    would merge all later admissions into one trajectory.

    Args:
        as_of: extraction time of the data. Defaults to the latest timestamp
            in the table.

    Returns:
        ``(adt, stats)`` with ``stats = {"open_interior_rows",
        "open_last_patients", "as_of"}``.
    """
    adt = adt.copy()
    adt["CPR_hash"] = adt["CPR_hash"].astype(str)
    for col in ("Flyt_ind", "Flyt_ud"):
        adt[col] = to_naive_datetime(adt[col])
    adt.loc[adt["ADT_haendelse"] == "Flyt Ind", "Flyt_ind"] += pd.Timedelta(seconds=1)
    adt = adt.sort_values(["CPR_hash", "Flyt_ind"]).reset_index(drop=True)

    if as_of is None:
        as_of = max(adt["Flyt_ind"].max(), adt["Flyt_ud"].max())
    as_of = pd.Timestamp(as_of)

    is_open = adt["Flyt_ud"].isna()
    is_last = ~adt.duplicated("CPR_hash", keep="last")
    next_in = adt.groupby("CPR_hash")["Flyt_ind"].shift(-1)

    interior = is_open & ~is_last
    adt.loc[interior, "Flyt_ud"] = next_in[interior]
    last_open = is_open & is_last
    adt.loc[last_open, "Flyt_ud"] = np.maximum(
        adt.loc[last_open, "Flyt_ind"].to_numpy(), np.datetime64(as_of)
    )
    stats = {
        "open_interior_rows": int(interior.sum()),
        "open_last_patients": int(last_open.sum()),
        "as_of": as_of,
    }
    return adt, stats


SEED_PROCEDURES = f"Procedurer {TRAUMA_CALL_CODE}"
SEED_RECEPTIONS = "provided trauma receptions"
SEED_FIRST_ADMISSION = "first admission in period"


def parse_period(period: Optional[str]) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """``"2023-01:2023-12"`` → (first day of 2023-01, first day of 2024-01)."""
    if not period:
        return None
    first, _, last = period.partition(":")
    lo = pd.Period(first, freq="M").to_timestamp()
    hi = (pd.Period(last or first, freq="M") + 1).to_timestamp()
    return lo, hi


def reception_seed(receptions) -> pd.DataFrame:
    """Population seed ``(CPR_hash, ServiceDate)`` from a list of trauma
    receptions (for example the events that trigger the realtime pipeline).

    Accepts a pandas DataFrame, or anything with ``toPandas()``, holding
    ``CPR_hash`` and the reception time in ``ServiceDate`` or
    ``ServiceDatetime``.
    """
    if hasattr(receptions, "toPandas"):
        receptions = receptions.toPandas()
    date_col = next((c for c in ("ServiceDate", "ServiceDatetime") if c in receptions.columns), None)
    if date_col is None or "CPR_hash" not in receptions.columns:
        raise ValueError(
            "receptions must have the columns 'CPR_hash' and 'ServiceDate' (time of the trauma "
            f"reception); got {list(receptions.columns)}."
        )
    seed = pd.DataFrame({
        "CPR_hash": receptions["CPR_hash"].astype(str).to_numpy(),
        "ServiceDate": to_naive_datetime(receptions[date_col]).to_numpy(),
    })
    return seed.dropna(subset=["ServiceDate"]).drop_duplicates().reset_index(drop=True)


def trauma_calls(procedures: pd.DataFrame) -> pd.DataFrame:
    """Population seed ``(CPR_hash, ServiceDate)``: one row per trauma call,
    as in ``define_historic_population``."""
    df = procedures[procedures["ProcedureCode"] == TRAUMA_CALL_CODE]
    date_col = "ServiceDate" if "ServiceDate" in df.columns else "ServiceDatetime"
    seed = pd.DataFrame({
        "CPR_hash": df["CPR_hash"].astype(str).to_numpy(),
        "ServiceDate": to_naive_datetime(df[date_col]).to_numpy(),
    })
    return seed.dropna(subset=["ServiceDate"]).drop_duplicates().reset_index(drop=True)


def height_weight(base: pd.DataFrame, vitals: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Static HEIGHT/WEIGHT: latest value at or before the admission end,
    from the patient's full vitals history (``prepare_height_weight``)."""
    from astra.utils import inches_to_cm, ounces_to_kg

    base = base.copy()
    base["HEIGHT"] = np.nan
    base["WEIGHT"] = np.nan
    needed = {"CPR_hash", "Registreringstidspunkt", "Vital_parametre", "Værdi"}
    if vitals is None or not needed <= set(vitals.columns):
        return base
    hw = vitals[vitals["Vital_parametre"].isin(["Højde", "Vægt"])]
    if hw.empty:
        return base
    hw = pd.DataFrame({
        "CPR_hash": hw["CPR_hash"].astype(str).to_numpy(),
        "TIMESTAMP": to_naive_datetime(hw["Registreringstidspunkt"]).to_numpy(),
        "FEATURE": hw["Vital_parametre"].map({"Højde": "HEIGHT", "Vægt": "WEIGHT"}).to_numpy(),
        "VALUE": pd.to_numeric(hw["Værdi"], errors="coerce").to_numpy(),
    }).dropna(subset=["VALUE"])
    is_h = hw["FEATURE"] == "HEIGHT"
    hw.loc[is_h, "VALUE"] = inches_to_cm(hw.loc[is_h, "VALUE"].astype(float))
    hw.loc[~is_h, "VALUE"] = ounces_to_kg(hw.loc[~is_h, "VALUE"].astype(float))
    hw = hw.merge(base[["PID", "CPR_hash", "end"]], on="CPR_hash", how="inner")
    hw = hw[hw["TIMESTAMP"] <= hw["end"]]
    hw = hw.sort_values("TIMESTAMP").drop_duplicates(["PID", "FEATURE"], keep="last")
    for feat in ("HEIGHT", "WEIGHT"):
        values = hw[hw["FEATURE"] == feat].set_index("PID")["VALUE"]
        base[feat] = base["PID"].map(values)
    return base


def add_statics(base: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """DURATION, AGE, LVL1TC and 30-day mortality, as in ``add_to_base``.

    ``deceased_30d`` is left missing for admissions with less than 30 days of
    follow-up before ``as_of`` — their outcome is not yet known.
    """
    base = base.copy()
    for col in ("start", "end", "DOB", "DOD"):
        if col in base.columns:
            base[col] = pd.to_datetime(base[col], errors="coerce")
    base["DURATION"] = (base["end"] - base["start"]) / np.timedelta64(1, "D")
    if "DOB" in base.columns:
        base["AGE"] = np.floor((base["start"] - base["DOB"]).dt.days / 365.25)
    if "first_RH" in base.columns:
        base["LVL1TC"] = base["first_RH"].notnull().astype(int)
    if "DOD" in base.columns:
        died = (base["DOD"] - base["start"]) <= pd.Timedelta(days=30)
        base["deceased_30d"] = died.astype(float)
        if as_of is not None:
            followed = base["start"] + pd.Timedelta(days=30) <= pd.Timestamp(as_of)
            base.loc[~followed & ~died, "deceased_30d"] = np.nan
    return base


def build_realtime_base(tables: Dict[str, pd.DataFrame], cfg: dict, as_of=None,
                        receptions=None, period: Optional[str] = None) -> Tuple[pd.DataFrame, dict]:
    """Derive the trauma cohort from raw tables.

    The admissions come from one of three seeds, in this order:

    1. ``receptions`` — a list of trauma receptions (patient and time), each
       matched to the admission around it;
    2. ``Procedurer`` — the historic rule, ``BWST1F`` trauma call matched to
       an admission;
    3. neither — each patient's first admission that starts in ``period``.
       Only right for a feed that holds trauma patients and nobody else, and
       an approximation even then (an unrelated admission earlier in the
       period is taken instead of the trauma admission).

    The statics the model uses are then added with the batch functions.

    Args:
        tables: raw tables in ASTRA naming. ``ADTHaendelser`` is required;
            ``Procedurer``, ``PatientInfo`` and ``VitaleVaerdier`` are used
            when present.
        as_of: extraction time of the data (closes ongoing admissions).
        receptions: DataFrame with ``CPR_hash`` and ``ServiceDate``.
        period: ``"YYYY-MM:YYYY-MM"``; required for the third seed.

    Returns:
        ``(base, funnel)``; ``funnel["seed"]`` names the seed used.
    """
    import astra.data.build_patient_info as bpi
    from astra.utils import create_enumerated_id

    if "ADTHaendelser" not in tables:
        raise ValueError(
            f"'ADTHaendelser' is required to build the cohort: {TABLES['ADTHaendelser'].if_absent}"
        )

    if receptions is not None:
        seed, source = reception_seed(receptions), SEED_RECEPTIONS
    elif "Procedurer" in tables:
        seed, source = trauma_calls(tables["Procedurer"]), SEED_PROCEDURES
    else:
        seed, source = None, SEED_FIRST_ADMISSION
    funnel = {"seed": source}
    if seed is not None:
        funnel["trauma_calls"] = int(len(seed))
        funnel["trauma_call_patients"] = int(seed["CPR_hash"].nunique())
        if seed.empty:
            raise ValueError(
                "No trauma reception with a patient and a time was given; the cohort cannot be derived."
                if source == SEED_RECEPTIONS else
                f"No rows with ProcedureCode == '{TRAUMA_CALL_CODE}' in Procedurer; "
                "the trauma cohort cannot be derived."
            )

    adt, adt_stats = prepare_adt(tables["ADTHaendelser"], as_of)
    as_of = adt_stats.pop("as_of")
    funnel.update(adt_stats)

    if seed is not None:
        adt = adt[adt["CPR_hash"].isin(set(seed["CPR_hash"]))].reset_index(drop=True)
        trajectories = bpi.build_trajectories(adt)
        matched = bpi.match_population_to_trajectories(trajectories, seed)
        if matched.empty:
            raise ValueError(
                "No trauma reception could be matched to an admission (time within one day "
                "of a trajectory). Check ADT_haendelse values and timestamp columns."
            )
    else:
        bounds = parse_period(period)
        if bounds is None:
            raise ValueError(
                "The cohort needs one of: a 'Procedurer' table (BWST1F trauma calls), "
                "`receptions` (patient and time of each trauma reception), or `period` — with "
                "`period` alone, each patient's first admission starting in it is taken, which "
                "is only right for a feed that holds trauma patients and nobody else."
            )
        adt = adt.reset_index(drop=True)
        trajectories = bpi.build_trajectories(adt)
        in_period = trajectories[(trajectories["start"] >= bounds[0]) & (trajectories["start"] < bounds[1])]
        first = in_period.sort_values(["CPR_hash", "start"]).drop_duplicates("CPR_hash")
        funnel["feed_patients"] = int(trajectories["CPR_hash"].nunique())
        funnel["patients_with_later_admissions_in_period"] = int(
            (in_period.groupby("CPR_hash").size() > 1).sum())
        if first.empty:
            raise ValueError(f"No admission starts in the period {period}.")
        # same columns as match_population_to_trajectories
        matched = (first[["CPR_hash", "trajectory"]].assign(ServiceDate=first["start"].to_numpy())
                   .merge(trajectories, on=["CPR_hash", "trajectory"], how="left"))
    merged = bpi.add_first_contacts(matched, adt)
    merged = bpi.add_first_hospital(merged)

    info = tables.get("PatientInfo")
    if info is not None and "CPR_hash" in info.columns:
        info = info.rename(columns={"Fødselsdato": "DOB", "Dødsdato": "DOD", "Køn": "SEX"})
        for col in ("DOB", "DOD", "SEX"):
            if col not in info.columns:
                info[col] = None
        info = info[["CPR_hash", "DOB", "DOD", "SEX"]].copy()
        info["CPR_hash"] = info["CPR_hash"].astype(str)
        info["SEX"] = info["SEX"].replace({"Mand": "Male", "Kvinde": "Female"})
        info = info.drop_duplicates("CPR_hash")
        result = merged.merge(info, on="CPR_hash", how="left")
    else:
        result = merged.assign(DOB=pd.NaT, DOD=pd.NaT, SEX=None)
    for col in ("DOB", "DOD"):
        result[col] = to_naive_datetime(result[col])

    result = create_enumerated_id(result, "CPR_hash", "ServiceDate")
    result = bpi.mask_mortality(result)
    result = bpi.final_cleanup(result)

    result = add_statics(result, as_of=as_of)
    result = height_weight(result, tables.get("VitaleVaerdier"))
    result["_censored"] = result["end"] >= as_of

    funnel["matched"] = int(len(result))
    funnel["matched_patients"] = int(result["CPR_hash"].nunique())
    funnel["censored"] = int(result["_censored"].sum())
    return result.reset_index(drop=True), funnel


# ============================================================================
# Windowing
# ============================================================================

def window_table(base: pd.DataFrame, df: pd.DataFrame, dt_col: str, offset: int) -> pd.DataFrame:
    """Rows of ``df`` inside each admission window, plus ``PID``
    (``astra.data.filters.filter_inhospital``)."""
    from astra.data.filters import filter_inhospital

    df = df.copy()
    df["CPR_hash"] = df["CPR_hash"].astype(str)
    df[dt_col] = to_naive_datetime(df[dt_col])
    return filter_inhospital(base, df, None, dt_col, offset=offset)


def pre_window_stats(df: pd.DataFrame, dt_col: Optional[str]) -> dict:
    """Properties of a table that windowing destroys: timestamp parse
    failures (those rows fall outside every window), timezone awareness and
    exact duplicate rows (``filter_inhospital`` removes them)."""
    stats = {"rows": int(len(df)), "duplicate_rows": None, "ts_dtype": None,
             "tz_aware": None, "ts_null": None, "ts_unparseable": None}
    if len(df) == 0:
        return stats
    try:
        stats["duplicate_rows"] = float(df.duplicated().mean())
    except TypeError:                      # unhashable cells
        pass
    if dt_col is not None and dt_col in df.columns:
        raw = df[dt_col]
        stats["ts_dtype"] = str(raw.dtype)
        stats["tz_aware"] = bool(getattr(raw.dtype, "tz", None) is not None)
        stats["ts_null"] = float(raw.isna().mean())
        present = raw.notna()
        if present.any():
            parsed = to_naive_datetime(raw[present])
            stats["ts_unparseable"] = float(parsed.isna().mean())
    return stats


def window_tables(base: pd.DataFrame, tables: Dict[str, pd.DataFrame],
                  metadata: Dict[str, dict]
                  ) -> Tuple[Dict[str, pd.DataFrame], Set[str], Dict[str, dict]]:
    """Window every table that has a timestamp column in ``metadata``.

    Returns ``(windowed, unwindowed, pre_window)``. Tables that cannot be
    windowed (no metadata row, or the timestamp column is missing) keep all
    rows of cohort patients and are named in ``unwindowed``. ``pre_window``
    holds :func:`pre_window_stats` per table, computed on cohort patients'
    rows before windowing.
    """
    windowed, unwindowed, pre_window = {}, set(), {}
    pid_map = base[["CPR_hash", "PID"]].drop_duplicates()
    cohort_ids = set(base["CPR_hash"])
    for name, df in tables.items():
        if "CPR_hash" not in df.columns:
            logger.warning("%s has no CPR_hash column; skipped", name)
            continue
        df = df[df["CPR_hash"].astype(str).isin(cohort_ids)]
        meta = metadata.get(name)
        dt_col = meta["dt_col"] if meta is not None else None
        pre_window[name] = pre_window_stats(df, dt_col)
        if dt_col is not None and dt_col in df.columns:
            windowed[name] = window_table(base, df, dt_col, meta["offset"])
        else:
            tmp = df.copy()
            tmp["CPR_hash"] = tmp["CPR_hash"].astype(str)
            windowed[name] = tmp.merge(pid_map, on="CPR_hash", how="inner")
            if name != "PatientInfo":
                unwindowed.add(name)
    return windowed, unwindowed, pre_window


# ============================================================================
# Filters
# ============================================================================

@contextmanager
def side_effect_free_filters(cfg: dict) -> Iterator[None]:
    """Run ``astra.data.filters`` functions without disk access.

    Temporarily rebinds the module-level ``cfg`` in ``astra.data.filters`` to
    a copy with ``prehospital`` off and ``InvasiveMonitoring`` removed from
    ``concepts``, which disables the pickle write in ``filter_vitals`` and the
    prehospital pickle reads. The global config object is not modified.
    """
    import astra.data.filters as filters

    safe = dict(cfg)
    safe["prehospital"] = False
    safe["concepts"] = [c for c in cfg.get("concepts", []) if c != "InvasiveMonitoring"]
    original = filters.cfg
    filters.cfg = safe
    try:
        yield
    finally:
        filters.cfg = original


def _normalise_for_filter(concept: str, df: pd.DataFrame) -> pd.DataFrame:
    """String-normalise the columns the filters apply ``.str`` to, so a dtype
    difference between environments does not hide the value distributions."""
    df = df.copy()
    text_cols = {
        "VitaleVaerdier": ("Værdi", "Vital_parametre"),
        "Labsvar": ("Resultatværdi", "BestOrd"),
        "EWS": ("Værdi", "EWS_Måling"),
        "ITAOversigtsrapport": ("ITAOversigt_Måling",),
        "Medicin": ("ATC", "Handling"),
        "ADTHaendelser": ("Afsnit",),
    }.get(concept, ())
    for col in text_cols:
        if col in df.columns:
            df[col] = to_text(df[col])
    return df


def run_filter(concept: str, windowed: Dict[str, pd.DataFrame], base: pd.DataFrame,
               normalise: bool) -> dict:
    """Apply ``collect_filter(concept)`` the way the batch mapper does.

    Must be called inside :func:`side_effect_free_filters`.

    Returns ``{"status": "ok" | "error" | "absent", "rows_in", "df", "error"}``
    where ``df`` is the long frame ``TIMESTAMP, PID, FEATURE, VALUE`` and
    ``error`` is the exception type and location (never the message).
    """
    from astra.data.filters import collect_filter

    df = windowed.get(concept)
    if df is None:
        return {"status": "absent", "rows_in": 0, "df": None, "error": None}
    out = {"status": "ok", "rows_in": int(len(df)), "df": None, "error": None}
    try:
        df = _normalise_for_filter(concept, df) if normalise else df.copy()
        func = collect_filter(concept)
        with warnings.catch_warnings():
            # str.contains "match groups" and pandas FutureWarnings from the filters
            warnings.simplefilter("ignore")
            if concept == "VitaleVaerdier":
                ews = windowed.get("EWS")
                if ews is not None:
                    ews = _normalise_for_filter("EWS", ews) if normalise else ews.copy()
                result = func(df, ews=ews)
            elif concept == "ADTHaendelser":
                result = func(df, base_df=base)
            else:
                result = func(df)
        out["df"] = result
    except Exception as exc:  # recorded as a finding; the message may embed data
        out["status"] = "error"
        out["error"] = describe_exception(exc)
        logger.warning("filter for %s raised %s at %s (%s input)", concept,
                       out["error"]["exc_type"], out["error"]["where"],
                       "normalised" if normalise else "as-delivered")
    return out

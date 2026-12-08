"""Build :class:`~astra.datacheck.cohort.DatasetInputs` in each environment.

Historic (AzureML), after ``make data``::

    from astra.utils import cfg
    from astra.datacheck.loaders import load_historic
    inputs = load_historic(cfg)

Realtime (Databricks notebook), with ``load_as_astra`` being the notebook's
function that returns a Spark DataFrame in ASTRA column naming::

    from astra.utils import cfg
    from astra.datacheck.loaders import collect_spark_tables, build_realtime_inputs
    from astra.datacheck.profile import profile_dataset
    from astra.datacheck.privacy import write_profile

    SOURCES = {"Procedurer": "<delivery table>", "ADTHaendelser": "<...>",
               "PatientInfo": "<...>", "VitaleVaerdier": "<...>", "Labsvar": "<...>",
               "Medicin": "<...>", "EWS": "<...>", "ITAOversigtsrapport": "<...>",
               "Diagnoser": "<...>"}        # tables left out are reported as absent
    tables = collect_spark_tables(load_as_astra, SOURCES)
    inputs = build_realtime_inputs(tables, cfg, as_of="<extraction time>",
                                   period="<first month>:<last month>",     # e.g. "2026-01:2026-11"
                                   extra_meta={"spark_timezone": spark.conf.get("spark.sql.session.timeZone")})
    profile = profile_dataset(inputs, cfg, label="realtime")
    write_profile(profile, "<path>/realtime.json", identifiers=inputs.base["CPR_hash"])

``period`` matters when the feed also delivers its patients' past data: an
earlier trauma admission of the same patient would otherwise enter the cohort.
The past data itself is kept (diagnoses, height and weight from before the
admission are read from it); only the admissions are limited to the period.

Neither path writes row-level data anywhere.
"""

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

import pandas as pd

from astra.datacheck.cohort import (
    DatasetInputs, add_statics, build_realtime_base, window_tables,
)
from astra.datacheck.contract import DERIVED_CONCEPTS, METADATA_PATH, TABLES, TRAUMA_CALL_CODE, load_metadata

logger = logging.getLogger(__name__)

COHORT_LEVELS = ("matched", "included")


def _parse_period(period: Optional[str]) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    """``"2023-01:2023-12"`` → (first day of 2023-01, first day of 2024-01)."""
    if not period:
        return None
    first, _, last = period.partition(":")
    lo = pd.Period(first, freq="M").to_timestamp()
    hi = (pd.Period(last or first, freq="M") + 1).to_timestamp()
    return lo, hi


def _restrict_period(base: pd.DataFrame, period: Optional[str]) -> pd.DataFrame:
    bounds = _parse_period(period)
    if bounds is None:
        return base
    start = pd.to_datetime(base["start"])
    return base[(start >= bounds[0]) & (start < bounds[1])].reset_index(drop=True)


# ============================================================================
# Historic
# ============================================================================

def load_historic(cfg: dict, period: Optional[str] = None, cohort_level: str = "matched",
                  concepts_dir: str = "data/interim/concepts", raw_dir: str = "data/raw",
                  metadata_path: str = METADATA_PATH) -> DatasetInputs:
    """Inputs from the batch pipeline's interim files.

    Reads ``base_df`` and ``data/interim/concepts/{table}.pkl`` (raw columns +
    ``PID``, already limited to the admission window by
    ``filter_subsets_inhospital``). Tables are loaded one at a time.

    Args:
        period: optional ``"YYYY-MM:YYYY-MM"`` range of admission start months.
        cohort_level: ``"matched"`` keeps every trauma call matched to an
            admission (comparable with a feed that has no clinical notes);
            ``"included"`` also applies the configured exclusion profile
            (``dataset.exclusion``), i.e. the training cohort.
    """
    from astra.data.datasets import apply_exclusion_criteria, resolve_exclusion_criteria
    from astra.utils import get_base_df

    if cohort_level not in COHORT_LEVELS:
        raise ValueError(f"cohort_level must be one of {COHORT_LEVELS}")
    metadata = load_metadata(metadata_path)
    base = get_base_df(cfg["base_df_path"])
    funnel = {"matched": int(len(base)), "matched_patients": int(base["CPR_hash"].nunique())}
    population_path = cfg.get("population_file_path")
    if population_path and os.path.isfile(population_path):
        seed = pd.read_csv(population_path, index_col=0)
        funnel["trauma_calls"] = int(len(seed.drop_duplicates()))
        funnel["trauma_call_patients"] = int(seed["CPR_hash"].nunique())

    if cohort_level == "included":
        criteria = resolve_exclusion_criteria(cfg)
        if criteria:
            base = apply_exclusion_criteria(base, criteria)
        funnel["included"] = int(len(base))
    base = _restrict_period(base.reset_index(drop=True), period)
    if "deceased_30d" not in base.columns:
        base = add_statics(base)
    base["CPR_hash"] = base["CPR_hash"].astype(str)
    pids = set(base["PID"])
    cohort_ids = set(base["CPR_hash"])

    def concept_loader(name):
        path = os.path.join(concepts_dir, f"{name}.pkl")

        def load():
            df = pd.read_pickle(path)
            return df[df["PID"].isin(pids)].reset_index(drop=True)
        return load if os.path.isfile(path) else None

    windowed: Dict[str, Any] = {}
    for name in TABLES:
        loader = concept_loader(name)
        if loader is not None:
            windowed[name] = loader

    info_path = os.path.join(raw_dir, "PatientInfo.csv")
    if os.path.isfile(info_path):
        def load_info():
            info = pd.read_csv(info_path, index_col=0, dtype={"CPR_hash": str})
            return info.merge(base[["CPR_hash", "PID"]].drop_duplicates(), on="CPR_hash", how="inner")
        windowed["PatientInfo"] = load_info

    full: Dict[str, Any] = {}
    diag_path = os.path.join(raw_dir, "Diagnoser.csv")
    if os.path.isfile(diag_path):
        def load_diag():
            diag = pd.read_csv(diag_path, low_memory=False, dtype={"CPR_hash": str})
            return diag[diag["CPR_hash"].isin(cohort_ids)]
        full["Diagnoser"] = load_diag

    derived = {}
    for name in DERIVED_CONCEPTS:
        path = os.path.join(concepts_dir, f"{name}.pkl")
        if os.path.isfile(path):
            derived[name] = pd.read_pickle(path)

    return DatasetInputs(
        base=base, windowed=windowed, metadata=metadata, funnel=funnel,
        side="historic", cohort_level=cohort_level, full=full, derived=derived,
    )


# ============================================================================
# Realtime
# ============================================================================

def collect_spark_tables(load_table: Callable[[str], Any], sources: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """Collect the trauma patients' rows of each delivery table to pandas.

    Uses only DataFrame method calls with string arguments, so this module
    does not import pyspark. Each table is reduced to patients with a trauma
    call (``ProcedureCode = 'BWST1F'``) *before* ``toPandas()``, so only the
    cohort's rows leave Spark.

    Args:
        load_table: ``delivery_table -> Spark DataFrame`` in ASTRA column
            naming (the notebook's ``load_as_astra``).
        sources: ``{ASTRA table name: delivery table name}``. Must include
            ``"Procedurer"``.

    Returns:
        ``{ASTRA table name: pandas DataFrame}``.
    """
    if "Procedurer" not in sources:
        raise ValueError(
            f"sources must include 'Procedurer': {TRAUMA_CALL_CODE} trauma calls define the cohort."
        )
    unknown = sorted(set(sources) - set(TABLES))
    if unknown:
        raise ValueError(f"Unknown table name(s) {unknown}. Expected a subset of {sorted(TABLES)}.")

    procedures = load_table(sources["Procedurer"])
    cohort = (procedures.filter(f"ProcedureCode = '{TRAUMA_CALL_CODE}'")
              .select("CPR_hash").distinct())
    tables = {}
    for name, delivery_table in sources.items():
        sdf = procedures if name == "Procedurer" else load_table(delivery_table)
        tables[name] = sdf.join(cohort, "CPR_hash", "left_semi").toPandas()
        logger.info("Collected %s: %d rows", name, len(tables[name]))
    return tables


def build_realtime_inputs(tables: Dict[str, pd.DataFrame], cfg: dict, as_of=None,
                          period: Optional[str] = None,
                          metadata: Optional[Dict[str, dict]] = None,
                          metadata_path: str = METADATA_PATH,
                          extra_meta: Optional[dict] = None,
                          side: str = "realtime") -> DatasetInputs:
    """Inputs from raw pandas tables of a broader population.

    Derives the trauma cohort (``BWST1F`` call matched to an admission) with
    the batch functions, then limits every table to the admission window.
    The clinical-notes exclusion is not applied: the cohort level is
    ``"matched"``.

    Args:
        tables: ``{table name: DataFrame}`` in ASTRA naming, e.g. from
            :func:`collect_spark_tables`.
        as_of: extraction time of the data; closes ongoing admissions.
            Defaults to the latest ADT timestamp.
        period: ``"YYYY-MM:YYYY-MM"`` range of admission start months to
            keep. Give it when the feed holds past data of its patients, so
            that their earlier trauma admissions stay out of the cohort; the
            number left out is recorded in the funnel as ``outside_period``.
        metadata: ``{table: {"dt_col", "offset"}}``; read from
            ``metadata_path`` when omitted.
        extra_meta: free-form facts recorded in the profile's ``meta``
            (for example the Spark session time zone).
        side: label for where the data comes from, shown in reports.
    """
    if metadata is None:
        metadata = load_metadata(metadata_path)
    base, funnel = build_realtime_base(tables, cfg, as_of=as_of)
    n_matched = len(base)
    base = _restrict_period(base, period)
    if period:
        funnel["outside_period"] = int(n_matched - len(base))
        funnel["in_period"] = int(len(base))
    if len(base):
        starts = pd.to_datetime(base["start"])
        logger.info("Cohort: %d admissions starting %s to %s%s", len(base),
                    starts.min().strftime("%Y-%m"), starts.max().strftime("%Y-%m"),
                    "" if period else " (no period given: earlier trauma admissions of the "
                                      "same patients are included if the feed holds past data)")
    windowed, unwindowed, pre_window = window_tables(base, tables, metadata)

    full = {}
    if "Diagnoser" in tables:
        diag = tables["Diagnoser"]
        full["Diagnoser"] = diag[diag["CPR_hash"].astype(str).isin(set(base["CPR_hash"]))]

    return DatasetInputs(
        base=base, windowed=windowed, metadata=metadata, funnel=funnel,
        side=side, cohort_level="matched", full=full, derived={},
        unwindowed=unwindowed, pre_window=pre_window,
        as_of=None if as_of is None else pd.Timestamp(as_of),
        extra_meta=dict(extra_meta or {}),
    )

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

Without a ``Procedurer`` table (cohort decided upstream, by what triggers the
pipeline), leave it out of ``SOURCES`` and say which admissions are the trauma
admissions, as a pandas DataFrame with one row per trauma reception::

    receptions = <CPR_hash, ServiceDate>          # e.g. the trigger events
    inputs = build_realtime_inputs(tables, cfg, as_of=..., period=..., receptions=receptions)

Without ``receptions`` too, each patient's first admission starting in
``period`` is taken. That is an approximation (an unrelated admission earlier
in the period wins over the trauma admission) and the comparison says so.

Neither path writes row-level data anywhere.
"""

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

import pandas as pd

from astra.datacheck.cohort import (
    SEED_FIRST_ADMISSION, SEED_PROCEDURES, DatasetInputs, add_statics, build_realtime_base,
    parse_period as _parse_period, window_tables,
)
from astra.datacheck.contract import DERIVED_CONCEPTS, METADATA_PATH, TABLES, TRAUMA_CALL_CODE, load_metadata

logger = logging.getLogger(__name__)

COHORT_LEVELS = ("matched", "included")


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
    funnel = {"seed": SEED_PROCEDURES, "matched": int(len(base)),
              "matched_patients": int(base["CPR_hash"].nunique())}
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

def sources_from_mapping(mapping: Any, schema: Optional[str] = None) -> Dict[str, str]:
    """Work out ``{ASTRA table name: delivery table name}`` from the feed's
    field-mapping table.

    A delivery table is assigned to the ASTRA table whose own columns (those
    no other ASTRA table has, e.g. ``Vital_parametre`` or ``BestOrd``) it maps
    most of. ASTRA tables no delivery table maps to are left out, and are then
    reported as absent. Print the result and check it before use.

    Args:
        mapping: the mapping table (Spark or pandas DataFrame) with the
            columns ``delivery_table`` and ``astra_field``.
        schema: ``catalog.schema`` put in front of delivery table names that
            are stored without one.
    """
    if hasattr(mapping, "toPandas"):
        mapping = mapping.select("delivery_table", "astra_field").distinct().toPandas()
    rows = mapping.dropna(subset=["delivery_table", "astra_field"])
    fields: Dict[str, set] = {}
    for table, field in zip(rows["delivery_table"].astype(str).str.strip(),
                            rows["astra_field"].astype(str).str.strip().str.casefold()):
        fields.setdefault(table, set()).add(field)

    columns = {name: {c.casefold() for c in spec.required + spec.optional} for name, spec in TABLES.items()}
    sources: Dict[str, str] = {}
    for name in TABLES:
        own = columns[name] - set().union(*(cols for other, cols in columns.items() if other != name))
        score = {table: len(own & mapped) for table, mapped in fields.items()}
        best = max(score.values(), default=0)
        winners = sorted(table for table, n in score.items() if n == best)
        if best == 0:
            continue
        if len(winners) > 1:
            logger.warning("%s: more than one delivery table fits (%s); left out, add it by hand",
                           name, ", ".join(winners))
            continue
        table = winners[0]
        sources[name] = f"{schema}.{table}" if schema and "." not in table else table
    return sources


def collect_spark_tables(load_table: Callable[[str], Any], sources: Dict[str, str],
                         patients: Any = None) -> Dict[str, pd.DataFrame]:
    """Collect the trauma patients' rows of each delivery table to pandas.

    Uses only DataFrame method calls with string arguments, so this module
    does not import pyspark. Which rows leave Spark:

    - with ``"Procedurer"`` in ``sources``: patients with a trauma call
      (``ProcedureCode = 'BWST1F'``);
    - else with ``patients``: the patients in that Spark DataFrame;
    - else every row. Meant for a feed that already holds trauma patients
      only (the cohort is decided upstream, by what triggers the pipeline).

    Args:
        load_table: ``delivery_table -> Spark DataFrame`` in ASTRA column
            naming (the notebook's ``load_as_astra``).
        sources: ``{ASTRA table name: delivery table name}``. A plain list
            of ASTRA table names is also accepted when ``load_table`` takes
            those names as they are.
        patients: optional Spark DataFrame with a ``CPR_hash`` column.

    Returns:
        ``{ASTRA table name: pandas DataFrame}``.
    """
    if isinstance(sources, str):
        raise ValueError("sources must be a dict {ASTRA table name: delivery table name} or a "
                         "list of ASTRA table names, not a single string.")
    if not isinstance(sources, dict):
        sources = {name: name for name in sources}
    unknown = sorted(set(sources) - set(TABLES))
    if unknown:
        raise ValueError(f"Unknown table name(s) {unknown}. Expected a subset of {sorted(TABLES)}.")
    if "ADTHaendelser" not in sources:
        raise ValueError("sources must include 'ADTHaendelser': admissions are built from it.")

    procedures = load_table(sources["Procedurer"]) if "Procedurer" in sources else None
    if procedures is not None:
        cohort = (procedures.filter(f"ProcedureCode = '{TRAUMA_CALL_CODE}'")
                  .select("CPR_hash").distinct())
    elif patients is not None:
        cohort = patients.select("CPR_hash").distinct()
    else:
        cohort = None
        logger.info("No 'Procedurer' table and no patient list: collecting every row of each table")
    tables = {}
    for name, delivery_table in sources.items():
        sdf = procedures if name == "Procedurer" else load_table(delivery_table)
        if cohort is not None:
            sdf = sdf.join(cohort, "CPR_hash", "left_semi")
        tables[name] = sdf.toPandas()
        logger.info("Collected %s: %d rows", name, len(tables[name]))
    return tables


def build_realtime_inputs(tables: Dict[str, pd.DataFrame], cfg: dict, as_of=None,
                          period: Optional[str] = None,
                          metadata: Optional[Dict[str, dict]] = None,
                          metadata_path: str = METADATA_PATH,
                          extra_meta: Optional[dict] = None,
                          side: str = "realtime", receptions=None) -> DatasetInputs:
    """Inputs from raw pandas tables.

    Derives the trauma cohort with the batch functions, then limits every
    table to the admission window. The admissions are found from
    ``receptions`` if given, else from ``BWST1F`` calls in ``Procedurer``
    (both: cohort level ``"matched"``), else as each patient's first
    admission starting in ``period`` (cohort level ``"first_admission"``; see
    :func:`astra.datacheck.cohort.build_realtime_base`). The clinical-notes
    exclusion is not applied.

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
        receptions: DataFrame with ``CPR_hash`` and ``ServiceDate``, one row
            per trauma reception (for example the events that trigger the
            realtime pipeline). Use it when ``Procedurer`` is not delivered.
    """
    if metadata is None:
        metadata = load_metadata(metadata_path)
    base, funnel = build_realtime_base(tables, cfg, as_of=as_of, receptions=receptions, period=period)
    first_admission = funnel.get("seed") == SEED_FIRST_ADMISSION
    if first_admission:
        logger.warning("No 'Procedurer' table and no receptions: the cohort is each patient's first "
                       "admission starting in %s. Pass `receptions` for the exact trauma admissions.",
                       period)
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
        side=side, cohort_level="first_admission" if first_admission else "matched",
        full=full, derived={}, unwindowed=unwindowed, pre_window=pre_window,
        as_of=None if as_of is None else pd.Timestamp(as_of),
        extra_meta=dict(extra_meta or {}),
    )

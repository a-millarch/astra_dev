"""Turn row-level inputs into a profile of aggregates.

:func:`profile_dataset` is the single entry point. It runs identically on the
historic data (AzureML) and the realtime data (Databricks) and returns a
JSON-serialisable dict with no patient-level content; write it with
:func:`astra.datacheck.privacy.write_profile`.

Sections of the profile:

- ``meta``     — label, side, config used, table contract, period.
- ``cohort``   — funnel, admissions per month, statics, mortality, censoring.
- ``tables``   — per raw table: ``schema``, ``coverage``, ``vocab``, ``values``.
- ``features`` — per concept, after ASTRA's own filters: filter outcome on
  the data as delivered, row yields, and distributions per model feature.
- ``derived``  — concepts without a raw table (ISS, events from notes).
- ``problems`` — everything that went wrong, as type and location only.

Value distributions are restricted to an early horizon
(``data_comparison.primary_horizon``, a key of ``bin_intervals``) and are
computed per patient as well as per row, because row-level statistics are
dominated by long stays.
"""

import logging
import subprocess
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from astra.datacheck.cohort import (
    FILTERED_CONCEPTS, DatasetInputs, run_filter, side_effect_free_filters,
    to_naive_datetime, to_text,
)
from astra.datacheck.contract import (
    DERIVED_CONCEPTS, TABLES, consumed_feature, feature_names_for_raw,
    invasive_category,
)
from astra.datacheck.privacy import (
    describe_exception, mask_shape, safe_count, safe_label, safe_pair, vocab_counts,
)
from astra.datacheck.sketch import numeric_summary

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

DEFAULTS = {
    "min_cell": 5,              # minimum distinct patients behind any exported count
    "min_cohort": 20,           # refuse to write a profile for a smaller cohort
    "primary_horizon": "72h",   # value distributions use rows up to this elapsed time
    "vocab_top_n": 300,         # values exported per code column (consumed ones always)
    "max_value_names": 150,     # raw names that get a value profile, per table
    "type_sample": 100_000,     # rows sampled for the Python-type census
}

FORMAT_CLASSES = ("numeric", "decimal_comma", "sys_dia", "cmp_prefix",
                  "paren_score", "empty", "other")


def get_settings(cfg: dict) -> dict:
    """``DEFAULTS`` overridden by ``cfg['data_comparison']``."""
    settings = dict(DEFAULTS)
    settings.update({k: v for k, v in (cfg.get("data_comparison") or {}).items()
                     if k in DEFAULTS})
    return settings


# ============================================================================
# Small helpers
# ============================================================================

def _git_sha() -> Optional[str]:
    try:
        from astra.utils import PROJECT_ROOT
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _elapsed_minutes(df: pd.DataFrame, base: pd.DataFrame, ts_col: str):
    """Timestamp and minutes since admission start, aligned to ``df`` rows."""
    start = df["PID"].map(base.set_index("PID")["start"])
    ts = to_naive_datetime(df[ts_col])
    elapsed = (ts - pd.to_datetime(start)).dt.total_seconds() / 60
    return ts, elapsed


def classify_values(text: pd.Series):
    """Format class and parsed number for each raw value string.

    Returns ``(classes, numbers)``. For ``sys/dia`` values the systolic part
    is parsed; a trailing parenthesised score (``"97 (0)"``) and a leading
    ``<`` / ``>`` are stripped; a decimal comma is accepted.
    """
    full = text.astype(object)
    full = full.where(full.notna(), other="").astype(str).str.strip()
    # Raw values repeat heavily ("97", "120/80"), so classify each distinct
    # string once and map the result back.
    codes, uniques = pd.factorize(full)
    cls_u, num_u = _classify_distinct(pd.Series(uniques, dtype=object))
    cls = pd.Series(cls_u.to_numpy()[codes], index=text.index, dtype=object)
    num = pd.Series(num_u.to_numpy()[codes], index=text.index, dtype=float)
    return cls, num


def _classify_distinct(s: pd.Series):
    number = r"[-+]?\d+(?:[.,]\d+)?"
    cls = pd.Series("other", index=s.index, dtype=object)
    cls[s.str.fullmatch(rf".*\S\s*\(\d+\)")] = "paren_score"
    cls[s.str.fullmatch(rf"[<>]=?\s*{number}")] = "cmp_prefix"
    cls[s.str.fullmatch(rf"\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?")] = "sys_dia"
    cls[s.str.fullmatch(r"[-+]?\d+,\d+")] = "decimal_comma"
    cls[s.str.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")] = "numeric"
    cls[s == ""] = "empty"

    core = (s.str.replace(r"\s*\(\d+\)$", "", regex=True)
             .str.replace(r"^[<>]=?\s*", "", regex=True)
             .str.split("/").str[0].str.strip()
             .str.replace(",", ".", regex=False))
    num = pd.to_numeric(core, errors="coerce")
    num[cls.isin(["other", "empty"])] = np.nan
    return cls, num


def _three_summaries(frame: pd.DataFrame, min_cell: int) -> dict:
    """Row-level, first-per-patient and per-patient-median summaries of
    ``frame[['PID', 'ts', 'num']]``."""
    valid = frame.dropna(subset=["num"])
    first = valid.sort_values("ts").drop_duplicates("PID", keep="first")
    median = valid.groupby("PID")["num"].median()
    return {
        "rows": numeric_summary(valid["num"], valid["PID"], min_cell),
        "patient_first": numeric_summary(first["num"], None, min_cell),
        "patient_median": numeric_summary(median.to_numpy(), None, min_cell),
    }


# ============================================================================
# Cohort
# ============================================================================

def profile_cohort(inputs: DatasetInputs, cfg: dict, settings: dict) -> dict:
    base, k = inputs.base, settings["min_cell"]
    n = int(len(base))
    out = {
        "n": n,
        "n_patients": int(base["CPR_hash"].nunique()),
        "funnel": {key: (val.strftime("%Y-%m") if isinstance(val, pd.Timestamp)
                         else safe_count(val, k) if isinstance(val, (int, np.integer)) else val)
                   for key, val in inputs.funnel.items()},
    }

    months = pd.to_datetime(base["start"]).dt.strftime("%Y-%m").value_counts().sort_index()
    out["per_month"] = {m: safe_count(c, k) for m, c in months.items()}
    hours = pd.to_datetime(base["start"]).dt.hour.value_counts().reindex(range(24), fill_value=0)
    out["start_hour_hist"] = [round(float(x), 4) for x in hours / max(hours.sum(), 1)]

    dataset_cfg = cfg.get("dataset", {})
    numeric = list(dataset_cfg.get("num_cols", [])) + ["DURATION"]
    categorical = list(dataset_cfg.get("cat_cols", [])) + ["type_visitation", "LVL1TC"]
    statics = {}
    for col in numeric:
        if col not in base.columns:
            statics[col] = {"available": False}
            continue
        values = pd.to_numeric(base[col], errors="coerce")
        statics[col] = {
            "available": True, "kind": "numeric",
            "missing": safe_pair(values.isna().sum(), n, k),
            "summary": numeric_summary(values, None, k),
        }
    for col in categorical:
        if col not in base.columns:
            statics[col] = {"available": False}
            continue
        statics[col] = {
            "available": True, "kind": "categorical",
            "missing": safe_pair(base[col].isna().sum(), n, k),
            "vocab": vocab_counts(base[col], base["PID"], k, top_n=50),
        }
    out["statics"] = statics

    if "DOD" in base.columns:
        out["with_death_date"] = safe_pair(base["DOD"].notna().sum(), n, k)
    if "deceased_30d" in base.columns:
        known = base["deceased_30d"].notna()
        out["deceased_30d"] = safe_pair((base.loc[known, "deceased_30d"] == 1).sum(),
                                        known.sum(), k)
    if "_censored" in base.columns:
        out["censored"] = safe_pair(base["_censored"].sum(), n, k)

    out["preexisting_diagnosis"] = _preexisting_diagnosis(inputs, k)
    return out


def _preexisting_diagnosis(inputs: DatasetInputs, min_cell: int) -> Optional[dict]:
    """Share of admissions with at least one diagnosis that the Elixhauser
    score would use (noted at least a day before admission and not resolved
    before it) — the input of ``ASMT_ELIX``, comparable without computing the
    score."""
    diag = inputs.full_table("Diagnoser")
    needed = {"CPR_hash", "Noteret_dato"}
    if diag is None or not needed <= set(diag.columns):
        return None
    base = inputs.base
    d = pd.DataFrame({
        "CPR_hash": diag["CPR_hash"].astype(str).to_numpy(),
        "noted": to_naive_datetime(diag["Noteret_dato"]).to_numpy(),
        "solved": (to_naive_datetime(diag["Løst_dato"]).to_numpy()
                   if "Løst_dato" in diag.columns else np.datetime64("NaT")),
    })
    m = base[["PID", "CPR_hash", "start"]].merge(d, on="CPR_hash", how="inner")
    qualifies = (m["noted"] <= m["start"] - pd.DateOffset(days=1)) & (
        m["solved"].isna() | (m["solved"] >= m["start"] + pd.DateOffset(days=1)))
    return safe_pair(m.loc[qualifies, "PID"].nunique(), len(base), min_cell)


# ============================================================================
# Tables
# ============================================================================

def _schema(name: str, df: pd.DataFrame, inputs: DatasetInputs, settings: dict,
            dt_col: Optional[str]) -> dict:
    spec = TABLES[name]
    known = set(spec.required) | set(spec.optional) | {"PID"}
    extra = [c for c in df.columns if c not in known]
    out = {
        "missing_cols": [c for c in spec.required if c not in df.columns],
        "extra_cols": sorted(lbl for lbl in (safe_label(c) for c in extra) if lbl)[:50],
        "columns": {},
    }
    for col in spec.required + spec.optional:
        if col not in df.columns:
            continue
        s = df[col]
        present = s.dropna()
        sample = present if len(present) <= settings["type_sample"] else present.sample(
            settings["type_sample"], random_state=0)
        types = sample.map(lambda x: type(x).__name__).value_counts(normalize=True)
        out["columns"][col] = {
            "dtype": str(s.dtype),
            "null_rate": round(float(s.isna().mean()), 5) if len(s) else None,
            "types": {t: round(float(share), 4) for t, share in types.items()},
        }

    ts = dict(inputs.pre_window.get(name, {}))
    if dt_col is not None and dt_col in df.columns and len(df):
        stamps = to_naive_datetime(df[dt_col]).dropna()
        if len(stamps):
            ts["midnight_share"] = round(float((stamps == stamps.dt.normalize()).mean()), 5)
            if df["PID"].nunique() >= max(settings["min_cell"], 20):
                hist = stamps.dt.hour.value_counts().reindex(range(24), fill_value=0)
                ts["hour_hist"] = [round(float(x), 4) for x in hist / hist.sum()]
    out["ts"] = ts
    return out


def _coverage(df: pd.DataFrame, inputs: DatasetInputs, settings: dict,
              dt_col: Optional[str], boundaries: Dict[int, str]) -> dict:
    """``boundaries`` maps elapsed minutes to the ``bin_intervals`` key."""
    base, k = inputs.base, settings["min_cell"]
    n = len(base)
    per_patient = df.groupby("PID").size()
    out = {
        "patients_any": safe_pair(len(per_patient), n, k),
        "rows_per_patient": numeric_summary(per_patient.to_numpy(), None, k),
    }
    if dt_col is None or dt_col not in df.columns:
        return out

    _, elapsed = _elapsed_minutes(df, base, dt_col)
    first = pd.DataFrame({"PID": df["PID"].to_numpy(), "e": elapsed.to_numpy()}).dropna()
    out["hours_to_first"] = numeric_summary(
        np.round(first.groupby("PID")["e"].min().to_numpy() / 60, 2), None, k)

    # Per elapsed-time window: admissions still running when the window opens
    # ("at risk") and, of those, how many have a row inside the window.
    duration_min = ((pd.to_datetime(base["end"]) - pd.to_datetime(base["start"]))
                    .dt.total_seconds() / 60)
    duration_min.index = base["PID"].to_numpy()
    windows, prev = [], None
    for b in sorted(boundaries):
        if prev is None:
            at_risk = set(duration_min.index)
            in_window = first["e"] <= b
        else:
            at_risk = set(duration_min.index[duration_min > prev])
            in_window = (first["e"] > prev) & (first["e"] <= b)
        with_rows = set(first.loc[in_window, "PID"]) & at_risk
        windows.append({"upto": boundaries[b], "upto_min": int(b),
                        **safe_pair(len(with_rows), len(at_risk), k)})
        prev = b
    out["by_window"] = windows
    return out


def _vocab(name: str, col: str, df: pd.DataFrame, n_cohort: int, cfg: dict,
           settings: dict) -> dict:
    values = df[col]
    if (name, col) == ("Diagnoser", "Diagnosekode"):
        values = to_text(values).str[:4]            # 'D' + three-character ICD-10 category
    feature_of = {str(v): consumed_feature(name, col, v, cfg) for v in pd.unique(values.dropna())}
    keep = {v for v, feat in feature_of.items() if feat is not None}
    vc = vocab_counts(values, df["PID"], settings["min_cell"], settings["vocab_top_n"], keep)
    for value, entry in vc["values"].items():
        entry["feature"] = feature_of.get(value)
        if (name, col) == ("VitaleVaerdier", "Vital_parametre"):
            entry["invasive"] = invasive_category(value)
    consumed = values.notna() & values.astype(str).isin(keep)
    vc["consumed_rows"] = round(float(consumed.mean()), 5) if len(values) else None
    vc["consumed_patients"] = safe_pair(df.loc[consumed, "PID"].nunique(), n_cohort,
                                        settings["min_cell"])
    return vc


def _values(name: str, df: pd.DataFrame, inputs: DatasetInputs, cfg: dict, settings: dict,
            dt_col: Optional[str], horizon_min: int, exported_names: List[str]) -> dict:
    spec, k = TABLES[name], settings["min_cell"]
    if dt_col is None or dt_col not in df.columns:
        return {}
    ts, elapsed = _elapsed_minutes(df, inputs.base, dt_col)
    frame = pd.DataFrame({
        "PID": df["PID"].to_numpy(),
        "name": to_text(df[spec.name_col]).to_numpy(),
        "ts": ts.to_numpy(),
        "val": df[spec.value_col].to_numpy(),
    })[(elapsed <= horizon_min).to_numpy()]
    frame = frame[frame["name"].isin(exported_names)]
    if frame.empty:
        return {}
    frame["cls"], frame["num"] = classify_values(to_text(frame["val"]))

    out = {}
    for raw_name, g in frame.groupby("name", sort=False):
        if g["PID"].nunique() < k:
            continue
        formats = g["cls"].value_counts(normalize=True)
        entry = {
            "feature": consumed_feature(name, spec.name_col, raw_name, cfg),
            "rows": int(len(g)),
            "patients": int(g["PID"].nunique()),
            "formats": {c: round(float(formats.get(c, 0.0)), 4) for c in FORMAT_CLASSES},
        }
        other = g[g["cls"] == "other"]
        if len(other):
            shapes = vocab_counts(other["val"].map(mask_shape), other["PID"], k, top_n=5)
            entry["other_shapes"] = {s: v["rows"] for s, v in shapes["values"].items()}
        entry.update(_three_summaries(g, k))
        out[raw_name] = entry
    return out


def profile_table(name: str, df: pd.DataFrame, inputs: DatasetInputs, cfg: dict,
                  settings: dict, boundaries: Dict[int, str], horizon_min: int) -> dict:
    spec = TABLES[name]
    meta = inputs.metadata.get(name)
    dt_col = meta["dt_col"] if meta else None
    k = settings["min_cell"]
    n_patients = int(df["PID"].nunique()) if "PID" in df.columns else 0
    out = {
        "present": True,
        "windowed": name not in inputs.unwindowed,
        "rows": int(len(df)) if (n_patients >= k or len(df) == 0) else None,
        "schema": _schema(name, df, inputs, settings, dt_col),
    }
    if "PID" not in df.columns or df.empty:
        return out
    out["coverage"] = _coverage(df, inputs, settings, dt_col, boundaries)
    out["vocab"] = {
        col: _vocab(name, col, df, len(inputs.base), cfg, settings)
        for col in spec.vocab_cols if col in df.columns
    }
    if spec.name_col in df.columns and spec.value_col in df.columns:
        names = out["vocab"].get(spec.name_col, {}).get("values", {})
        ordered = sorted(names, key=lambda v: (names[v]["feature"] is None, -names[v]["patients"]))
        out["values"] = _values(name, df, inputs, cfg, settings, dt_col, horizon_min,
                                ordered[:settings["max_value_names"]])
    return out


# ============================================================================
# Features (after ASTRA's filters)
# ============================================================================

def _named_rows(concept: str, raw: pd.DataFrame, ews: Optional[pd.DataFrame], cfg: dict) -> Dict[str, int]:
    """Raw rows whose name maps to each filter-output feature."""
    counts: Dict[str, int] = {}

    def add(table, frame):
        col = TABLES[table].name_col
        if frame is None or col is None or col not in frame.columns:
            return
        for raw_name, n in frame[col].value_counts().items():
            target = raw_name
            if table == "EWS" and concept == "VitaleVaerdier":
                from astra.data.mappings import EWS_TO_VITAL_PARAMETRE
                target = EWS_TO_VITAL_PARAMETRE.get(raw_name)
                if target is None:
                    continue
                feats = feature_names_for_raw("VitaleVaerdier", target, cfg)
            else:
                feats = feature_names_for_raw(table, target, cfg)
            for feat in feats:
                counts[feat] = counts.get(feat, 0) + int(n)

    add(concept, raw)
    if concept == "VitaleVaerdier":
        add("EWS", ews)
    return counts


def profile_features(concept: str, windowed: Dict[str, pd.DataFrame], inputs: DatasetInputs,
                     cfg: dict, settings: dict, horizon_min: int, problems: list) -> dict:
    """Run the concept's filter on the data as delivered and after string
    normalisation, and summarise the output per model feature."""
    base, k = inputs.base, settings["min_cell"]
    n = len(base)
    delivered = run_filter(concept, windowed, base, normalise=False)
    normalised = run_filter(concept, windowed, base, normalise=True)
    out = {
        "rows_in": delivered["rows_in"],
        "as_delivered": {"status": delivered["status"], "error": delivered["error"],
                         "rows_out": None if delivered["df"] is None else int(len(delivered["df"]))},
        "normalised": {"status": normalised["status"], "error": normalised["error"],
                       "rows_out": None if normalised["df"] is None else int(len(normalised["df"]))},
    }
    for label, res in (("as_delivered", delivered), ("normalised", normalised)):
        if res["status"] == "error":
            problems.append({"stage": f"filter:{label}", "table": concept, **res["error"]})

    long = normalised["df"] if normalised["df"] is not None else delivered["df"]
    if long is None or long.empty or not {"PID", "FEATURE", "VALUE", "TIMESTAMP"} <= set(long.columns):
        return out
    long = long[["PID", "FEATURE", "VALUE", "TIMESTAMP"]].copy()
    dropped = {str(x) for x in (cfg.get("drop_features", {}).get(concept) or [])}

    if concept in cfg.get("dataset", {}).get("ts_cat_names", []):
        long = long[~long["VALUE"].astype(str).isin(dropped)]
        out["kind"] = "categorical"
        out["patients_any"] = safe_pair(long["PID"].nunique(), n, k)
        out["categories"] = vocab_counts(long["VALUE"], long["PID"], k, top_n=100)
        return out

    long = long[~long["FEATURE"].astype(str).isin(dropped)]
    ts, elapsed = _elapsed_minutes(long, base, "TIMESTAMP")
    long["ts"] = ts.to_numpy()
    long["num"] = pd.to_numeric(long["VALUE"], errors="coerce").to_numpy()
    long["in_horizon"] = (elapsed <= horizon_min).to_numpy()
    named = _named_rows(concept, windowed.get(concept), windowed.get("EWS"), cfg)

    out["kind"] = "numeric"
    features = {}
    for feat, g in long.groupby(long["FEATURE"].astype(str), sort=True):
        if g["PID"].nunique() < k:
            continue
        early = g[g["in_horizon"]]
        entry = {
            "named_rows": named.get(feat),
            "out_rows": int(len(g)),
            "numeric_rows": int(g["num"].notna().sum()),
            "patients": safe_pair(g["PID"].nunique(), n, k),
            "patients_in_horizon": safe_pair(early["PID"].nunique(), n, k),
        }
        entry.update(_three_summaries(early, k))
        features[feat] = entry
    out["features"] = features
    return out


def _invasive_monitoring(vitals: Optional[pd.DataFrame], n: int, min_cell: int) -> Optional[dict]:
    """Invasive-monitoring events derived from raw vital names (the
    ``InvasiveMonitoring`` concept that ``filter_vitals`` writes to disk)."""
    if vitals is None or "Vital_parametre" not in vitals.columns or "PID" not in vitals.columns:
        return None
    cat = vitals["Vital_parametre"].map(invasive_category)
    sel = cat.notna()
    return {
        "kind": "categorical",
        "patients_any": safe_pair(vitals.loc[sel, "PID"].nunique(), n, min_cell),
        "categories": vocab_counts(cat[sel], vitals.loc[sel, "PID"], min_cell, top_n=20),
    }


# ============================================================================
# Derived concepts
# ============================================================================

def profile_derived(inputs: DatasetInputs, settings: dict) -> dict:
    k, n = settings["min_cell"], len(inputs.base)
    pids = set(inputs.base["PID"])
    out = {}
    for name in DERIVED_CONCEPTS:
        df = inputs.derived.get(name)
        if df is None:
            out[name] = {"present": False}
            continue
        df = df[df["PID"].isin(pids)]
        entry = {"present": True, "patients_any": safe_pair(df["PID"].nunique(), n, k)}
        numeric = pd.to_numeric(df["VALUE"], errors="coerce")
        if numeric.notna().any():
            entry["summary"] = numeric_summary(
                numeric.groupby(df["PID"]).max().to_numpy(), None, k)
        else:
            entry["categories"] = vocab_counts(df["VALUE"], df["PID"], k, top_n=20)
        out[name] = entry
    return out


# ============================================================================
# Entry point
# ============================================================================

def profile_dataset(inputs: DatasetInputs, cfg: dict, label: str) -> dict:
    """Profile one dataset.

    Args:
        inputs: cohort and tables, from
            :func:`astra.datacheck.loaders.load_historic` or
            :func:`astra.datacheck.loaders.build_realtime_inputs`.
        cfg: ASTRA config (``astra.utils.cfg``).
        label: name of this profile, shown in reports.

    Returns:
        JSON-serialisable profile dict. Contains no identifiers, free text or
        counts below ``data_comparison.min_cell``.
    """
    from astra.evaluation.utils import _parse_timedelta_to_minutes, get_bin_boundaries_minutes

    settings = get_settings(cfg)
    horizon = settings["primary_horizon"]
    if horizon not in cfg["bin_intervals"]:
        raise ValueError(
            f"data_comparison.primary_horizon='{horizon}' must be one of the "
            f"bin_intervals boundaries: {[b for b in cfg['bin_intervals'] if b != 'end']}"
        )
    horizon_min = _parse_timedelta_to_minutes(horizon)
    active = set(get_bin_boundaries_minutes(
        {"bin_intervals": cfg["bin_intervals"], "bin_freq_include": cfg.get("bin_freq_include")}))
    boundaries = {_parse_timedelta_to_minutes(key): key for key in cfg["bin_intervals"]
                  if key != "end" and _parse_timedelta_to_minutes(key) in active}

    base = inputs.base
    starts = pd.to_datetime(base["start"])
    problems: list = []
    profile = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "label": label,
            "side": inputs.side,
            "cohort_level": inputs.cohort_level,
            "created": date.today().isoformat(),
            "git_sha": _git_sha(),
            "config": {
                "bin_intervals": dict(cfg["bin_intervals"]),
                "exclusion": cfg.get("dataset", {}).get("exclusion"),
                **{key: settings[key] for key in ("min_cell", "min_cohort", "primary_horizon")},
            },
            "contract": {name: [m["dt_col"], m["offset"]] for name, m in inputs.metadata.items()
                         if name in TABLES},
            "period_months": [starts.min().strftime("%Y-%m"), starts.max().strftime("%Y-%m")],
            "as_of_month": None if inputs.as_of is None else pd.Timestamp(inputs.as_of).strftime("%Y-%m"),
            "unwindowed": sorted(inputs.unwindowed),
            **inputs.extra_meta,
        },
        "cohort": profile_cohort(inputs, cfg, settings),
        "tables": {},
        "features": {},
        "derived": profile_derived(inputs, settings),
        "problems": problems,
    }

    with side_effect_free_filters(cfg):
        for name in TABLES:
            try:
                df = inputs.table(name)
            except Exception as exc:
                problems.append({"stage": "load", "table": name, **describe_exception(exc)})
                df = None
            if df is None:
                profile["tables"][name] = {"present": False}
                continue
            logger.info("Profiling %s (%d rows)", name, len(df))
            try:
                profile["tables"][name] = profile_table(
                    name, df, inputs, cfg, settings, boundaries, horizon_min)
            except Exception as exc:
                problems.append({"stage": "table", "table": name, **describe_exception(exc)})
                profile["tables"][name] = {"present": True, "failed": True}
                logger.warning("Profiling %s failed: %s", name, type(exc).__name__)

            if name in FILTERED_CONCEPTS:
                windowed = {name: df}
                if name == "VitaleVaerdier":
                    try:
                        ews = inputs.table("EWS")
                    except Exception:
                        ews = None
                    if ews is not None:
                        windowed["EWS"] = ews
                    profile["features"]["InvasiveMonitoring"] = _invasive_monitoring(
                        df, len(base), settings["min_cell"])
                try:
                    profile["features"][name] = profile_features(
                        name, windowed, inputs, cfg, settings, horizon_min, problems)
                except Exception as exc:
                    problems.append({"stage": "features", "table": name, **describe_exception(exc)})
                    logger.warning("Feature profile for %s failed: %s", name, type(exc).__name__)
            del df

    for concept in FILTERED_CONCEPTS:
        profile["features"].setdefault(concept, {"rows_in": 0, "as_delivered": {"status": "absent"},
                                                 "normalised": {"status": "absent"}})
    return profile

"""Compare two profiles and flag the differences.

:func:`compare_profiles` takes a *reference* profile (historic) and a
*candidate* profile (realtime) and returns a tidy findings table. It needs
only numpy and pandas and no patient data.

Flags, most to least urgent:

- ``severe`` / ``warning`` — the difference passes its threshold *and* is
  larger than sampling noise for the two cohort sizes.
- ``inconclusive`` — past the threshold, but within sampling noise.
- ``insufficient`` — too few candidate patients to say anything.
- ``within_range`` — would be flagged, but no larger than the difference
  between the reference and one of the *context* profiles (for example
  single historic years).
- ``info`` — reported for the record; never needs action by itself.
- ``ok``.

The two profiles need not cover the same calendar period. When they do not,
a difference can be a curation difference or a real change over time; the
comparison cannot tell which. Context profiles help: ``context_latest`` shows
each item's value in the most recent context profile, so a reader can see
whether the candidate continues where the reference side ended.

Thresholds are in :data:`DEFAULT_THRESHOLDS` and can be overridden through
``data_comparison.thresholds`` in ``configs/defaults.yaml``.
"""

import difflib
import math
import re
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from astra.datacheck import sketch

FLAG_ORDER = ["severe", "warning", "inconclusive", "insufficient", "within_range", "info", "ok"]
COLUMNS = ["flag", "section", "table", "item", "metric", "reference", "candidate",
           "difference", "note", "summary_path"]

DEFAULT_THRESHOLDS = {
    "alpha": 0.001,                   # per-check noise level; strict because one run
                                      # makes several hundred checks
    "min_patients_for_flag": 30,      # fewer candidate patients -> "insufficient"
    "coverage_warn": 0.10,            # absolute difference in a patient share
    "coverage_severe": 0.25,
    "share_ratio_warn": 0.80,         # candidate/reference share (or its inverse)
    "share_ratio_severe": 0.50,
    "psi_warn": 0.10,
    "psi_severe": 0.25,
    "null_rate_warn": 0.02,           # absolute difference in a column's null rate
    "null_rate_severe": 0.20,
    "ts_unparseable_warn": 0.001,
    "ts_unparseable_severe": 0.01,
    "midnight_warn": 0.20,            # increase in share of timestamps at 00:00:00
    "midnight_severe": 0.80,
    "hour_shift_min_gain": 0.05,      # drop in hour-of-day distance achieved by a shift
    "format_warn": 0.05,              # change in share of a value format
    "format_severe": 0.50,
    "yield_ratio_warn": 0.80,         # candidate/reference filter yield
    "yield_ratio_severe": 0.50,
    "rename_similarity": 0.60,
}

# Table and description of derived concepts, duplicated from contract.py so
# that this module does not import astra.utils (compare must run anywhere).
_IF_ABSENT = {
    "PatientInfo": "Fatal per patient: no AGE or SEX.",
    "ADTHaendelser": "Fatal per patient: no trajectory can be built.",
    "Procedurer": "Not a model input. The cohort then comes from supplied trauma receptions or, "
                  "failing that, each patient's first admission in the period (see the cohort table).",
    "VitaleVaerdier": "All vitals channels empty; HEIGHT/WEIGHT missing; no invasive-monitoring events.",
    "Labsvar": "Lab channels (lactate, haemoglobin, base excess, leukocytes, TEG) empty.",
    "Medicin": "All medication channels zero.",
    "ITAOversigtsrapport": "GCS only from notes (if Notater is present), otherwise empty.",
    "EWS": "EWS score channel empty, and vitals lose the EWS-sourced measurements.",
    "Notater": "No ISS from notes, no GCS from notes, no cardiac-arrest or intubation events; "
               "the trauma-keyword cohort rule cannot be applied.",
    "Diagnoser": "ASMT_ELIX silently becomes 0.0 (not marked missing); no computed ISS.",
    "ISS_notes": "Channel ISS_notes_max stays empty.",
    "ISS_computed": "Channel ISS_computed_max stays empty.",
    "Events": "Cardiac-arrest and intubation event channels stay empty.",
}
_NOT_MODEL_INPUT = {"Procedurer"}


# ============================================================================
# Findings collector
# ============================================================================

class _Findings:
    def __init__(self):
        self.rows: List[dict] = []

    def add(self, flag, section, table, item, metric, reference=None, candidate=None,
            difference=None, note="", summary_path=None):
        def tidy(x):
            if isinstance(x, (float, np.floating)):
                return None if not np.isfinite(x) else round(float(x), 4)
            if isinstance(x, (np.integer,)):
                return int(x)
            return x
        self.rows.append({
            "flag": flag, "section": section, "table": table, "item": item, "metric": metric,
            "reference": tidy(reference), "candidate": tidy(candidate),
            "difference": tidy(difference), "note": note, "summary_path": summary_path,
        })

    def frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=COLUMNS)
        df["flag"] = pd.Categorical(df["flag"], categories=FLAG_ORDER, ordered=True)
        df = df.sort_values(["flag", "section", "table", "item", "metric"], kind="stable")
        df["flag"] = df["flag"].astype(str)
        return df.reset_index(drop=True)


# ============================================================================
# Building blocks
# ============================================================================

def _capped(flag: str, cap: Optional[str]) -> str:
    """Limit an actionable flag to ``cap`` (used for tables and raw names the
    model does not read)."""
    if not cap or flag not in ("severe", "warning", "inconclusive"):
        return flag
    return flag if FLAG_ORDER.index(flag) >= FLAG_ORDER.index(cap) else cap


def _k(pair: Optional[dict], min_cell: int) -> Optional[float]:
    """Numerator of a ``safe_pair``; a suppressed one is taken as mid-range."""
    if not pair or pair.get("n") is None:
        return None
    return (min_cell / 2) if pair.get("k") is None else float(pair["k"])


def _proportion_flag(k_r, n_r, k_c, n_c, th: dict, warn=None, severe=None):
    """Compare two proportions. Returns ``(flag, share_r, share_c, diff, note)``."""
    warn = th["coverage_warn"] if warn is None else warn
    severe = th["coverage_severe"] if severe is None else severe
    if None in (k_r, n_r, k_c, n_c) or not n_r or not n_c:
        return "insufficient", None, None, None, "not available on both sides"
    diff, lo, hi = sketch.newcombe_diff(k_r, n_r, k_c, n_c, z=_z(th))
    share_r, share_c = k_r / n_r, k_c / n_c
    note = f"{1 - th['alpha']:.1%} CI of difference [{lo:+.3f}, {hi:+.3f}]"
    if n_c < th["min_patients_for_flag"]:
        return "insufficient", share_r, share_c, diff, f"only {int(n_c)} candidate patients"
    if abs(diff) < warn:
        return "ok", share_r, share_c, diff, note
    if lo <= 0 <= hi:
        return "inconclusive", share_r, share_c, diff, note
    return ("severe" if abs(diff) >= severe else "warning"), share_r, share_c, diff, note


def _z(th: dict) -> float:
    return NormalDist().inv_cdf(1 - th["alpha"] / 2)


def _ratio_flag(share_r, share_c, th: dict, warn_key="share_ratio_warn",
                severe_key="share_ratio_severe") -> str:
    if not share_r or share_c is None:
        return "info"
    ratio = share_c / share_r
    ratio = min(ratio, 1 / ratio) if ratio > 0 else 0.0
    if ratio < th[severe_key]:
        return "severe"
    if ratio < th[warn_key]:
        return "warning"
    return "ok"


def compare_distribution(ref: Optional[dict], cand: Optional[dict], th: dict) -> dict:
    """PSI and companions for two numeric summaries.

    Returns ``{"flag", "psi", "tvd", "ks", "floor", "median_ref",
    "median_cand", "shift", "note"}``.
    """
    out = {"flag": "insufficient", "psi": None, "tvd": None, "ks": None, "floor": None,
           "median_ref": sketch.quantile(ref, 0.5) if sketch.is_usable(ref) else None,
           "median_cand": sketch.quantile(cand, 0.5) if sketch.is_usable(cand) else None,
           "shift": None, "note": ""}
    if not sketch.is_usable(ref) or not sketch.is_usable(cand):
        out["note"] = "no usable summary on one side (empty or too few patients)"
        return out
    aligned = sketch.align(ref, cand)
    r, c, _ = aligned
    n_r, n_c = ref["n_patients"], cand["n_patients"]
    out["shift"] = sketch.median_shift(ref, cand)
    hint = sketch.rescale_hint(ref, cand)
    hint_note = ""
    if hint is not None:
        factor, label = hint
        hint_note = f"looks rescaled by x{factor:.3g}" + (f" ({label})" if label else "")
    notes = []
    if len(r) < 2 and [c[:2] for c in ref["cells"]] == [c[:2] for c in cand["cells"]]:
        out["flag"] = "ok"                      # both sit in the same single cell
        out["note"] = "no variation on either side"
        return out
    if len(r) < 2:
        enough = n_c >= th["min_patients_for_flag"]
        out["flag"] = "severe" if (hint is not None and enough) else "inconclusive"
        notes.append(hint_note)
        notes.append("the two distributions share no bin edge: they barely overlap, or are too "
                     "coarse to compare")
        out["note"] = "; ".join(x for x in notes if x)
        return out
    out["psi"] = sketch.psi(r, c)
    out["tvd"] = sketch.tvd(r, c)
    out["ks"] = sketch.ks(r, c)
    out["floor"] = sketch.psi_noise_floor(len(r), n_r, n_c, th["alpha"])
    notes.append(f"{len(r)} shared bins, noise floor {out['floor']:.3f}")
    if n_c < th["min_patients_for_flag"]:
        out["flag"] = "insufficient"
        notes.append(f"only {n_c} candidate patients")
    elif out["psi"] >= th["psi_warn"] and out["psi"] > out["floor"]:
        out["flag"] = "severe" if out["psi"] >= th["psi_severe"] else "warning"
    elif out["psi"] >= th["psi_warn"]:
        out["flag"] = "inconclusive"
    else:
        out["flag"] = "ok"
    if out["flag"] in ("severe", "warning"):
        notes.insert(0, hint_note)
    out["note"] = "; ".join(x for x in notes if x)
    return out


def _add_distribution(f: _Findings, section, table, item, ref, cand, th, path, cap=None,
                      extra_note="") -> str:
    """Add a PSI finding; returns the flag before capping."""
    res = compare_distribution(ref, cand, th)
    flag = _capped(res["flag"], cap)
    med = ""
    if res["median_ref"] is not None and res["median_cand"] is not None:
        med = f"median {res['median_ref']:.4g} -> {res['median_cand']:.4g}; "
    if res["flag"] not in ("severe", "warning"):
        extra_note = ""
    f.add(flag, section, table, item, "psi", res["median_ref"], res["median_cand"],
          res["psi"], med + res["note"] + extra_note, summary_path=path)
    return res["flag"]


def _norm_name(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s).casefold())


def period_gap_months(reference: dict, candidate: dict) -> Optional[int]:
    """Whole months between the two admission periods; 0 when they overlap."""
    try:
        r0, r1 = (pd.Period(m, freq="M") for m in reference["meta"]["period_months"])
        c0, c1 = (pd.Period(m, freq="M") for m in candidate["meta"]["period_months"])
    except (KeyError, TypeError, ValueError):
        return None
    if c0 > r1:
        return (c0 - r1).n
    if r0 > c1:
        return (r0 - c1).n
    return 0


def _vocab_share(entry: Optional[dict], n: int, min_cell: int) -> Optional[float]:
    if entry is None or not n:
        return None
    patients = entry.get("patients")
    return (min_cell / 2 if patients is None else patients) / n


# ============================================================================
# Sections
# ============================================================================

def _compare_cohort(f: _Findings, ref: dict, cand: dict, th: dict, k: int):
    rc, cc = ref["cohort"], cand["cohort"]
    n_r, n_c = rc["n"], cc["n"]
    f.add("info", "cohort", "", "admissions", "n", n_r, n_c, None,
          "admitted {} to {} (reference) and {} to {} (candidate)".format(
              *ref["meta"]["period_months"], *cand["meta"]["period_months"]))
    gap = period_gap_months(ref, cand)
    if gap:
        f.add("info", "cohort", "", "time between the two periods", "months",
              ref["meta"]["period_months"][1], cand["meta"]["period_months"][0], gap,
              "the periods do not overlap: every difference below is either a curation "
              "difference or a real change over time, and this comparison cannot tell which")
    if ref["meta"]["cohort_level"] != cand["meta"]["cohort_level"]:
        f.add("warning", "cohort", "", "cohort definition", "level",
              ref["meta"]["cohort_level"], cand["meta"]["cohort_level"], None,
              "the two profiles use different inclusion rules; every other difference "
              "is confounded by this" + (
                  ". 'first_admission' takes each patient's first admission in the period instead "
                  "of the admission around the trauma call: supply the trauma receptions to remove "
                  "this difference" if "first_admission" in (ref["meta"]["cohort_level"],
                                                             cand["meta"]["cohort_level"]) else ""))
    if ref["meta"]["config"].get("primary_horizon") != cand["meta"]["config"].get("primary_horizon"):
        f.add("warning", "cohort", "", "value horizon", "primary_horizon",
              ref["meta"]["config"].get("primary_horizon"),
              cand["meta"]["config"].get("primary_horizon"), None,
              "value distributions were computed over different time horizons")

    fr, fc = rc["funnel"], cc["funnel"]
    for key in sorted(set(fr) | set(fc)):
        f.add("info", "cohort", "", f"funnel: {key}", "count", fr.get(key), fc.get(key))
    if fr.get("trauma_calls") and fc.get("trauma_calls"):
        flag, s_r, s_c, diff, note = _proportion_flag(
            fr.get("matched"), fr["trauma_calls"], fc.get("matched"), fc["trauma_calls"], th)
        f.add(flag, "cohort", "", "trauma calls matched to an admission", "share",
              s_r, s_c, diff, note)

    def monthly(c):
        # The first and last month of a period are usually partial (a feed
        # that starts or is extracted mid-month), which matters when the
        # period is only a few months long.
        months = sorted(c["per_month"])
        if len(months) >= 3:
            months = months[1:-1]
        counts = [c["per_month"][m] for m in months if c["per_month"][m] is not None]
        return float(np.mean(counts)) if counts else None
    m_r, m_c = monthly(rc), monthly(cc)
    flag = _ratio_flag(m_r, m_c, th) if (m_r and m_c) else "info"
    flag = "warning" if flag == "severe" else flag      # a cohort signal, not a model input
    f.add(flag, "cohort", "", "admissions per month", "mean", m_r, m_c,
          None if not (m_r and m_c) else m_c / m_r,
          "difference column is the ratio (first and last month of each period left out as "
          "possibly partial); a low ratio suggests trauma calls are missing or coded later "
          "in the candidate feed")

    for key, label in (("deceased_30d", "30-day mortality (known outcomes)"),
                       ("with_death_date", "has a death date"),
                       ("censored", "still admitted at extraction"),
                       ("preexisting_diagnosis", "has a diagnosis noted before admission")):
        pr, pc = rc.get(key), cc.get(key)
        if pr is None and pc is None:
            continue
        if pr is None or pc is None:
            f.add("info", "cohort", "", label, "share", None if pr is None else "available",
                  None if pc is None else "available", None, "available on one side only")
            continue
        flag, s_r, s_c, diff, note = _proportion_flag(_k(pr, k), pr.get("n"), _k(pc, k), pc.get("n"), th)
        if key == "censored":
            flag = "info"
        if key == "preexisting_diagnosis" and flag in ("severe", "warning"):
            note += "; feeds ASMT_ELIX — a shorter diagnosis history lowers the comorbidity score"
        f.add(flag, "cohort", "", label, "share", s_r, s_c, diff, note)

    statics = sorted(set(rc["statics"]) | set(cc["statics"]))
    for col in statics:
        sr, sc = rc["statics"].get(col, {}), cc["statics"].get(col, {})
        if not sr.get("available") or not sc.get("available"):
            if sr.get("available") != sc.get("available"):
                f.add("info", "statics", "", col, "available", bool(sr.get("available")),
                      bool(sc.get("available")), None, "computed on one side only")
            continue
        flag, s_r, s_c, diff, note = _proportion_flag(
            _k(sr["missing"], k), sr["missing"]["n"], _k(sc["missing"], k), sc["missing"]["n"], th)
        f.add(flag, "statics", "", col, "missing share", s_r, s_c, diff, note)
        if sr["kind"] == "numeric":
            _add_distribution(f, "statics", "", col, sr["summary"], sc["summary"], th,
                              f"cohort/statics/{col}/summary")
        else:
            _compare_categories(f, "statics", "", col, sr["vocab"], sc["vocab"], n_r, n_c, th, k)


def _compare_categories(f: _Findings, section, table, item, ref_vocab, cand_vocab,
                        n_r, n_c, th, k, only_consumed=False, cap=None):
    """Per-value patient shares of two vocabularies."""
    rv, cv = ref_vocab.get("values", {}), cand_vocab.get("values", {})
    for value in sorted(set(rv) | set(cv)):
        er, ec = rv.get(value), cv.get(value)
        consumed = (er or ec or {}).get("feature") is not None
        if only_consumed and not consumed:
            continue
        s_r, s_c = _vocab_share(er, n_r, k), _vocab_share(ec, n_c, k)
        feature = (er or ec).get("feature")
        label = f"{item}: {value}" + (f" -> {feature}" if feature else "")
        if er is not None and ec is None:
            expected = n_c * s_r
            if n_c < th["min_patients_for_flag"] or expected < -math.log(th["alpha"]):
                flag, note = "insufficient", f"absent, but only {expected:.1f} candidate patients expected"
            else:
                flag = "severe" if (consumed or not only_consumed) else "info"
                note = f"absent in candidate; {expected:.0f} patients expected at the reference rate"
                if cand_vocab.get("other"):
                    note += " (may be among values pooled for privacy)"
            f.add(_capped(flag, cap),
                  section, table, label, "patient share", s_r, 0.0, -s_r, note)
            continue
        if er is None:
            f.add("info", section, table, label, "patient share", 0.0, s_c, s_c,
                  "present only in candidate")
            continue
        flag_p, _, _, diff, note = _proportion_flag(s_r * n_r, n_r, s_c * n_c, n_c, th)
        flag_r = _ratio_flag(s_r, s_c, th)
        flag = flag_p
        if flag_p in ("ok",) and flag_r in ("severe", "warning"):
            # a rare value can halve without moving the absolute share much
            lo_hi = sketch.newcombe_diff(s_r * n_r, n_r, s_c * n_c, n_c, z=_z(th))
            flag = flag_r if not (lo_hi[1] <= 0 <= lo_hi[2]) else "inconclusive"
        if cap and flag in ("severe", "warning", "inconclusive"):
            flag = cap
        f.add(flag, section, table, label, "patient share", s_r, s_c, diff, note)


def _suggest_renames(f: _Findings, table, col, ref_vocab, cand_vocab, ref_values, cand_values, th):
    """For consumed names missing in the candidate, look for candidate-only
    names that are spelled alike or carry a matching value distribution."""
    rv, cv = ref_vocab.get("values", {}), cand_vocab.get("values", {})
    missing = [v for v, e in rv.items() if e.get("feature") is not None and v not in cv]
    new = [v for v in cv if v not in rv]
    for m in missing:
        best = None
        for cand_name in new:
            sim = difflib.SequenceMatcher(None, _norm_name(m), _norm_name(cand_name)).ratio()
            dist = None
            a = (ref_values or {}).get(m, {}).get("rows")
            b = (cand_values or {}).get(cand_name, {}).get("rows")
            if sketch.is_usable(a) and sketch.is_usable(b):
                r, c, _ = sketch.align(a, b)
                dist = sketch.tvd(r, c) if len(r) >= 2 else None
            score = sim + (0.5 * (1 - dist) if dist is not None else 0.0)
            if sim >= th["rename_similarity"] or (dist is not None and dist < 0.15):
                if best is None or score > best[0]:
                    best = (score, cand_name, sim, dist)
        if best is not None:
            _, cand_name, sim, dist = best
            note = f"name similarity {sim:.2f}"
            if dist is not None:
                note += f", value distributions differ by TVD {dist:.2f}"
            f.add("warning", "vocabulary", table, f"{col}: {m} -> {rv[m].get('feature')}",
                  "possible rename", m, cand_name, None,
                  note + "; if this is the same parameter, add the new name to astra/data/mappings.py "
                         "or map it back in the feed")


def _compare_table(f: _Findings, name: str, rt: dict, ct: dict, ref: dict, cand: dict,
                   th: dict, k: int):
    n_r, n_c = ref["cohort"]["n"], cand["cohort"]["n"]
    cap = "info" if name in _NOT_MODEL_INPUT else None
    r_present, c_present = rt.get("present", False), ct.get("present", False)
    if not r_present and not c_present:
        return
    if r_present and not c_present:
        f.add(_capped("severe", cap), "tables", name, "table", "present", True, False, None,
              "not delivered in candidate. " + _IF_ABSENT.get(name, ""))
        return
    if c_present and not r_present:
        f.add("info", "tables", name, "table", "present", False, True, None,
              "present only in candidate")
        return
    if rt.get("failed") or ct.get("failed"):
        f.add("warning", "tables", name, "table", "profiled", not rt.get("failed"),
              not ct.get("failed"), None, "profiling this table failed; see the profile's 'problems'")
        return

    # ---- schema ------------------------------------------------------------
    rs, cs = rt["schema"], ct["schema"]
    for col in cs["missing_cols"]:
        in_ref = col not in rs["missing_cols"]
        f.add("severe" if in_ref and cap is None else "info", "schema", name, col,
              "column present", in_ref, False, None,
              "contract column missing in candidate" + ("" if in_ref else " and in reference"))
    for col in sorted(set(rs["columns"]) & set(cs["columns"])):
        rc_, cc_ = rs["columns"][col], cs["columns"][col]
        if rc_["null_rate"] is not None and cc_["null_rate"] is not None:
            # Rows of one patient are not independent, so the number of
            # patients with rows is used as the sample size.
            pn_r = (rt.get("coverage") or {}).get("patients_any", {}).get("k") or 0
            pn_c = (ct.get("coverage") or {}).get("patients_any", {}).get("k") or 0
            flag, _, _, diff, note = _proportion_flag(
                rc_["null_rate"] * pn_r, pn_r, cc_["null_rate"] * pn_c, pn_c, th,
                warn=th["null_rate_warn"], severe=th["null_rate_severe"])
            f.add(_capped(flag, cap), "schema", name, col, "null rate",
                  rc_["null_rate"], cc_["null_rate"], diff, note)
        top_r = max(rc_["types"], key=rc_["types"].get) if rc_["types"] else None
        top_c = max(cc_["types"], key=cc_["types"].get) if cc_["types"] else None
        if top_r != top_c:
            f.add("info", "schema", name, col, "value type", top_r, top_c, None,
                  "stored type differs; whether it matters is decided by the filter outcome "
                  "under 'features'")
        elif len(cc_["types"]) > 1 and len(rc_["types"]) == 1:
            f.add("info", "schema", name, col, "value type", top_r,
                  ", ".join(f"{t} {s:.0%}" for t, s in cc_["types"].items()), None,
                  "mixed types in candidate")

    rts, cts = rs.get("ts", {}), cs.get("ts", {})
    unparse = cts.get("ts_unparseable")
    if unparse is not None:
        flag = ("severe" if unparse >= th["ts_unparseable_severe"]
                else "warning" if unparse >= th["ts_unparseable_warn"] else "ok")
        f.add(_capped(flag, cap), "schema", name, "timestamp", "unparseable share",
              rts.get("ts_unparseable"), unparse, None,
              "rows with an unparseable timestamp fall outside every admission window and are lost")
    if cts.get("tz_aware"):
        f.add("warning", "schema", name, "timestamp", "timezone-aware", rts.get("tz_aware"), True,
              None, "the pipeline expects naive local (Europe/Copenhagen) timestamps")
    if rts.get("midnight_share") is not None and cts.get("midnight_share") is not None:
        diff = cts["midnight_share"] - rts["midnight_share"]
        flag = ("severe" if diff >= th["midnight_severe"]
                else "warning" if diff >= th["midnight_warn"] else "ok")
        f.add(_capped(flag, cap), "schema", name, "timestamp",
              "share at exactly midnight", rts["midnight_share"], cts["midnight_share"], diff,
              "a high share means timestamps carry a date but no time of day")
    if rts.get("hour_hist") and cts.get("hour_hist"):
        shift, gain = sketch.circular_shift(rts["hour_hist"], cts["hour_hist"])
        flagged = shift != 0 and gain >= th["hour_shift_min_gain"]
        f.add((cap or "severe") if flagged else "ok", "schema", name, "timestamp",
              "hour-of-day shift (h)", 0, shift, shift,
              f"shifting the candidate by {-shift:+d} h reduces the hour-of-day distance by {gain:.3f}"
              + ("; typical of a UTC/local-time difference" if flagged else ""))
    dup = cts.get("duplicate_rows")
    if dup:
        f.add("info", "schema", name, "rows", "exact duplicate share", rts.get("duplicate_rows"), dup,
              None, "removed by the pipeline's window filter")
    if not ct.get("windowed", True):
        f.add("warning", "schema", name, "rows", "limited to admission window", True, False, None,
              "the timestamp column is missing, so rows could not be limited to the admission")

    # ---- coverage ----------------------------------------------------------
    rcov, ccov = rt.get("coverage"), ct.get("coverage")
    if rcov and ccov:
        pr, pc = rcov["patients_any"], ccov["patients_any"]
        flag, s_r, s_c, diff, note = _proportion_flag(_k(pr, k), pr["n"], _k(pc, k), pc["n"], th)
        f.add(_capped(flag, cap),
              "coverage", name, "patients with any row", "share", s_r, s_c, diff, note)
        cwin = {w["upto"]: w for w in ccov.get("by_window", [])}
        for w in rcov.get("by_window", []):
            cw = cwin.get(w["upto"])
            if cw is None:
                continue
            flag, s_r, s_c, diff, note = _proportion_flag(_k(w, k), w["n"], _k(cw, k), cw["n"], th)
            f.add(_capped(flag, cap),
                  "coverage", name, f"patients with a row, window up to {w['upto']}", "share",
                  s_r, s_c, diff, note + "; among admissions still running when the window opens")
        for key, label in (("rows_per_patient", "rows per patient"),
                           ("hours_to_first", "hours from admission to first row")):
            if key in rcov and key in ccov:
                _add_distribution(f, "coverage", name, label, rcov[key], ccov[key], th,
                                  f"tables/{name}/coverage/{key}", cap=cap)

    # ---- vocabulary --------------------------------------------------------
    for col in sorted(set(rt.get("vocab", {})) & set(ct.get("vocab", {}))):
        rvoc, cvoc = rt["vocab"][col], ct["vocab"][col]
        _compare_categories(f, "vocabulary", name, col, rvoc, cvoc, n_r, n_c, th, k,
                            only_consumed=True, cap=cap)
        _suggest_renames(f, name, col, rvoc, cvoc, rt.get("values"), ct.get("values"), th)
        only_c = [v for v in cvoc["values"] if v not in rvoc["values"]]
        only_r = [v for v, e in rvoc["values"].items()
                  if v not in cvoc["values"] and e.get("feature") is None]
        if only_c or only_r:
            f.add("info", "vocabulary", name, col, "values on one side only",
                  len(only_r), len(only_c), None,
                  "not used by the model. Candidate-only examples: " + ", ".join(sorted(only_c)[:8]))
        if rvoc.get("consumed_rows") is not None and cvoc.get("consumed_rows") is not None:
            diff = cvoc["consumed_rows"] - rvoc["consumed_rows"]
            flag = ("severe" if abs(diff) >= th["coverage_severe"]
                    else "warning" if abs(diff) >= th["coverage_warn"] else "ok")
            f.add(_capped(flag, cap), "vocabulary", name, col,
                  "share of rows the model uses", rvoc["consumed_rows"], cvoc["consumed_rows"], diff)

    # ---- raw values --------------------------------------------------------
    rvals, cvals = rt.get("values") or {}, ct.get("values") or {}
    for raw_name in sorted(set(rvals) & set(cvals)):
        er, ec = rvals[raw_name], cvals[raw_name]
        consumed = er.get("feature") is not None
        value_cap = cap or (None if consumed else "info")
        worst_cls, worst = None, 0.0
        for cls in er["formats"]:
            d = ec["formats"].get(cls, 0.0) - er["formats"][cls]
            if abs(d) > abs(worst):
                worst_cls, worst = cls, d
        flag = ("severe" if abs(worst) >= th["format_severe"]
                else "warning" if abs(worst) >= th["format_warn"] else "ok")
        if value_cap and flag != "ok":
            flag = value_cap
        note = ""
        if ec.get("other_shapes"):
            note = "unrecognised candidate shapes: " + ", ".join(list(ec["other_shapes"])[:5])
        f.add(flag, "values", name, raw_name, f"format share: {worst_cls}",
              er["formats"].get(worst_cls) if worst_cls else None,
              ec["formats"].get(worst_cls) if worst_cls else None, worst, note)
        _add_distribution(f, "values", name, raw_name, er.get("patient_median"),
                          ec.get("patient_median"), th,
                          f"tables/{name}/values/{raw_name}/patient_median", cap=value_cap)


def _compare_features(f: _Findings, concept: str, rf: Optional[dict], cf: Optional[dict],
                      ref: dict, cand: dict, th: dict, k: int):
    if not rf or not cf:
        return
    n_r, n_c = ref["cohort"]["n"], cand["cohort"]["n"]
    for run, label in (("as_delivered", "filter on data as delivered"),
                       ("normalised", "filter after text normalisation")):
        r_run, c_run = rf.get(run) or {}, cf.get(run) or {}
        if c_run.get("status") == "error":
            err = c_run.get("error") or {}
            f.add("severe", "features", concept, label, "status", r_run.get("status"), "error", None,
                  f"ASTRA's {concept} filter raises {err.get('exc_type')} at {err.get('where')}"
                  + (" on the candidate data as delivered: the pipeline would crash, usually "
                     "because a value column is not text" if run == "as_delivered"
                     else " even after converting values to text"))
        elif r_run.get("status") == "error":
            f.add("warning", "features", concept, label, "status", "error", c_run.get("status"),
                  None, "the filter fails on the reference data")
    c_del, c_norm = (cf.get("as_delivered") or {}), (cf.get("normalised") or {})
    if c_del.get("rows_out") is not None and c_norm.get("rows_out"):
        ratio = c_del["rows_out"] / c_norm["rows_out"]
        flag = ("severe" if ratio < th["yield_ratio_severe"]
                else "warning" if ratio < 0.98 else "ok")
        f.add(flag, "features", concept, "rows kept as delivered vs after text normalisation",
              "ratio", None, ratio, None,
              "below 1 means rows are silently dropped because of how values are typed")

    if rf.get("kind") == "categorical" and cf.get("kind") == "categorical":
        pr, pc = rf["patients_any"], cf["patients_any"]
        flag, s_r, s_c, diff, note = _proportion_flag(_k(pr, k), pr["n"], _k(pc, k), pc["n"], th)
        f.add(flag, "features", concept, "patients with any event", "share", s_r, s_c, diff, note)
        _compare_categories(f, "features", concept, "category", rf["categories"], cf["categories"],
                            n_r, n_c, th, k)
        return
    if rf.get("kind") != "numeric":
        return
    r_feats, c_feats = rf.get("features", {}), (cf.get("features") or {})
    for feat in sorted(set(r_feats) | set(c_feats)):
        er, ec = r_feats.get(feat), c_feats.get(feat)
        if er is None:
            f.add("info", "features", concept, feat, "present", False, True, None,
                  "feature present only in candidate")
            continue
        pr = er["patients"]
        s_r = (_k(pr, k) or 0) / pr["n"] if pr.get("n") else None
        if ec is None:
            expected = (s_r or 0) * n_c
            sure = n_c >= th["min_patients_for_flag"] and expected >= -math.log(th["alpha"])
            f.add("severe" if sure else "insufficient", "features", concept, feat,
                  "patient share", s_r, 0.0, None if s_r is None else -s_r,
                  f"model feature absent in candidate; {expected:.0f} patients expected")
            continue
        pc = ec["patients"]
        flag, s_r, s_c, diff, note = _proportion_flag(_k(pr, k), pr["n"], _k(pc, k), pc["n"], th)
        f.add(flag, "features", concept, feat, "patient share", s_r, s_c, diff, note)

        def yield_(e):
            return e["out_rows"] / e["named_rows"] if e.get("named_rows") else None
        y_r, y_c = yield_(er), yield_(ec)
        if y_r and y_c is not None:
            ratio = y_c / y_r
            flag = ("severe" if ratio < th["yield_ratio_severe"]
                    else "warning" if ratio < th["yield_ratio_warn"] else "ok")
            f.add(flag, "features", concept, feat, "filter yield (rows out / rows named)",
                  y_r, y_c, ratio,
                  "difference column is the ratio; a low ratio means values are rejected "
                  "(unit, format or bounds)")
        p_r = er["numeric_rows"] / er["out_rows"] if er["out_rows"] else None
        p_c = ec["numeric_rows"] / ec["out_rows"] if ec["out_rows"] else None
        if p_r is not None and p_c is not None:
            diff = p_c - p_r
            flag = ("severe" if diff <= -th["format_severe"]
                    else "warning" if diff <= -th["format_warn"] else "ok")
            f.add(flag, "features", concept, feat, "numeric share of filter output", p_r, p_c, diff,
                  "non-numeric output becomes missing at aggregation")
        # The first value per patient does not depend on how often a patient
        # is measured; the per-patient median does. If only the median moves,
        # a difference in measurement density is the likely cause.
        first_flag = _add_distribution(
            f, "features", concept, f"{feat} (first value per patient)", er.get("patient_first"),
            ec.get("patient_first"), th, f"features/{concept}/features/{feat}/patient_first")
        density_only = first_flag in ("ok", "inconclusive")
        _add_distribution(
            f, "features", concept, f"{feat} (per-patient median)", er.get("patient_median"),
            ec.get("patient_median"), th, f"features/{concept}/features/{feat}/patient_median",
            cap="warning" if density_only else None,
            extra_note=("; the first value per patient does not differ, so check 'rows per patient': "
                        "a different measurement density alone changes per-patient medians"
                        if density_only else ""))


def _compare_derived(f: _Findings, ref: dict, cand: dict, th: dict, k: int):
    for name in sorted(set(ref.get("derived", {})) | set(cand.get("derived", {}))):
        dr = ref.get("derived", {}).get(name, {})
        dc = cand.get("derived", {}).get(name, {})
        if dr.get("present") and not dc.get("present"):
            f.add("severe", "derived", name, "concept", "present", True, False, None,
                  "not available in candidate. " + _IF_ABSENT.get(name, ""))
        elif dc.get("present") and not dr.get("present"):
            f.add("info", "derived", name, "concept", "present", False, True)
        elif dr.get("present") and dc.get("present"):
            pr, pc = dr["patients_any"], dc["patients_any"]
            flag, s_r, s_c, diff, note = _proportion_flag(_k(pr, k), pr["n"], _k(pc, k), pc["n"], th)
            f.add(flag, "derived", name, "patients with a value", "share", s_r, s_c, diff, note)
            if "summary" in dr and "summary" in dc:
                _add_distribution(f, "derived", name, "value", dr["summary"], dc["summary"], th,
                                  f"derived/{name}/summary")


# ============================================================================
# Entry point
# ============================================================================

def get_thresholds(overrides: Optional[dict] = None) -> dict:
    th = dict(DEFAULT_THRESHOLDS)
    unknown = sorted(set(overrides or {}) - set(th))
    if unknown:
        raise ValueError(f"Unknown threshold(s): {unknown}. Known: {sorted(th)}")
    th.update(overrides or {})
    return th


def _compare_once(reference: dict, candidate: dict, th: dict) -> pd.DataFrame:
    k = int(reference["meta"]["config"].get("min_cell", 5))
    f = _Findings()
    _compare_cohort(f, reference, candidate, th, k)
    for name in sorted(set(reference["tables"]) | set(candidate["tables"])):
        _compare_table(f, name, reference["tables"].get(name, {}), candidate["tables"].get(name, {}),
                       reference, candidate, th, k)
    for concept in sorted(set(reference["features"]) | set(candidate["features"])):
        _compare_features(f, concept, reference["features"].get(concept),
                          candidate["features"].get(concept), reference, candidate, th, k)
    _compare_derived(f, reference, candidate, th, k)
    for problem in candidate.get("problems", []):
        if not str(problem.get("stage", "")).startswith("filter"):
            f.add("warning", "problems", problem.get("table", ""), problem.get("stage", ""),
                  "exception", None, problem.get("exc_type"), None,
                  f"profiling step failed at {problem.get('where')}; this part of the candidate "
                  "profile is missing")
    return f.frame()


def compare_profiles(reference: dict, candidate: dict, thresholds: Optional[dict] = None,
                     context: Sequence[dict] = ()) -> pd.DataFrame:
    """Compare a candidate profile against a reference profile.

    Args:
        reference: profile of the data the model was trained on.
        candidate: profile of the data to be checked.
        thresholds: overrides for :data:`DEFAULT_THRESHOLDS`.
        context: further profiles of the *reference* kind (for example one
            per historic year). A flagged difference no larger than the
            largest reference-vs-context difference becomes ``within_range``.
            The most recent one (by admission period) also fills
            ``context_latest``.

    Returns:
        DataFrame with columns :data:`COLUMNS`, sorted from most to least
        urgent. With ``context`` it also has ``context_max`` (largest
        reference-vs-context difference) and ``context_latest`` (the item's
        value in the most recent context profile, to be read beside the
        ``candidate`` column).
    """
    for side, prof in (("reference", reference), ("candidate", candidate)):
        if prof.get("schema_version") != 1:
            raise ValueError(f"{side} profile has unsupported schema_version "
                             f"{prof.get('schema_version')!r}")
    th = get_thresholds(thresholds)
    findings = _compare_once(reference, candidate, th)
    if not context:
        return findings

    key_cols = ["section", "table", "item", "metric"]
    ctx_max: Dict[tuple, float] = {}
    ctx_latest: Dict[tuple, object] = {}
    latest = max(context, key=lambda p: str((p["meta"].get("period_months") or [""])[-1]))
    for ctx in context:
        other = _compare_once(reference, ctx, th)
        for row in other.itertuples(index=False):
            if ctx is latest:
                ctx_latest[(row.section, row.table, row.item, row.metric)] = row.candidate
            diff = row.difference
            if isinstance(diff, (int, float)) and diff is not None and np.isfinite(diff):
                key = (row.section, row.table, row.item, row.metric)
                # ratios are compared on a log scale
                size = abs(math.log(diff)) if _is_ratio(row.metric) and diff > 0 else abs(diff)
                ctx_max[key] = max(ctx_max.get(key, 0.0), size)

    values, flags = [], []
    for row in findings.itertuples(index=False):
        key = tuple(getattr(row, c) for c in key_cols)
        cmax = ctx_max.get(key)
        values.append(cmax)
        flag = row.flag
        diff = row.difference
        if (flag in ("severe", "warning") and cmax is not None
                and isinstance(diff, (int, float)) and diff is not None and np.isfinite(diff)):
            size = abs(math.log(diff)) if _is_ratio(row.metric) and diff > 0 else abs(diff)
            if size <= cmax:
                flag = "within_range"
        flags.append(flag)
    findings["context_max"] = values
    findings["context_latest"] = pd.Series(
        [ctx_latest.get(tuple(getattr(row, c) for c in key_cols))
         for row in findings.itertuples(index=False)], index=findings.index, dtype=object)
    described = pd.DataFrame([{
        "flag": "info", "section": "cohort", "table": "", "item": "context profiles",
        "metric": "n", "reference": None, "candidate": len(context), "difference": None,
        "note": "context_latest holds the values of '{}' (admitted {} to {})".format(
            latest["meta"]["label"], *latest["meta"]["period_months"]),
        "summary_path": None, "context_max": None, "context_latest": None}],
        columns=findings.columns).astype(object)
    findings = pd.concat([findings.astype(object), described], ignore_index=True)
    flags.append("info")
    findings["flag"] = pd.Categorical(flags, categories=FLAG_ORDER, ordered=True)
    findings = findings.sort_values(["flag"] + key_cols, kind="stable")
    findings["flag"] = findings["flag"].astype(str)
    return findings.reset_index(drop=True)


def _is_ratio(metric: str) -> bool:
    return "ratio" in metric or "yield" in metric or metric == "mean"


def summarise(findings: pd.DataFrame) -> Dict[str, int]:
    """Number of findings per flag, in :data:`FLAG_ORDER`."""
    counts = findings["flag"].value_counts()
    return {flag: int(counts.get(flag, 0)) for flag in FLAG_ORDER}

"""Mergeable numeric summaries and the metrics computed from them.

A summary is a list of cells ``[lo, hi, rows]`` on a grid that needs no
coordination between environments:

- ``exact``  — at most ``MAX_EXACT`` distinct values; one cell per value
  (``lo == hi``), closed on both sides. Used for scores such as GCS.
- ``dyadic`` — bins ``[m * 2**j, (m + 1) * 2**j)`` anchored at zero. Because
  the edges of a finer grid nest inside a coarser one, any two dyadic
  summaries can be aligned by merging cells, whatever ``j`` each side chose.

Privacy: every exported cell holds at least ``min_cell`` distinct patients
(sparse cells are merged with their neighbours) and the outermost cells of a
dyadic summary are open-ended, so no minimum or maximum leaves the
environment. Quantiles are deliberately not stored — a quantile is one
patient's value.

Only numpy and pandas are imported here.
"""

import math
from statistics import NormalDist
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MAX_EXACT = 64
MAX_BINS = 128

# Multiplicative factors that indicate a unit change rather than a clinical one.
KNOWN_FACTORS = {
    10.0: "x10",
    100.0: "x100",
    1000.0: "x1000",
    1.611: "haemoglobin mmol/L -> g/dL",
    16.11: "haemoglobin mmol/L -> g/L",
    9.01: "lactate mmol/L -> mg/dL",
    2.54: "inches -> cm",
    28.35: "ounces -> grams",
    0.0283495: "ounces -> kg",
    0.4536: "pounds -> kg",
}


# ============================================================================
# Building a summary (profile side)
# ============================================================================

def _dyadic_exponent(x: np.ndarray, n_units: int) -> int:
    """Freedman–Diaconis bin width, rounded up to a power of two."""
    q25, q75 = np.percentile(x, [25, 75])
    spread = q75 - q25
    if spread <= 0:
        p5, p95 = np.percentile(x, [5, 95])
        spread = (p95 - p5) / 2
    if spread <= 0:
        spread = float(np.std(x))
    if spread <= 0:
        spread = max(abs(float(x[0])), 1.0)
    width = 2 * spread * max(n_units, 1) ** (-1 / 3)
    return int(math.ceil(math.log2(width)))


def numeric_summary(values, groups=None, min_cell: int = 5,
                    max_exact: int = MAX_EXACT, max_bins: int = MAX_BINS) -> dict:
    """Summarise numeric ``values`` as suppressed counts on a shared grid.

    Args:
        values: numeric values (non-finite entries are ignored).
        groups: patient identifier per value. ``None`` means one value per
            patient. Suppression counts distinct groups, not rows.
        min_cell: minimum distinct patients per exported cell.

    Returns:
        ``{"kind", "n", "n_patients", "j", "cells"}``. ``kind`` is ``exact``,
        ``dyadic``, ``empty`` or ``suppressed`` (fewer than ``min_cell``
        patients in total; nothing else is exported).
    """
    v = np.asarray(values, dtype=float)
    g = np.arange(len(v)) if groups is None else np.asarray(groups)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if len(v) == 0:
        return {"kind": "empty", "n": 0, "n_patients": 0, "j": None, "cells": []}
    n_pat = int(pd.Series(g).nunique())
    if n_pat < min_cell:
        return {"kind": "suppressed", "n": None, "n_patients": None, "j": None, "cells": []}

    distinct = np.unique(v)
    if len(distinct) <= max_exact:
        kind, j = "exact", None
        key = np.searchsorted(distinct, v)
    else:
        kind = "dyadic"
        j = _dyadic_exponent(v, n_pat)
        key = np.floor(v / 2.0 ** j).astype(np.int64)
        while len(np.unique(key)) > max_bins:
            j += 1
            key = np.floor(v / 2.0 ** j).astype(np.int64)

    frame = pd.DataFrame({"k": key, "g": g})
    agg = frame.groupby("k")["g"].agg(rows="size", pats="nunique").sort_index()
    sparse_keys = agg.index[agg["pats"] < min_cell]
    sparse_sets = (
        frame[frame["k"].isin(sparse_keys)].groupby("k")["g"].agg(lambda s: set(s.tolist()))
        if len(sparse_keys) else {}
    )

    # Greedy left-to-right merge until every cell holds >= min_cell patients.
    merged: List[list] = []          # [lo_key, hi_key, rows]
    cur = None                       # [lo_key, hi_key, rows, patient_set, is_big]
    for k, row in agg.iterrows():
        if cur is None:
            cur = [k, k, 0, set(), False]
        cur[1] = k
        cur[2] += int(row["rows"])
        if row["pats"] >= min_cell:
            cur[4] = True
        else:
            cur[3] |= sparse_sets[k]
            if len(cur[3]) >= min_cell:
                cur[4] = True
        if cur[4]:
            merged.append(cur[:3])
            cur = None
    if cur is not None:              # sparse leftover joins the last full cell
        if merged:
            merged[-1][1] = cur[1]
            merged[-1][2] += cur[2]
        else:
            merged.append(cur[:3])

    cells = []
    for lo_k, hi_k, rows in merged:
        if kind == "exact":
            cells.append([float(distinct[lo_k]), float(distinct[hi_k]), rows])
        else:
            cells.append([lo_k * 2.0 ** j, (hi_k + 1) * 2.0 ** j, rows])

    # Open the tails so no extreme value is exported. An exact cell holding a
    # single value with enough patients is not an extreme and stays as is.
    if kind == "dyadic" or cells[0][0] != cells[0][1]:
        cells[0][0] = None
    if kind == "dyadic" or cells[-1][0] != cells[-1][1]:
        cells[-1][1] = None

    return {"kind": kind, "n": int(len(v)), "n_patients": n_pat, "j": j, "cells": cells}


# ============================================================================
# Reading a summary (compare side)
# ============================================================================

def is_usable(summary: Optional[dict]) -> bool:
    return bool(summary) and summary.get("kind") in ("exact", "dyadic") and bool(summary.get("cells"))


def _bounds(summary: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cells = summary["cells"]
    lo = np.array([-np.inf if c[0] is None else c[0] for c in cells], dtype=float)
    hi = np.array([np.inf if c[1] is None else c[1] for c in cells], dtype=float)
    cnt = np.array([c[2] for c in cells], dtype=float)
    return lo, hi, cnt


def _cut_is_valid(cut: float, summary: dict) -> bool:
    """A cut splits the line into ``x < cut`` and ``x >= cut``; it is valid
    for a summary when no cell lies on both sides."""
    lo, hi, _ = _bounds(summary)
    below = hi < cut if summary["kind"] == "exact" else hi <= cut
    above = lo >= cut
    return bool(np.all(below | above))


def align(a: dict, b: dict, min_count: float = 5) -> Optional[Tuple[np.ndarray, np.ndarray, List[float]]]:
    """Put two summaries on a common partition.

    Returns ``(counts_a, counts_b, cuts)`` where bin ``i`` covers
    ``[cuts[i-1], cuts[i])`` with open ends, or ``None`` when either summary
    is unusable. Adjacent bins are pooled until each holds ``min_count`` rows
    in total, so sparse bins do not dominate PSI.
    """
    if not (is_usable(a) and is_usable(b)):
        return None
    candidates = set()
    for s in (a, b):
        for lo, hi, _ in s["cells"]:
            if lo is not None:
                candidates.add(float(lo))
            if hi is not None and s["kind"] == "dyadic":
                candidates.add(float(hi))
    cuts = sorted(c for c in candidates if _cut_is_valid(c, a) and _cut_is_valid(c, b))

    def counts(s):
        lo, _, cnt = _bounds(s)
        idx = np.searchsorted(np.array(cuts), lo, side="right") if cuts else np.zeros(len(lo), int)
        out = np.zeros(len(cuts) + 1)
        np.add.at(out, idx, cnt)
        return out

    ca, cb = counts(a), counts(b)

    # Pool adjacent sparse bins.
    pa, pb, pcuts = [], [], []
    acc_a = acc_b = 0.0
    for i in range(len(ca)):
        acc_a += ca[i]
        acc_b += cb[i]
        last = i == len(ca) - 1
        if acc_a + acc_b >= min_count or last:
            if acc_a + acc_b < min_count and pa:        # sparse leftover
                pa[-1] += acc_a
                pb[-1] += acc_b
                if pcuts:
                    pcuts.pop()
            else:
                pa.append(acc_a)
                pb.append(acc_b)
            if not last:
                pcuts.append(cuts[i])
            acc_a = acc_b = 0.0
    return np.array(pa), np.array(pb), pcuts


def quantile(summary: dict, q: float) -> Optional[float]:
    """Approximate quantile by linear interpolation inside the cell.

    Inside an open-ended tail cell the inner edge is returned.
    """
    if not is_usable(summary):
        return None
    lo, hi, cnt = _bounds(summary)
    total = cnt.sum()
    if total <= 0:
        return None
    target = q * total
    cum = np.cumsum(cnt)
    i = int(np.searchsorted(cum, target, side="left"))
    i = min(i, len(cnt) - 1)
    if not np.isfinite(lo[i]):
        return float(hi[i])
    if not np.isfinite(hi[i]):
        return float(lo[i])
    if lo[i] == hi[i] or cnt[i] == 0:
        return float(lo[i])
    before = cum[i] - cnt[i]
    frac = (target - before) / cnt[i]
    return float(lo[i] + frac * (hi[i] - lo[i]))


# ============================================================================
# Metrics
# ============================================================================

def _smoothed(r: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    b = len(r)
    p = (r + 0.5) / (r.sum() + 0.5 * b)
    q = (c + 0.5) / (c.sum() + 0.5 * b)
    return p, q


def psi(r: Sequence[float], c: Sequence[float]) -> float:
    """Population stability index on aligned counts (reference, candidate)."""
    p, q = _smoothed(np.asarray(r, float), np.asarray(c, float))
    return float(np.sum((q - p) * np.log(q / p)))


def tvd(r: Sequence[float], c: Sequence[float]) -> float:
    """Total variation distance on aligned counts."""
    r, c = np.asarray(r, float), np.asarray(c, float)
    if r.sum() == 0 or c.sum() == 0:
        return float("nan")
    return float(0.5 * np.abs(r / r.sum() - c / c.sum()).sum())


def ks(r: Sequence[float], c: Sequence[float]) -> float:
    """Kolmogorov–Smirnov distance evaluated at the shared bin edges."""
    r, c = np.asarray(r, float), np.asarray(c, float)
    if r.sum() == 0 or c.sum() == 0:
        return float("nan")
    return float(np.max(np.abs(np.cumsum(r) / r.sum() - np.cumsum(c) / c.sum())))


def _chi2_quantile(p: float, k: int) -> float:
    """Wilson–Hilferty approximation (avoids a scipy dependency)."""
    if k <= 0:
        return 0.0
    z = NormalDist().inv_cdf(p)
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def psi_noise_floor(n_bins: int, n_ref: float, n_cand: float, alpha: float = 0.05) -> float:
    """Value PSI stays below with probability ``1 - alpha`` when both samples
    come from the same population. ``n`` is the number of patients."""
    if n_ref <= 0 or n_cand <= 0 or n_bins < 2:
        return float("inf")
    return _chi2_quantile(1 - alpha, n_bins - 1) * (1 / n_ref + 1 / n_cand)


def ks_critical(n_ref: float, n_cand: float, alpha: float = 0.05) -> float:
    if n_ref <= 0 or n_cand <= 0:
        return float("inf")
    return math.sqrt(-0.5 * math.log(alpha / 2)) * math.sqrt((n_ref + n_cand) / (n_ref * n_cand))


def median_shift(ref: dict, cand: dict) -> Optional[float]:
    """Difference in medians in units of the reference's robust SD."""
    m_r, m_c = quantile(ref, 0.5), quantile(cand, 0.5)
    q25, q75 = quantile(ref, 0.25), quantile(ref, 0.75)
    if None in (m_r, m_c, q25, q75):
        return None
    robust_sd = (q75 - q25) / 1.349
    if robust_sd <= 0:
        return None
    return (m_c - m_r) / robust_sd


def rescale_hint(ref: dict, cand: dict) -> Optional[Tuple[float, str]]:
    """Detect "candidate looks like reference multiplied by k".

    Compares the two quantile functions before and after rescaling. Returns
    ``(k, label)`` or ``None``; ``label`` names a known unit factor when ``k``
    is within 5 % of one.
    """
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    qr = [quantile(ref, q) for q in qs]
    qc = [quantile(cand, q) for q in qs]
    if any(x is None or x <= 0 for x in qr + qc):
        return None
    k = qc[2] / qr[2]
    if abs(math.log(k)) <= math.log(1.2):
        return None
    before = float(np.mean([abs(math.log(c / r)) for r, c in zip(qr, qc)]))
    after = float(np.mean([abs(math.log(c / (k * r))) for r, c in zip(qr, qc)]))
    if not (after < 0.5 * before and after < 0.15):
        return None
    label = ""
    for factor, name in KNOWN_FACTORS.items():
        for f, direction in ((factor, name), (1 / factor, f"inverse of {name}")):
            if abs(math.log(k / f)) < math.log(1.05):
                label = direction
    return k, label


# ============================================================================
# Proportions
# ============================================================================

def wilson(k: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_diff(k_ref: float, n_ref: float, k_cand: float, n_cand: float,
                  z: float = 1.96) -> Tuple[float, float, float]:
    """Difference in proportions (candidate − reference) with Newcombe's
    hybrid-score interval. Returns ``(diff, lo, hi)``."""
    if n_ref <= 0 or n_cand <= 0:
        return float("nan"), float("nan"), float("nan")
    p_r, p_c = k_ref / n_ref, k_cand / n_cand
    l_r, u_r = wilson(k_ref, n_ref, z)
    l_c, u_c = wilson(k_cand, n_cand, z)
    diff = p_c - p_r
    lo = diff - math.sqrt((p_c - l_c) ** 2 + (u_r - p_r) ** 2)
    hi = diff + math.sqrt((u_c - p_c) ** 2 + (p_r - l_r) ** 2)
    return diff, lo, hi


def circular_shift(ref_hist: Sequence[float], cand_hist: Sequence[float]) -> Tuple[int, float]:
    """Best circular shift (in bins) aligning ``cand_hist`` to ``ref_hist``.

    Returns ``(shift, gain)``: ``shift`` is how many hours the candidate is
    *ahead* of the reference (positive: candidate timestamps are later), and
    ``gain`` is the drop in total variation distance achieved by undoing it.
    """
    r = np.asarray(ref_hist, float)
    c = np.asarray(cand_hist, float)
    if r.sum() <= 0 or c.sum() <= 0 or len(r) != len(c):
        return 0, 0.0
    r, c = r / r.sum(), c / c.sum()
    base = 0.5 * np.abs(r - c).sum()
    best_shift, best = 0, base
    for s in range(1, len(r)):
        d = 0.5 * np.abs(r - np.roll(c, -s)).sum()
        if d < best - 1e-12:
            best, best_shift = d, s
    if best_shift > len(r) // 2:
        best_shift -= len(r)
    return int(best_shift), float(base - best)

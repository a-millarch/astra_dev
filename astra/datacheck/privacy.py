"""Safeguards that keep patient-level information out of a profile.

Rules enforced here:

- every exported count is over at least ``min_cell`` distinct patients (or is
  exactly zero); smaller vocabulary cells are pooled into ``__other__``.
  Complements are not protected: "298 of 300 patients have a heart rate"
  is exported as is, which also says that 2 have none;
- text is exported only as labels of code columns, never from value or
  free-text columns; labels that look like identifiers are rejected;
- unrecognised value text is reduced to a masked shape (``99/99 (9)``);
- exceptions are recorded as type and location, never the message (messages
  embed data values);
- :func:`write_profile` refuses a cohort below ``min_cohort`` and fails closed
  if any patient identifier appears in the serialised file.

Only numpy and pandas are imported here.
"""

import json
import re
import traceback
from pathlib import Path
from typing import Iterable, Optional, Set

import numpy as np
import pandas as pd

OTHER = "__other__"
MAX_LABEL_LEN = 80

_HEX_RE = re.compile(r"[0-9a-fA-F]{16,}")
_CPR_RE = re.compile(r"(?<!\d)\d{6}-?\d{4}(?!\d)")
_TOKEN_RE = re.compile(r"[0-9A-Za-z]{8,}")


class PrivacyError(RuntimeError):
    """Raised when a profile would leak patient-level information."""


# ============================================================================
# Labels and shapes
# ============================================================================

def safe_label(value) -> Optional[str]:
    """Return ``value`` as an exportable label, or ``None`` if it looks like
    an identifier (long hex string, CPR number) or is too long to be a code."""
    label = str(value)
    if len(label) > MAX_LABEL_LEN:
        return None
    if _HEX_RE.search(label) or _CPR_RE.search(label):
        return None
    return label


def mask_shape(value, max_len: int = 24) -> str:
    """Reduce text to its shape: digits → 9, letters → a, the rest kept."""
    s = str(value)[:max_len]
    s = re.sub(r"\d", "9", s)
    s = re.sub(r"[^\W\d_]", "a", s)
    return s


def safe_count(n, min_cell: int) -> Optional[int]:
    """``n`` if it is zero or at least ``min_cell``; otherwise ``None``."""
    n = int(n)
    return n if n == 0 or n >= min_cell else None


def safe_pair(k, n, min_cell: int) -> dict:
    """A numerator/denominator pair ``{"k", "n"}``.

    A non-zero numerator below ``min_cell`` is replaced by ``None`` (read it
    as "between 1 and ``min_cell - 1``"); so is a pair whose denominator is
    that small. The complement ``n - k`` is not suppressed: it describes
    patients *without* a record, and suppressing it would hide every
    near-complete coverage figure.
    """
    k, n = int(k), int(n)
    if 0 < n < min_cell:
        return {"k": None, "n": None}
    if 0 < k < min_cell:
        return {"k": None, "n": n}
    return {"k": k, "n": n}


def describe_exception(exc: BaseException) -> dict:
    """Type and innermost code location of ``exc`` — never its message."""
    where = ""
    tb = traceback.extract_tb(exc.__traceback__)
    for frame in reversed(tb):
        if "astra" in frame.filename.replace("\\", "/"):
            where = f"{Path(frame.filename).name}:{frame.name}:{frame.lineno}"
            break
    if not where and tb:
        frame = tb[-1]
        where = f"{Path(frame.filename).name}:{frame.name}:{frame.lineno}"
    return {"exc_type": type(exc).__name__, "where": where}


# ============================================================================
# Vocabulary counts
# ============================================================================

def vocab_counts(values: pd.Series, pids: pd.Series, min_cell: int,
                 top_n: int = 300, keep: Optional[Set[str]] = None) -> dict:
    """Rows and distinct patients per value of a code column.

    Values below ``min_cell`` patients, beyond ``top_n`` (unless in ``keep``)
    or rejected by :func:`safe_label` are pooled into ``other``. If the pool
    itself would be a small cell, the smallest exported values join it until
    it is not.

    Returns ``{"values": {label: {"rows", "patients"}}, "other": {...} | None,
    "n_distinct": int, "null_rows": int}``.
    """
    keep = keep or set()
    frame = pd.DataFrame({"v": values.to_numpy(), "p": pids.to_numpy()})
    null_rows = int(frame["v"].isna().sum())
    frame = frame.dropna(subset=["v"])
    if frame.empty:
        return {"values": {}, "other": None, "n_distinct": 0, "null_rows": null_rows}
    frame["v"] = frame["v"].astype(str)

    agg = frame.groupby("v")["p"].agg(rows="size", patients="nunique")
    agg = agg.sort_values(["patients", "rows"], ascending=False)
    agg["rank"] = np.arange(len(agg))
    agg["label_ok"] = [safe_label(v) is not None for v in agg.index]
    exported = agg[
        (agg["patients"] >= min_cell)
        & agg["label_ok"]
        & ((agg["rank"] < top_n) | agg.index.isin(list(keep)))
    ]
    kept = list(exported.index)

    def pool_stats(kept_values):
        rest = frame[~frame["v"].isin(kept_values)]
        return len(rest), int(rest["p"].nunique()), int(rest["v"].nunique())

    rows_o, pats_o, nvals_o = pool_stats(kept)
    while 0 < pats_o < min_cell and kept:
        kept.pop()                                   # smallest exported value
        rows_o, pats_o, nvals_o = pool_stats(kept)

    out = {
        "values": {
            v: {"rows": int(agg.at[v, "rows"]), "patients": int(agg.at[v, "patients"])}
            for v in kept
        },
        "other": None,
        "n_distinct": int(len(agg)),
        "null_rows": null_rows,
    }
    if pats_o >= min_cell:
        out["other"] = {"rows": int(rows_o), "patients": pats_o, "n_values": nvals_o}
    return out


# ============================================================================
# Writing
# ============================================================================

def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m")           # month granularity only
    raise TypeError(f"Not JSON serialisable: {type(obj).__name__}")


def _clean_floats(obj):
    """Replace NaN/inf (invalid JSON) with None, recursively."""
    if isinstance(obj, dict):
        return {str(k): _clean_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_floats(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def find_identifiers(text: str, identifiers: Iterable[str]) -> int:
    """Number of ``identifiers`` whose value (or 8-character prefix) occurs
    in ``text``."""
    windows = set()
    for token in _TOKEN_RE.findall(text):
        for i in range(len(token) - 7):
            windows.add(token[i:i + 8])
    hits = 0
    for ident in identifiers:
        ident = str(ident)
        if len(ident) >= 8:
            hits += ident[:8] in windows
        elif ident:
            hits += re.search(rf"(?<![0-9A-Za-z]){re.escape(ident)}(?![0-9A-Za-z])", text) is not None
    return hits


def serialise(profile: dict) -> str:
    return json.dumps(_clean_floats(profile), ensure_ascii=False, indent=1,
                      default=_json_default, allow_nan=False)


def write_profile(profile: dict, path, identifiers: Iterable[str],
                  min_cohort: Optional[int] = None) -> Path:
    """Serialise ``profile`` to ``path`` after the final privacy checks.

    Args:
        identifiers: every patient identifier of the profiled cohort
            (``CPR_hash`` values). The file is not written if any of them, or
            its 8-character prefix, occurs in the serialised text.
        min_cohort: refuse to write for a smaller cohort. Defaults to the
            value recorded in ``profile["meta"]["config"]``.

    Raises:
        PrivacyError: cohort too small, or an identifier was found.
    """
    cfg_meta = profile.get("meta", {}).get("config", {})
    if min_cohort is None:
        min_cohort = cfg_meta.get("min_cohort", 20)
    n = profile.get("cohort", {}).get("n")
    if n is None or n < min_cohort:
        raise PrivacyError(
            f"Cohort has {n} patients; refusing to write a profile for fewer "
            f"than {min_cohort} (data_comparison.min_cohort)."
        )
    text = serialise(profile)
    hits = find_identifiers(text, identifiers)
    if hits:
        raise PrivacyError(
            f"{hits} patient identifier(s) occur in the serialised profile. "
            "Nothing was written. This is a bug in the profiler: a column "
            "holding identifiers was treated as a code column."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def read_profile(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

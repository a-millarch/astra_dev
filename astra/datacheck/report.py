"""Write the findings of a comparison as files a person can read.

:func:`write_report` produces, under one directory:

- ``findings.csv`` — every check, one row each, most urgent first;
- ``report.md``    — cohort funnel, then severe and warning findings, then a
  per-table overview and reading notes;
- ``plots/``       — for flagged numeric distributions, reference and
  candidate shares on their shared bins (PNG plus the same numbers as CSV).

Only numpy and pandas are required; plots are skipped when matplotlib is not
installed.
"""

import logging
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from astra.datacheck import sketch
from astra.datacheck.compare import FLAG_ORDER, period_gap_months, summarise

logger = logging.getLogger(__name__)

# Categorical slots 1 and 2 of the validated default palette (adjacent-pair
# CVD and normal-vision separation pass; the orange is below 3:1 contrast on
# white, so every plot ships with its numbers as a CSV).
_REF_COLOR = "#257de0"
_CAND_COLOR = "#f47230"
_TEXT = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e6e6e6"

MAX_PLOTS = 60


# ============================================================================
# Markdown helpers
# ============================================================================

def _cell(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(df: pd.DataFrame, columns, headers=None) -> str:
    headers = headers or columns
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in df[columns].itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def _where(row) -> str:
    return " / ".join(str(x) for x in (row.table, row.item) if x)


def _describe(profile: dict) -> str:
    meta, cohort = profile["meta"], profile["cohort"]
    period = " to ".join(dict.fromkeys(meta.get("period_months") or []))
    return (f"**{meta['label']}** ({meta['side']}): {cohort['n']} admissions, {period}, "
            f"cohort level `{meta['cohort_level']}`, code version `{meta.get('git_sha')}`")


# ============================================================================
# Plots
# ============================================================================

def _resolve(profile: dict, path: str) -> Optional[dict]:
    node = profile
    for part in path.split("/"):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, dict) else None


def _bin_labels(cuts) -> list:
    if not cuts:
        return ["all"]
    fmt = lambda x: f"{x:.4g}"
    labels = [f"< {fmt(cuts[0])}"]
    labels += [f"{fmt(a)} to {fmt(b)}" for a, b in zip(cuts[:-1], cuts[1:])]
    labels.append(f"\u2265 {fmt(cuts[-1])}")
    return labels


def _plot_pair(ref_summary, cand_summary, title, subtitle, ref_label, cand_label, png_path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aligned = sketch.align(ref_summary, cand_summary)
    if aligned is None:
        return False
    r, c, cuts = aligned
    if len(r) < 2:
        return False
    labels = _bin_labels(cuts)
    share_r, share_c = r / r.sum(), c / c.sum()
    pd.DataFrame({"bin": labels, f"share_{ref_label}": share_r.round(4),
                  f"share_{cand_label}": share_c.round(4)}).to_csv(
        png_path.with_suffix(".csv"), index=False)

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8.5, 0.42 * len(labels) + 4.5), 3.4), dpi=150)
    width = 0.38
    ax.bar(x - width / 2 - 0.01, share_r, width, color=_REF_COLOR, label=f"{ref_label} (reference)")
    ax.bar(x + width / 2 + 0.01, share_c, width, color=_CAND_COLOR, label=f"{cand_label} (candidate)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(labels) > 6 else 0,
                       ha="right" if len(labels) > 6 else "center",
                       fontsize=8, color=_TEXT_SECONDARY)
    ax.set_ylabel("Share", fontsize=9, color=_TEXT_SECONDARY)
    ax.tick_params(axis="y", labelsize=8, colors=_TEXT_SECONDARY, length=0)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.set_title(title, loc="left", fontsize=11, color=_TEXT, pad=22)
    ax.text(0, 1.04, subtitle, transform=ax.transAxes, fontsize=8.5, color=_TEXT_SECONDARY)
    # Legend outside the plot area so it never covers a bar.
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              labelcolor=_TEXT, borderaxespad=0)
    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)
    return True


def _write_plots(findings: pd.DataFrame, reference: dict, candidate: dict, out_dir: Path) -> Dict[int, str]:
    """Plot flagged distributions. Returns ``{findings row index: relative png path}``."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        logger.info("matplotlib not installed; skipping plots")
        return {}
    flagged = findings[findings["flag"].isin(["severe", "warning"]) & findings["summary_path"].notna()]
    if flagged.empty:
        return {}
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    ref_label, cand_label = reference["meta"]["label"], candidate["meta"]["label"]
    written = {}
    for i, row in enumerate(flagged.head(MAX_PLOTS).itertuples()):
        idx = row.Index
        a, b = _resolve(reference, row.summary_path), _resolve(candidate, row.summary_path)
        if not (sketch.is_usable(a) and sketch.is_usable(b)):
            continue
        slug = re.sub(r"[^0-9A-Za-z]+", "_", f"{row.section}_{row.table}_{row.item}").strip("_")[:70]
        png = plot_dir / f"{i + 1:02d}_{slug}.png"
        subtitle = (f"{a['n_patients']} reference and {b['n_patients']} candidate patients, "
                    f"shared bins; PSI {row.difference if row.difference is not None else 'n/a'}")
        try:
            if _plot_pair(a, b, _where(row), subtitle, ref_label, cand_label, png):
                written[idx] = f"plots/{png.name}"
        except Exception as exc:  # a plot must never break the report
            logger.warning("plot for %s failed: %s", _where(row), type(exc).__name__)
    return written


# ============================================================================
# Report
# ============================================================================

_READING_NOTES = """\
## How to read this

- **severe / warning**: the difference passes its threshold and is larger than sampling noise
  for the two cohort sizes. Start here.
- **inconclusive**: past the threshold but within sampling noise. Usually resolves with more
  candidate data.
- **insufficient**: too few candidate patients to judge.
- **within_range**: would be flagged, but no larger than differences between the reference and
  the context profiles (for example single historic years).
- **info**: recorded for completeness; includes everything about tables and names the model
  does not read.

Sections: `cohort` and `statics` describe who is in each dataset; `tables`, `schema`, `coverage`,
`vocabulary` and `values` describe the raw tables; `features` describes what ASTRA's own filters
produce from them (this is what the model sees); `derived` covers concepts without a raw table.

`psi` rows: the *reference* and *candidate* columns hold the medians and *difference* holds the
population stability index on shared bins (0.10 and 0.25 are the conventional thresholds).
`share` rows hold proportions of admissions; *difference* is candidate minus reference.

*Latest context* (only with context profiles) is the item's value in the most recent context
profile, named in the Cohort table. Read it beside *Candidate*: if the two agree, the change
was already there at the end of the reference period; if *Latest context* agrees with
*Reference* instead, the change is newer than the reference data or comes from the feed.
"""

_LIMITS = """\
## Limits of this comparison

- When the two periods do not overlap, a difference can be a curation difference or a real
  change over time (new analysers and codes, renamed wards, changed practice). Both matter to
  the model, but they call for different fixes, and this comparison cannot separate them.
  Use the most recent reference year as context, and for names and codes ask the data owners.
- Some inputs are read from before the admission: diagnoses (comorbidity score), height and
  weight. They are comparable only if both datasets hold their patients' past data. A lower
  share with a diagnosis noted before admission, or more missing height and weight, in the
  candidate means its past data is incomplete.
- The cohort is derived from the tables under test. If trauma calls are coded later in the
  candidate feed than in the final reference dump, the cohorts differ; check the funnel first.
- The reference is a final state, the candidate may be a snapshot with ongoing stays. Coverage
  is computed among admissions still running when each time window opens, and value
  distributions use only the early horizon, but late-arriving data cannot be told from missing data.
- Trajectory ends of patients with a death date are shortened by the pipeline's mortality mask
  on both sides.
- Stored value types on the reference side passed through a CSV round trip, so a type difference
  alone is reported as `info`; the filter outcome under `features` decides whether it matters.
"""


def write_report(findings: pd.DataFrame, reference: dict, candidate: dict, out_dir,
                 plots: bool = True) -> Dict[str, Path]:
    """Write ``findings.csv``, ``report.md`` and plots to ``out_dir``.

    Returns the paths written, keyed ``"findings"``, ``"report"`` and
    ``"plots"`` (the plot directory, if any plot was made).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"findings": out_dir / "findings.csv", "report": out_dir / "report.md"}
    findings.drop(columns=["summary_path"]).to_csv(paths["findings"], index=False, encoding="utf-8-sig")

    plot_of = _write_plots(findings, reference, candidate, out_dir) if plots else {}
    if plot_of:
        paths["plots"] = out_dir / "plots"

    counts = summarise(findings)
    horizon = candidate["meta"]["config"].get("primary_horizon")
    lines = [
        f"# Data comparison: {candidate['meta']['label']} against {reference['meta']['label']}",
        "",
        f"- Reference: {_describe(reference)}",
        f"- Candidate: {_describe(candidate)}",
        f"- Value distributions cover the first {horizon} after admission.",
    ]
    gap = period_gap_months(reference, candidate)
    if gap:
        lines.append(f"- The two periods do not overlap ({gap} months apart). Differences below "
                     "mix curation differences with real change over time; see the limits at the end.")
    lines += [
        "",
        "## Summary",
        "",
        "| Flag | Findings |", "|---|---|",
    ]
    lines += [f"| {flag} | {counts[flag]} |" for flag in FLAG_ORDER]

    funnel = findings[(findings["section"] == "cohort")]
    lines += ["", "## Cohort", "",
              _md_table(funnel, ["flag", "item", "metric", "reference", "candidate", "difference", "note"],
                        ["Flag", "Item", "Metric", "Reference", "Candidate", "Difference", "Note"])]

    display = findings.copy()
    display["where"] = [_where(r) for r in display.itertuples(index=False)]
    display["plot"] = [f"[plot]({plot_of[i]})" if i in plot_of else "" for i in display.index]
    for flag, title in (("severe", "Severe"), ("warning", "Warning")):
        part = display[(display["flag"] == flag) & (display["section"] != "cohort")]
        lines += ["", f"## {title} ({len(part)})", ""]
        if part.empty:
            lines.append("None.")
        else:
            cols = ["section", "where", "metric", "reference", "candidate", "difference", "note", "plot"]
            heads = ["Section", "Where", "Metric", "Reference", "Candidate", "Difference", "Note", "Plot"]
            if "context_latest" in part.columns:
                cols.insert(5, "context_latest")
                heads.insert(5, "Latest context")
            lines.append(_md_table(part, cols, heads))

    part = display[display["flag"] == "inconclusive"]
    if not part.empty:
        lines += ["", f"## Inconclusive ({len(part)})", "",
                  _md_table(part, ["section", "where", "metric", "reference", "candidate", "difference"],
                            ["Section", "Where", "Metric", "Reference", "Candidate", "Difference"])]

    by_table = (findings.assign(table=findings["table"].replace("", "(cohort)"))
                .pivot_table(index="table", columns="flag", values="item", aggfunc="count", fill_value=0))
    by_table = by_table.reindex(columns=[c for c in FLAG_ORDER if c in by_table.columns]).reset_index()
    lines += ["", "## Findings per table", "", _md_table(by_table, list(by_table.columns)),
              "", f"All {len(findings)} checks are in `findings.csv`.", "", _READING_NOTES, _LIMITS]

    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    return paths

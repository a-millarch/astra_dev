"""Command line for the historic-vs-realtime data comparison.

Usage::

    # In the environment holding the historic data (after `make data`):
    python -m astra.datacheck profile-historic --label historic [--by-year]

    # Anywhere, on two profile files:
    python -m astra.datacheck compare --reference historic.json --candidate realtime.json

    # When the two periods do not overlap, add the yearly profiles: the report
    # then shows each item's value in the latest historic year beside the
    # realtime value, which separates old changes from new ones.
    python -m astra.datacheck compare --reference historic.json --candidate realtime.json \
        --context "historic_20*.json"

    # Without any patient data, to check the installation:
    python -m astra.datacheck self-test

The realtime profile is produced in a notebook; see ``astra/datacheck/loaders.py``.
"""

import argparse
import glob
import logging
import sys
from pathlib import Path

logger = logging.getLogger("astra.datacheck")


def _print_summary(findings, limit=15):
    from astra.datacheck.compare import summarise
    counts = summarise(findings)
    top = findings[findings["flag"].isin(["severe", "warning"])].head(limit)
    width = max([len(f"{r.table} / {r.item}") for r in top.itertuples()] + [10])
    for r in top.itertuples():
        where = f"{r.table} / {r.item}" if r.table else r.item
        print(f"  [{r.flag.upper():7s}] {r.section:10s} {where:<{width}s}  {r.metric}")
    hidden = counts["severe"] + counts["warning"] - len(top)
    if hidden > 0:
        print(f"  ... and {hidden} more flagged findings")
    print("RESULT: " + ", ".join(f"{n} {flag}" for flag, n in counts.items() if n))


def _load_thresholds(config_path):
    """``data_comparison.thresholds`` from a YAML config, if there is one."""
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "configs" / "defaults.yaml"
    if not path.is_file():
        return None
    try:
        import yaml
    except ImportError:
        return None
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return (cfg.get("data_comparison") or {}).get("thresholds")


# ============================================================================
# Subcommands
# ============================================================================

def cmd_profile_historic(args) -> int:
    import pandas as pd
    from astra.utils import cfg, setup_logging
    from astra.datacheck.loaders import load_historic
    from astra.datacheck.privacy import write_profile
    from astra.datacheck.profile import profile_dataset

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)
    out_dir = Path(args.out)

    def run(label, period):
        inputs = load_historic(cfg, period=period, cohort_level=args.cohort_level,
                               metadata_path=args.metadata)
        if inputs.base.empty:
            logger.warning("No admissions for %s; skipped", label)
            return
        profile = profile_dataset(inputs, cfg, label=label)
        path = write_profile(profile, out_dir / f"{label}.json", identifiers=inputs.base["CPR_hash"])
        logger.info("Wrote %s (%d admissions, %d problems)", path, profile["cohort"]["n"],
                    len(profile["problems"]))

    run(args.label, args.period)
    if args.by_year:
        base = load_historic(cfg, period=args.period, cohort_level=args.cohort_level,
                             metadata_path=args.metadata).base
        for year in sorted(pd.to_datetime(base["start"]).dt.year.unique()):
            run(f"{args.label}_{year}", f"{year}-01:{year}-12")
    return 0


def cmd_compare(args) -> int:
    from astra.datacheck.compare import compare_profiles, summarise
    from astra.datacheck.privacy import read_profile
    from astra.datacheck.report import write_report

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reference, candidate = read_profile(args.reference), read_profile(args.candidate)
    context_paths = sorted({p for pattern in args.context for p in glob.glob(pattern)}
                           - {args.reference, args.candidate})
    context = [read_profile(p) for p in context_paths]
    findings = compare_profiles(reference, candidate, thresholds=_load_thresholds(args.config),
                                context=context)
    out_dir = args.out or (Path("reports") / "datacheck" /
                           f"{candidate['meta']['label']}_vs_{reference['meta']['label']}")
    paths = write_report(findings, reference, candidate, out_dir, plots=not args.no_plots)
    print(f"Compared {candidate['meta']['label']} ({candidate['cohort']['n']} admissions) against "
          f"{reference['meta']['label']} ({reference['cohort']['n']} admissions)"
          + (f", {len(context)} context profile(s)" if context else ""))
    _print_summary(findings)
    print(f"Report: {paths['report']}")
    counts = summarise(findings)
    if args.fail_on == "severe" and counts["severe"]:
        return 1
    if args.fail_on == "warning" and (counts["severe"] or counts["warning"]):
        return 1
    return 0


def cmd_self_test(args) -> int:
    """Profile two synthetic datasets, one with planted differences, compare
    them and check that each planted difference is flagged."""
    from astra.utils import cfg, setup_logging
    from astra.datacheck import synthetic as syn
    from astra.datacheck.compare import compare_profiles
    from astra.datacheck.loaders import build_realtime_inputs
    from astra.datacheck.privacy import read_profile, write_profile
    from astra.datacheck.profile import profile_dataset
    from astra.datacheck.report import write_report

    setup_logging(level=logging.DEBUG if args.verbose else logging.WARNING)
    out_dir = Path(args.out)

    def profile(tables, label):
        inputs = build_realtime_inputs(tables, cfg, metadata=syn.SYNTHETIC_METADATA,
                                       side="synthetic")
        prof = profile_dataset(inputs, cfg, label=label)
        return write_profile(prof, out_dir / f"{label}.json", identifiers=inputs.base["CPR_hash"])

    print("Profiling synthetic reference (1500 admissions) ...")
    ref_path = profile(syn.make_raw_tables(1500, 200, seed=1, days=900), "synthetic_reference")
    tables = syn.make_raw_tables(300, 60, seed=2, days=180)
    tables = syn.rename_value(tables, "VitaleVaerdier", "Vital_parametre", "Puls", "Pulse")
    tables = syn.rescale_values(tables, "Labsvar", "BestOrd", "HÆMOGLOBIN;B", "Resultatværdi", 1.611)
    tables = syn.drop_table(tables, "EWS")
    tables = syn.numeric_values(tables, "ITAOversigtsrapport", "Værdi")
    print("Profiling synthetic candidate (300 admissions, four planted differences) ...")
    cand_path = profile(tables, "synthetic_candidate")

    reference, candidate = read_profile(ref_path), read_profile(cand_path)
    findings = compare_profiles(reference, candidate)
    paths = write_report(findings, reference, candidate, out_dir)
    flagged = findings[findings["flag"].isin(["severe", "warning"])]

    def has(**conditions):
        sel = flagged
        for col, text in conditions.items():
            sel = sel[sel[col].astype(str).str.contains(text, regex=False)]
        return not sel.empty

    checks = [
        ("renamed vital is reported missing", has(section="vocabulary", item="Puls")),
        ("rename is suggested", has(metric="possible rename", candidate="Pulse")),
        ("rescaled haemoglobin is flagged", has(section="features", item="HEMOGLOBIN")),
        ("unit factor is recognised", has(note="haemoglobin mmol/L -> g/dL")),
        ("missing EWS table is flagged", has(section="tables", table="EWS")),
        ("untouched lactate is not flagged", not has(section="features", item="LACTATE")),
    ]
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    _print_summary(findings, limit=8)
    print(f"Report: {paths['report']}")
    failed = [name for name, ok in checks if not ok]
    print("RESULT: " + ("PASS" if not failed else f"FAIL ({len(failed)} of {len(checks)})"))
    return 0 if not failed else 1


# ============================================================================
# Parser
# ============================================================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m astra.datacheck",
        description="Compare ASTRA's historic and realtime raw data without moving patient data.")
    sub = parser.add_subparsers(dest="command", required=True)

    hist = sub.add_parser("profile-historic",
                          help="Profile the batch pipeline's interim data (run after `make data`)")
    hist.add_argument("--label", default="historic", help="Profile name (default: historic)")
    hist.add_argument("--period", default=None,
                      help="Admission start months to include, e.g. 2022-01:2023-05")
    hist.add_argument("--cohort-level", choices=["matched", "included"], default="matched",
                      help="matched: every trauma call matched to an admission (comparable with a "
                           "feed without clinical notes). included: also apply dataset.exclusion.")
    hist.add_argument("--by-year", action="store_true",
                      help="Also write one profile per calendar year, for use as --context")
    hist.add_argument("--out", default="reports/datacheck/profiles", help="Output directory")
    hist.add_argument("--metadata", default="data/external/metadata.csv",
                      help="Path to metadata.csv (timestamp column and window offset per table)")
    hist.add_argument("--verbose", action="store_true")
    hist.set_defaults(func=cmd_profile_historic)

    comp = sub.add_parser("compare", help="Compare a candidate profile against a reference profile")
    comp.add_argument("--reference", required=True, help="Profile of the training data (JSON)")
    comp.add_argument("--candidate", required=True, help="Profile of the data to check (JSON)")
    comp.add_argument("--context", action="append", default=[],
                      help="Glob of further reference-side profiles (e.g. one per year); "
                           "may be given more than once")
    comp.add_argument("--out", default=None, help="Output directory "
                      "(default: reports/datacheck/<candidate>_vs_<reference>)")
    comp.add_argument("--config", default=None,
                      help="YAML with data_comparison.thresholds (default: configs/defaults.yaml)")
    comp.add_argument("--fail-on", choices=["severe", "warning"], default=None,
                      help="Exit with status 1 if findings of this level exist (default: never)")
    comp.add_argument("--no-plots", action="store_true")
    comp.set_defaults(func=cmd_compare)

    st = sub.add_parser("self-test", help="End-to-end run on synthetic data (no patient data needed)")
    st.add_argument("--out", default="reports/datacheck/selftest", help="Output directory")
    st.add_argument("--verbose", action="store_true")
    st.set_defaults(func=cmd_self_test)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

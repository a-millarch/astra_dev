"""Synthetic raw tables in ASTRA's raw schema, and named perturbations.

Used by the tests and by ``python -m astra.datacheck self-test``. Nothing here
is derived from patient data: identifiers are random hex strings, timestamps
are in 2030, and values are drawn from rough textbook ranges.

The tables follow ``docs/HANDOFF.md`` §4 as a CSV dump would deliver them
(timestamps and values as strings, lactate with a decimal comma, blood
pressure as ``"sys/dia"``, height in inches and weight in ounces).
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

# Rows of data/external/metadata.csv for the tables generated here.
SYNTHETIC_METADATA = {
    "ADTHaendelser": {"dt_col": "Flyt_ind", "offset": 0},
    "Procedurer": {"dt_col": "ServiceDatetime", "offset": 1},
    "Diagnoser": {"dt_col": "Noteret_dato", "offset": 1},
    "VitaleVaerdier": {"dt_col": "Registreringstidspunkt", "offset": 0},
    "Medicin": {"dt_col": "Administrationstidspunkt", "offset": 0},
    "Labsvar": {"dt_col": "Prøvetagningstidspunkt", "offset": 0},
    "ITAOversigtsrapport": {"dt_col": "Målingstidspunkt", "offset": 0},
    "Notater": {"dt_col": "Redigeringstidspunkt", "offset": 0},
    "EWS": {"dt_col": "Målingstidspunkt", "offset": 0},
}

_FMT = "%Y-%m-%d %H:%M:%S"
_OTHER_TIMESTAMPS = {"ADTHaendelser": ["Flyt_ud"]}   # besides the metadata column


def _ts(index: pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(index).strftime(_FMT).to_numpy()


def _expand(grid_hours, los_h, eligible=None):
    """Patient index and hour offset for every grid point inside the stay."""
    mask = np.asarray(grid_hours)[None, :] < los_h[:, None]
    if eligible is not None:
        mask &= eligible[:, None]
    p, g = np.nonzero(mask)
    return p, np.asarray(grid_hours)[g]


def make_raw_tables(n_patients: int = 300, n_other: int = 60, seed: int = 0,
                    start: str = "2030-01-01", days: int = 180,
                    with_notes: bool = False) -> Dict[str, pd.DataFrame]:
    """Generate raw tables for ``n_patients`` trauma admissions plus
    ``n_other`` admissions without a trauma call.

    Returns a dict keyed by table name: ``PatientInfo``, ``ADTHaendelser``,
    ``Procedurer``, ``VitaleVaerdier``, ``Labsvar``, ``Medicin``, ``EWS``,
    ``ITAOversigtsrapport``, ``Diagnoser`` and, with ``with_notes``,
    ``Notater``.
    """
    rng = np.random.default_rng(seed)
    n = n_patients + n_other
    cpr = np.array([rng.bytes(32).hex() for _ in range(n)])
    trauma = np.arange(n) < n_patients
    # Arrivals follow a day/evening pattern, so a clock shift is detectable.
    hour_weights = 1.0 + 2.5 * np.exp(-0.5 * ((np.arange(24) - 17) / 4.0) ** 2)
    arrival_min = (rng.integers(0, days, n) * 24 * 60
                   + rng.choice(24, n, p=hour_weights / hour_weights.sum()) * 60
                   + rng.integers(0, 60, n))
    t0 = pd.DatetimeIndex(pd.Timestamp(start) + pd.to_timedelta(arrival_min, unit="m"))
    los_h = np.clip(rng.lognormal(np.log(60), 1.0, n), 3, 24 * 40)
    end = t0 + pd.to_timedelta((los_h * 60).round(), unit="m")
    icu = rng.random(n) < 0.3
    died = rng.random(n) < 0.08

    def at(p, hours, jitter_min=5):
        jitter = rng.integers(0, jitter_min + 1, len(p))
        return t0[p] + pd.to_timedelta((np.asarray(hours) * 60).round() + jitter, unit="m")

    # ---- PatientInfo -------------------------------------------------------
    age = rng.integers(18, 91, n)
    dob = t0 - pd.to_timedelta(age * 365.25 + rng.integers(0, 365, n), unit="D")
    patient_info = pd.DataFrame({
        "CPR_hash": cpr,
        "Fødselsdato": pd.DatetimeIndex(dob).strftime("%Y-%m-%d"),
        "Dødsdato": np.where(died, _ts(end), None),
        "Køn": np.where(rng.random(n) < 0.68, "Mand", "Kvinde"),
    })

    # ---- ADT ----------------------------------------------------------------
    first = np.where(trauma,
                     np.where(rng.random(n) < 0.8, "RH TRAUMECENTER", "HGH AKUTMODTAGELSE"),
                     "BFH AKUTMODTAGELSE")
    second = np.where(icu, "RH INTENSIV 4131", "RH ORTOPÆDKIRURGISK SENGEAFSNIT")
    move = t0 + pd.Timedelta(hours=2)
    adt = pd.DataFrame({
        "CPR_hash": np.concatenate([cpr, cpr, cpr]),
        "ADT_haendelse": np.repeat(["Indlæggelse", "Flyt Ind", "Udskrivning"], n),
        "Flyt_ind": np.concatenate([_ts(t0), _ts(move), _ts(end)]),
        "Flyt_ud": np.concatenate([_ts(move), _ts(end), _ts(end)]),
        "Afsnit": np.concatenate([first, second, second]),
    })

    # ---- Procedurer ---------------------------------------------------------
    p_tr = np.nonzero(trauma)[0]
    other_codes = rng.choice(["KNFB20", "BGDA0", "UXCA00", "KJAH01"], n)
    procedures = pd.DataFrame({
        "CPR_hash": np.concatenate([cpr[p_tr], cpr]),
        "ServiceDatetime": np.concatenate([
            _ts(at(p_tr, rng.uniform(0, 0.5, len(p_tr)))),
            _ts(at(np.arange(n), rng.uniform(1, 3, n))),
        ]),
        "ProcedureCode": np.concatenate([np.repeat("BWST1F", len(p_tr)), other_codes]),
    })

    # ---- Vitals -------------------------------------------------------------
    grid = np.concatenate([np.arange(0.25, 6, 0.5), np.arange(6, 24, 2), np.arange(24, 240, 8)])
    p, h = _expand(grid, los_h)
    shift = rng.normal(0, 1, n)                     # per-patient severity
    blocks = []

    def vital(name, values, keep=0.85, who=None):
        sel = rng.random(len(p)) < keep
        if who is not None:
            sel &= who[p]
        blocks.append(pd.DataFrame({
            "CPR_hash": cpr[p[sel]],
            "Registreringstidspunkt": _ts(at(p[sel], h[sel])),
            "Vital_parametre": name,
            "Værdi": np.asarray(values)[sel],
        }))

    hr = np.clip(rng.normal(88 + 8 * shift[p], 14), 35, 190).round().astype(int)
    sbp = np.clip(rng.normal(125 - 6 * shift[p], 18), 50, 230).round().astype(int)
    dbp = np.clip(sbp * 0.6 + rng.normal(0, 7, len(p)), 30, 130).round().astype(int)
    bp = np.char.add(np.char.add(sbp.astype(str), "/"), dbp.astype(str))
    spo2 = np.clip(rng.normal(97, 2.2, len(p)), 80, 100).round().astype(int)
    rr = np.clip(rng.normal(18 + shift[p], 4), 6, 45).round().astype(int)
    temp = np.clip(rng.normal(36.9, 0.6, len(p)), 33, 40.5).round(1)
    vital("Puls", hr.astype(str))
    vital("BT", bp)
    vital("Saturation", spo2.astype(str))
    vital("Resp.frekvens", rr.astype(str), keep=0.6)
    vital("Temperatur", np.char.mod("%.1f", temp), keep=0.3)
    vital("ART inv BT", bp, keep=0.3, who=icu)
    has_hw = np.nonzero(rng.random(n) < 0.7)[0]
    for name, values in (("Højde", rng.normal(69, 3.5, len(has_hw)).round(1)),
                         ("Vægt", rng.normal(2800, 500, len(has_hw)).round())):
        blocks.append(pd.DataFrame({
            "CPR_hash": cpr[has_hw],
            "Registreringstidspunkt": _ts(at(has_hw, np.full(len(has_hw), 0.4))),
            "Vital_parametre": name,
            "Værdi": np.char.mod("%g", values),
        }))
    vitals = pd.concat(blocks, ignore_index=True)

    # ---- Labs ---------------------------------------------------------------
    p, h = _expand([0.5, 4.0, 20.0, 44.0], los_h)
    lactate = np.clip(rng.lognormal(np.log(1.8) + 0.25 * shift[p], 0.5), 0.3, 20)
    lab_values = {
        "LAKTAT;P(AB)": np.char.replace(np.char.mod("%.1f", lactate), ".", ","),
        "HÆMOGLOBIN;B": np.char.mod("%.1f", np.clip(rng.normal(8.0, 1.2, len(p)), 3, 12)),
        "LEUKOCYTTER;B": np.char.mod("%.1f", np.clip(rng.lognormal(np.log(10), 0.4, len(p)), 1, 60)),
        "BASE EXCESS;ECV": np.char.mod("%.1f", rng.normal(-1.5, 3, len(p))),
        "KREATININ;P": np.clip(rng.normal(80, 25, len(p)), 30, 400).round().astype(int).astype(str),
    }
    labs = pd.concat([
        pd.DataFrame({
            "CPR_hash": cpr[p],
            "Prøvetagningstidspunkt": _ts(at(p, h)),
            "BestOrd": name,
            "Resultatværdi": values,
        }) for name, values in lab_values.items()
    ], ignore_index=True)

    # ---- Medicin ------------------------------------------------------------
    p, h = _expand([0.3, 2.0, 8.0, 26.0, 50.0], los_h)
    atc = rng.choice(["N02AB03", "J01CR05", "B05BB01", "N01AX10", "C01CA03", "A02BC02"],
                     len(p), p=[0.3, 0.2, 0.25, 0.1, 0.05, 0.1])
    medicin = pd.DataFrame({
        "CPR_hash": cpr[p],
        "Administrationstidspunkt": _ts(at(p, h)),
        "Seponeringstidspunkt": None,
        "ATC": atc,
        "Handling": rng.choice(["Administreret", "Ordineret", "Ny pose"], len(p), p=[0.85, 0.1, 0.05]),
        "Administrationsdosis": rng.choice([1, 2, 5, 50, 100, 1000], len(p)).astype(float),
        "Dosisenhed": np.where(np.isin(atc, ["B05BB01", "N01AX10", "C01CA03"]), "ml/time", "mg"),
    })

    # ---- EWS (ward patients) -------------------------------------------------
    p, h = _expand([3.0, 9.0, 15.0, 27.0, 51.0, 99.0], los_h, eligible=~icu)
    sys_ = np.clip(rng.normal(125, 15, len(p)), 70, 200).round().astype(int).astype(str)
    dia_ = np.clip(rng.normal(75, 9, len(p)), 40, 120).round().astype(int).astype(str)
    ews_values = {
        "EWS korr. total score": np.clip(rng.poisson(1.5 + np.clip(shift[p], 0, None)), 0, 15).astype(str),
        "SAT (score)": np.char.add(np.clip(rng.normal(97, 2, len(p)), 85, 100).round().astype(int).astype(str), " (0)"),
        "BT (score)": np.char.add(np.char.add(np.char.add(sys_, "/"), dia_), " (0)"),
        "RF (score)": np.char.add(np.clip(rng.normal(17, 3, len(p)), 8, 40).round().astype(int).astype(str), " (0)"),
        "Temp. (score)": np.char.add(np.char.mod("%.1f", np.clip(rng.normal(36.9, 0.5, len(p)), 34, 40)), " (0)"),
    }
    ews = pd.concat([
        pd.DataFrame({
            "CPR_hash": cpr[p],
            "Målingstidspunkt": _ts(at(p, h)),
            "EWS_Måling": name,
            "Værdi": values,
        }) for name, values in ews_values.items()
    ], ignore_index=True)

    # ---- ICU flowsheet (ICU patients) ----------------------------------------
    p, h = _expand([3.0, 12.0, 24.0, 48.0, 96.0], los_h, eligible=icu)
    gcs = np.clip(15 - rng.poisson(2 + 2 * np.clip(shift[p], 0, None)), 3, 15)
    ita = pd.concat([
        pd.DataFrame({"CPR_hash": cpr[p], "Målingstidspunkt": _ts(at(p, h)),
                      "ITAOversigt_Måling": "GLASGOW COMA SCORE", "Værdi": gcs.astype(str)}),
        pd.DataFrame({"CPR_hash": cpr[p], "Målingstidspunkt": _ts(at(p, h)),
                      "ITAOversigt_Måling": "SAPS 3 SCORE",
                      "Værdi": rng.integers(30, 80, len(p)).astype(str)}).iloc[::3],
    ], ignore_index=True)

    # ---- Diagnoser ----------------------------------------------------------
    chronic = np.nonzero(rng.random(n) < 0.45)[0]
    noted = t0[chronic] - pd.to_timedelta(rng.integers(100, 3000, len(chronic)), unit="D")
    diagnoses = pd.DataFrame({
        "CPR_hash": np.concatenate([cpr[chronic], cpr[p_tr]]),
        "Diagnosekode": np.concatenate([
            rng.choice(["DI109A", "DE119A", "DJ449A", "DI509A"], len(chronic)),
            rng.choice(["DS065A", "DS720A", "DS270A", "DT068A"], len(p_tr)),
        ]),
        "Noteret_dato": np.concatenate([
            pd.DatetimeIndex(noted).strftime("%Y-%m-%d").to_numpy(),
            _ts(at(p_tr, np.full(len(p_tr), 5.0))),
        ]),
        "Løst_dato": None,
    })

    tables = {
        "PatientInfo": patient_info,
        "ADTHaendelser": adt,
        "Procedurer": procedures,
        "VitaleVaerdier": vitals,
        "Labsvar": labs,
        "Medicin": medicin,
        "EWS": ews,
        "ITAOversigtsrapport": ita,
        "Diagnoser": diagnoses,
    }

    if with_notes:
        when = _ts(at(p_tr, np.full(len(p_tr), 1.0)))
        iss = rng.integers(1, 50, len(p_tr)).astype(str)
        tables["Notater"] = pd.DataFrame({
            "CPR_hash": cpr[p_tr],
            "Redigeringstidspunkt": when,
            "Oprettelsestidspunkt": when,
            "Notetype": "Traumejournal",
            "Note": np.char.add("Traumemodtagelse. GCS 14. ISS ", iss),
        })
    return tables


# ============================================================================
# Perturbations — each returns a new dict; the input is not modified
# ============================================================================

def _copy(tables):
    return {name: df.copy() for name, df in tables.items()}


def rename_value(tables, table: str, column: str, old: str, new: str):
    """A parameter name is spelled differently in the other feed."""
    out = _copy(tables)
    out[table][column] = out[table][column].replace({old: new})
    return out


def rescale_values(tables, table: str, name_col: str, name: str, value_col: str,
                   factor: float, decimals: int = 1):
    """A parameter is delivered in another unit."""
    out = _copy(tables)
    df = out[table]
    sel = df[name_col] == name
    numeric = pd.to_numeric(df.loc[sel, value_col].astype(str).str.replace(",", "."), errors="coerce")
    df.loc[sel, value_col] = (numeric * factor).round(decimals).astype(str)
    return out


def drop_table(tables, table: str):
    """A table is not delivered."""
    return {name: df.copy() for name, df in tables.items() if name != table}


def date_only_timestamps(tables, table: str, column: str):
    """Timestamps lose their time-of-day component."""
    out = _copy(tables)
    out[table][column] = pd.to_datetime(out[table][column], format="mixed").dt.strftime("%Y-%m-%d")
    return out


def numeric_values(tables, table: str, column: str):
    """A value column is delivered as numbers instead of text."""
    out = _copy(tables)
    out[table][column] = pd.to_numeric(
        out[table][column].astype(str).str.replace(",", "."), errors="coerce")
    return out


def shift_timestamps(tables, hours: float, only: Optional[str] = None):
    """Timestamps are shifted, as with a UTC/local-time mix-up."""
    out = _copy(tables)
    for name, df in out.items():
        if only is not None and name != only:
            continue
        col = SYNTHETIC_METADATA.get(name, {}).get("dt_col")
        if col is None:
            continue
        for c in [col] + _OTHER_TIMESTAMPS.get(name, []):
            present = df[c].notna()
            df.loc[present, c] = (pd.to_datetime(df.loc[present, c], format="mixed")
                                  + pd.Timedelta(hours=hours)).dt.strftime(_FMT)
    return out


def thin_table(tables, table: str, keep: float, seed: int = 0):
    """Only a share of the rows is delivered."""
    out = _copy(tables)
    rng = np.random.default_rng(seed)
    df = out[table]
    out[table] = df[rng.random(len(df)) < keep].reset_index(drop=True)
    return out


def open_stays(tables, share: float, seed: int = 0):
    """Some patients are still admitted: their last ward stay has no end time
    and there is no discharge row."""
    out = _copy(tables)
    rng = np.random.default_rng(seed)
    adt = out["ADTHaendelser"]
    patients = adt["CPR_hash"].unique()
    still_in = set(patients[rng.random(len(patients)) < share])
    sel = adt["CPR_hash"].isin(still_in)
    adt = adt[~(sel & (adt["ADT_haendelse"] == "Udskrivning"))].copy()
    adt.loc[adt["CPR_hash"].isin(still_in) & (adt["ADT_haendelse"] == "Flyt Ind"), "Flyt_ud"] = None
    out["ADTHaendelser"] = adt.reset_index(drop=True)
    return out

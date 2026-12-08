"""What ASTRA reads from each raw table, and which raw values it consumes.

The column contract mirrors ``docs/HANDOFF.md`` §4. Which column is a table's
timestamp, and the window offset in days, come from
``data/external/metadata.csv`` (:func:`load_metadata`) exactly as in
``astra.data.filters.filter_subsets_inhospital`` — that file is not tracked in
git and must be present in each environment.

:func:`consumed_feature` answers "does the pipeline use this raw value, and as
what?" from ``astra.data.mappings`` and ``astra.data.composite_features``, so
the vocabulary section of a profile can tell a lost signal from an ignored
name.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from astra.data import composite_features as _cf
from astra.data.mappings import (
    BP_TYPES, EWS_MAP, EWS_TO_VITAL_PARAMETRE, HEIGHT_WEIGHT_MAP, ICU_MAP,
    INVASIVE_BP_TYPES, INVASIVE_VITALS_MAP, LABS_REVERSE_MAP,
    MEDICATION_ACTION_LIST, VITALS_MAP, classify_atc, classify_department,
)

TRAUMA_CALL_CODE = "BWST1F"          # astra.data.build_patient_info.define_historic_population
METADATA_PATH = "data/external/metadata.csv"
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TableSpec:
    name: str
    required: Tuple[str, ...]                 # columns the pipeline reads
    optional: Tuple[str, ...] = ()
    name_col: Optional[str] = None            # holds the parameter name
    value_col: Optional[str] = None           # holds the value; never exported verbatim
    vocab_cols: Tuple[str, ...] = ()          # code columns whose values may be exported
    filter_concept: Optional[str] = None      # key for astra.data.filters.collect_filter
    model_input: bool = True                  # False: findings cap at "info"
    if_absent: str = ""                       # consequence, from docs/HANDOFF.md §5


TABLES: Dict[str, TableSpec] = {t.name: t for t in [
    TableSpec(
        "PatientInfo", ("CPR_hash", "Fødselsdato", "Dødsdato", "Køn"),
        vocab_cols=("Køn",),
        if_absent="Fatal per patient: no AGE or SEX (PatientNotFoundError at inference).",
    ),
    TableSpec(
        "ADTHaendelser", ("CPR_hash", "ADT_haendelse", "Flyt_ind", "Flyt_ud", "Afsnit"),
        vocab_cols=("ADT_haendelse", "Afsnit"), filter_concept="ADTHaendelser",
        if_absent="Fatal per patient: no trajectory can be built.",
    ),
    TableSpec(
        "Procedurer", ("CPR_hash", "ServiceDatetime", "ProcedureCode"),
        vocab_cols=("ProcedureCode",), model_input=False,
        if_absent=f"{TRAUMA_CALL_CODE} trauma calls cannot define the cohort; trauma receptions "
                  "must be supplied, or each patient's first admission in the period is used.",
    ),
    TableSpec(
        "VitaleVaerdier", ("CPR_hash", "Registreringstidspunkt", "Vital_parametre", "Værdi"),
        optional=("Værdi_Omregnet",),
        name_col="Vital_parametre", value_col="Værdi", vocab_cols=("Vital_parametre",),
        filter_concept="VitaleVaerdier",
        if_absent="All vitals channels empty; HEIGHT/WEIGHT missing; no invasive-monitoring events.",
    ),
    TableSpec(
        "Labsvar", ("CPR_hash", "Prøvetagningstidspunkt", "BestOrd", "Resultatværdi"),
        name_col="BestOrd", value_col="Resultatværdi", vocab_cols=("BestOrd",),
        filter_concept="Labsvar",
        if_absent="Lab channels (lactate, haemoglobin, base excess, leukocytes, TEG) empty.",
    ),
    TableSpec(
        "Medicin", ("CPR_hash", "Administrationstidspunkt", "ATC", "Handling"),
        optional=("Seponeringstidspunkt", "Administrationsdosis", "Dosisenhed"),
        vocab_cols=("ATC", "Handling", "Dosisenhed"), filter_concept="Medicin",
        if_absent="All medication channels zero.",
    ),
    TableSpec(
        "ITAOversigtsrapport", ("CPR_hash", "Målingstidspunkt", "ITAOversigt_Måling", "Værdi"),
        name_col="ITAOversigt_Måling", value_col="Værdi", vocab_cols=("ITAOversigt_Måling",),
        filter_concept="ITAOversigtsrapport",
        if_absent="GCS only from notes (if Notater is present), otherwise empty.",
    ),
    TableSpec(
        "EWS", ("CPR_hash", "Målingstidspunkt", "EWS_Måling", "Værdi"),
        name_col="EWS_Måling", value_col="Værdi", vocab_cols=("EWS_Måling",),
        filter_concept="EWS",
        if_absent="EWS score channel empty, and vitals lose the EWS-sourced measurements.",
    ),
    TableSpec(
        "Notater", ("CPR_hash", "Redigeringstidspunkt", "Note", "Notetype"),
        optional=("Oprettelsestidspunkt",), vocab_cols=("Notetype",),
        if_absent="No ISS from notes, no GCS from notes, no cardiac-arrest or intubation "
                  "events; the trauma-keyword cohort rule cannot be applied.",
    ),
    TableSpec(
        "Diagnoser", ("CPR_hash", "Diagnosekode", "Noteret_dato", "Løst_dato"),
        vocab_cols=("Diagnosekode",),
        if_absent="ASMT_ELIX silently becomes 0.0 (not marked missing); no computed ISS.",
    ),
]}

# Derived concepts that have no raw table of their own (historic: interim pickles).
DERIVED_CONCEPTS = {
    "ISS_notes": "Injury Severity Score extracted from clinical notes.",
    "ISS_computed": "Injury Severity Score computed from diagnosis codes (R icdpicr) "
                    "or supplied by the data source.",
    "Events": "Cardiac arrest and intubation events extracted from clinical notes.",
}


# ============================================================================
# metadata.csv
# ============================================================================

def load_metadata(path: str = METADATA_PATH) -> Dict[str, dict]:
    """Timestamp column and window offset per table: ``{name: {"dt_col", "offset"}}``.

    A relative ``path`` is looked up in the working directory first and then
    in the repository root (a notebook's working directory is rarely the
    repository root).
    """
    p = Path(path)
    if not p.is_file() and not p.is_absolute() and (_REPO_ROOT / p).is_file():
        p = _REPO_ROOT / p
    if not p.is_file():
        raise FileNotFoundError(
            f"{path} not found in the working directory ({Path.cwd()}) or in {_REPO_ROOT}. "
            "It defines each table's timestamp column and window offset and is not "
            "tracked in git — copy it into this environment (it ships with the "
            "handoff bundle)."
        )
    meta = pd.read_csv(p)
    return {
        str(r.filename): {"dt_col": str(r.dt_colname), "offset": int(r.ts_offset)}
        for r in meta.itertuples()
    }


# ============================================================================
# Consumed raw values
# ============================================================================

def _composite_atc() -> Tuple[frozenset, Tuple[str, ...]]:
    """Full ATC codes and prefixes read by the composite medication features."""
    codes, prefixes = set(), []
    for name, obj in vars(_cf).items():
        if not name.isupper() or name == "INFUSION_UNITS":
            continue
        if isinstance(obj, frozenset):
            codes |= {c for c in obj if isinstance(c, str)}
        elif name.endswith("_PREFIX") and isinstance(obj, str):
            prefixes.append(obj)
        elif name.endswith("_PREFIXES") and isinstance(obj, tuple):
            prefixes.extend(obj)
    prefixes.append("J01")                      # abx_tier / abx_n_concurrent
    return frozenset(codes), tuple(prefixes)


_COMPOSITE_CODES, _COMPOSITE_PREFIXES = _composite_atc()
_INFUSION_UNITS = {u.lower() for u in _cf.INFUSION_UNITS}


def _dropped(cfg: dict, concept: str) -> set:
    return {str(x) for x in (cfg.get("drop_features", {}).get(concept) or [])}


def consumed_feature(table: str, column: str, value, cfg: dict) -> Optional[str]:
    """Model feature a raw value feeds, or ``None`` if the pipeline ignores it.

    Features removed by ``cfg['drop_features']`` count as ignored.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    value = str(value)

    if (table, column) == ("VitaleVaerdier", "Vital_parametre"):
        if value in BP_TYPES:
            feat = "SBP"
        else:
            feat = VITALS_MAP.get(value) or HEIGHT_WEIGHT_MAP.get(value)
        return None if feat is None or feat in _dropped(cfg, "VitaleVaerdier") else feat

    if (table, column) == ("Labsvar", "BestOrd"):
        feat = LABS_REVERSE_MAP.get(value)
        return None if feat is None or feat in _dropped(cfg, "Labsvar") else feat

    if (table, column) == ("ITAOversigtsrapport", "ITAOversigt_Måling"):
        # filter_ita renames but does not filter: every name becomes a channel
        # unless dropped by config.
        dropped = _dropped(cfg, "ITAOversigtsrapport")
        feat = ICU_MAP.get(value, value)
        return None if feat in dropped or value in dropped else feat

    if (table, column) == ("EWS", "EWS_Måling"):
        if value in EWS_MAP:
            return EWS_MAP[value]
        vital = EWS_TO_VITAL_PARAMETRE.get(value)
        if vital is not None:
            return consumed_feature("VitaleVaerdier", "Vital_parametre", vital, cfg)
        return None

    if (table, column) == ("Medicin", "Handling"):
        return "administration" if value in MEDICATION_ACTION_LIST else None

    if (table, column) == ("Medicin", "ATC"):
        if value in _COMPOSITE_CODES or value.startswith(_COMPOSITE_PREFIXES):
            return "composite"
        return classify_atc(value)

    if (table, column) == ("Medicin", "Dosisenhed"):
        return "infusion_unit" if value.strip().lower() in _INFUSION_UNITS else None

    if (table, column) == ("ADTHaendelser", "ADT_haendelse"):
        return {"Indlæggelse": "admission", "Flyt Ind": "transfer_in"}.get(value)

    if (table, column) == ("ADTHaendelser", "Afsnit"):
        return classify_department(value)

    if (table, column) == ("PatientInfo", "Køn"):
        return {"Mand": "Male", "Kvinde": "Female"}.get(value)

    if (table, column) == ("Procedurer", "ProcedureCode"):
        return "trauma_call" if value == TRAUMA_CALL_CODE else None

    return None


def invasive_category(vital_name) -> Optional[str]:
    """Invasive-monitoring event a raw vital name emits (``filter_vitals``)."""
    if vital_name in INVASIVE_BP_TYPES:
        return "arterial_bp"
    return INVASIVE_VITALS_MAP.get(vital_name)


def feature_names_for_raw(table: str, value, cfg: dict) -> Tuple[str, ...]:
    """Filter-output FEATURE names a raw name contributes rows to (used for
    the per-feature "named" row count)."""
    spec = TABLES[table]
    if spec.name_col is None:
        return ()
    if table == "VitaleVaerdier":
        if value in BP_TYPES:
            return ("SBP", "DBP")
        feat = VITALS_MAP.get(value)
        return (feat,) if feat else ()
    feat = consumed_feature(table, spec.name_col, value, cfg)
    if table == "EWS" and value in EWS_TO_VITAL_PARAMETRE:
        return ()                               # rows go to the vitals filter
    return (feat,) if feat else ()

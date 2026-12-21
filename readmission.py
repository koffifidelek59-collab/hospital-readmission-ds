"""Shared code of the AMDOR week-3 project (hospital readmission risk, programme 03).

One module, used by the notebook, the data pipeline script, the API and the tests, so that the same cleaning rules,
the same feature definitions and the same preprocessing are applied everywhere (one source of truth).

Sections
    1. Reading the raw file and the official code tables
    2. Curation: missing markers, types, labels, target, derived groups  -> curated dataset v1.0
    3. Validation checks, run at every pipeline run
    4. Model inputs: the feature list, the patient-aware split and the preprocessing
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "1.0"
SEED = 42
MISSING_MARKER = "?"

# ------------------------------------------------------------------ 1. raw file and code tables
RAW_COLUMNS = 49
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
         "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
         "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
         "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
           "number_emergency", "number_inpatient", "number_diagnoses"]


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read diabetic_data.csv as text, so that no value is converted silently ('?' and 'None' stay as written)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.shape[1] != RAW_COLUMNS:
        raise ValueError(f"expected {RAW_COLUMNS} columns, found {df.shape[1]}")
    return df


def read_code_tables(path: str | Path) -> dict[str, dict[int, str]]:
    """Read IDS_mapping.csv (three tables stacked in one file, published with the UCI release of the data)."""
    tables, current = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = [p.strip().strip('"') for p in line.split(",", 1)]
        if len(parts) < 2 or parts[0] == "":
            current = None
            continue
        if parts[1] == "description":
            current = parts[0]
            tables[current] = {}
        elif current is not None:
            tables[current][int(parts[0])] = parts[1].strip().rstrip(".").strip()
    return tables


# ------------------------------------------------------------------ 2. curation
# Discharge dispositions after which a readmission cannot happen (death or hospice care). They stay in the
# analytics data, flagged, and are removed from the modelling data (the event is not possible).
EXPIRED = {11, 19, 20, 21}
HOSPICE = {13, 14}

ADMISSION_TYPE_GROUP = {1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Other (newborn, trauma)",
                        7: "Other (newborn, trauma)", 5: "Not recorded", 6: "Not recorded", 8: "Not recorded"}
ADMISSION_SOURCE_GROUP = {7: "Emergency room", 1: "Referral", 2: "Referral", 3: "Referral",
                          4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer", 18: "Transfer", 22: "Transfer",
                          25: "Transfer", 26: "Transfer", 9: "Not recorded", 15: "Not recorded", 17: "Not recorded",
                          20: "Not recorded", 21: "Not recorded"}
DISCHARGE_GROUP = {1: "Home", 6: "Home with health service", 8: "Home with health service",
                   3: "Care facility", 4: "Care facility", 5: "Care facility", 15: "Care facility",
                   22: "Care facility", 23: "Care facility", 24: "Care facility", 30: "Care facility",
                   2: "Other hospital", 10: "Other hospital", 27: "Other hospital", 28: "Other hospital",
                   29: "Other hospital", 7: "Left against advice",
                   9: "Outpatient or same hospital", 12: "Outpatient or same hospital",
                   16: "Outpatient or same hospital", 17: "Outpatient or same hospital",
                   18: "Not recorded", 25: "Not recorded", 26: "Not recorded",
                   11: "Expired", 19: "Expired", 20: "Expired", 21: "Expired", 13: "Hospice", 14: "Hospice"}

# ICD-9-CM chapters (code ranges of the classification); diabetes (250.xx) is separated from its chapter.
ICD9_CHAPTERS = [(1, 139, "Infectious"), (140, 239, "Neoplasms"), (240, 279, "Endocrine (not diabetes)"),
                 (280, 289, "Blood"), (290, 319, "Mental"), (320, 389, "Nervous system"),
                 (390, 459, "Circulatory"), (460, 519, "Respiratory"), (520, 579, "Digestive"),
                 (580, 629, "Genitourinary"), (630, 679, "Pregnancy"), (680, 709, "Skin"),
                 (710, 739, "Musculoskeletal"), (740, 759, "Congenital"), (760, 779, "Perinatal"),
                 (780, 799, "Symptoms, ill-defined"), (800, 999, "Injury and poisoning")]


def icd9_group(code) -> str:
    """Broad diagnosis group of one ICD-9-CM code (string such as '428', '250.83', 'V57' or 'E888')."""
    if code is None or code is pd.NA or (isinstance(code, float) and np.isnan(code)) or code == MISSING_MARKER:
        return "Missing"
    code = str(code)
    if code[0] == "V":
        return "Supplementary (V codes)"
    if code[0] == "E":
        return "External causes (E codes)"
    value = float(code)
    if 250 <= value < 251:
        return "Diabetes"
    for lo, hi, name in ICD9_CHAPTERS:
        if lo <= int(value) <= hi:
            return name
    return "Missing"


def band(series: pd.Series, edges: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(series, bins=edges, labels=labels, right=True).astype(str)


def curate(raw: pd.DataFrame, codes: dict[str, dict[int, str]]) -> pd.DataFrame:
    """Curated analytics dataset v1.0: one row per encounter, every raw column kept (cleaned) plus derived fields."""
    df = raw.copy()
    # missing markers: '?' everywhere, and 'Unknown/Invalid' in gender (3 rows); 'None' in the two lab fields means
    # "test not done", a real answer, so it is kept and renamed.
    df = df.replace({MISSING_MARKER: pd.NA})
    df["gender"] = df["gender"].replace({"Unknown/Invalid": pd.NA})
    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].replace({"None": "Not measured"})
    for col in NUMERIC + ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
    df["patient_nbr"] = df["patient_nbr"].astype("int64")
    # official labels of the three coded fields
    for col, table in [("admission_type_id", "admission_type_id"), ("discharge_disposition_id", "discharge_disposition_id"),
                       ("admission_source_id", "admission_source_id")]:
        df[col.replace("_id", "_label")] = df[col].map(codes[table]).fillna("Code not in table")
    df["admission_type_group"] = df["admission_type_id"].map(ADMISSION_TYPE_GROUP).fillna("Other")
    df["admission_source_group"] = df["admission_source_id"].map(ADMISSION_SOURCE_GROUP).fillna("Other")
    df["discharge_group"] = df["discharge_disposition_id"].map(DISCHARGE_GROUP).fillna("Not recorded")
    df["readmission_possible"] = ~df["discharge_disposition_id"].isin(EXPIRED | HOSPICE)
    # target: '<30' is the positive class; the three-class field is kept for description
    df["readmit_30"] = (df["readmitted"] == "<30").astype("int8")
    # derived groups used by the analyses and the model
    df["age_band"] = df["age"].str.strip("[)").str.replace("-", "–")
    df["age_years"] = df["age"].str.extract(r"\[(\d+)-").astype(int)[0] + 5           # middle of the 10-year band
    df["los_band"] = band(df["time_in_hospital"], [0, 3, 6, 9, 14], ["1–3", "4–6", "7–9", "10–14"])
    for col in ["number_inpatient", "number_emergency", "number_outpatient"]:
        df[col + "_band"] = df[col].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    df["medications_band"] = band(df["num_medications"], [0, 10, 20, 30, 100], ["1–10", "11–20", "21–30", "31+"])
    for i in (1, 2, 3):
        df[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    df["n_drugs_used"] = (df[DRUGS] != "No").sum(axis=1).astype("int64")
    df["n_drugs_changed"] = df[DRUGS].isin(["Up", "Down"]).sum(axis=1).astype("int64")
    df["prior_visits"] = df["number_inpatient"] + df["number_emergency"] + df["number_outpatient"]
    return df


# ------------------------------------------------------------------ 3. validation
CHECKPOINTS = {"rows": 101_766, "unique_patients": 71_518, "<30": 11_357, ">30": 35_545, "NO": 54_864}


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """The checks of the brief, run on every pipeline run. Returns one row per check with PASS or FAIL."""
    counts = df["readmitted"].value_counts()
    rows = [("Row count", len(df), CHECKPOINTS["rows"]),
            ("Unique patients", df["patient_nbr"].nunique(), CHECKPOINTS["unique_patients"]),
            ("Class <30", int(counts.get("<30", 0)), CHECKPOINTS["<30"]),
            ("Class >30", int(counts.get(">30", 0)), CHECKPOINTS[">30"]),
            ("Class NO", int(counts.get("NO", 0)), CHECKPOINTS["NO"]),
            ("Duplicate rows", int(df.duplicated().sum()), 0),
            ("'?' left in the data", int((df.astype(str) == MISSING_MARKER).sum().sum()), 0),
            ("Readmitted values outside {<30, >30, NO}", int((~df["readmitted"].isin(["<30", ">30", "NO"])).sum()), 0),
            ("Binary target equals (readmitted == '<30')", int((df["readmit_30"] != (df["readmitted"] == "<30")).sum()), 0),
            ("Codes absent from the official tables", int((df[["admission_type_label", "discharge_disposition_label",
                                                               "admission_source_label"]] == "Code not in table").sum().sum()), 0),
            ("time_in_hospital outside 1–14 days", int((~df["time_in_hospital"].between(1, 14)).sum()), 0)]
    out = pd.DataFrame(rows, columns=["check", "observed", "expected"])
    out["result"] = np.where(out["observed"] == out["expected"], "PASS", "FAIL")
    return out


# ------------------------------------------------------------------ 4. model inputs
# Variables known at the moment of discharge, which is when the estimate would be made. Excluded on purpose:
# patient_nbr (grouping key only), readmitted (outcome), race and gender (sensitive attributes, kept for the
# subgroup audit only), weight (97 % missing), payer_code (administrative, 40 % missing), raw diagnosis codes
# (700+ values, replaced by their groups) and the 21 rarely used drugs (summarised by two counts).
NUM_FEATURES = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "n_drugs_used", "n_drugs_changed"]
CAT_FEATURES = ["admission_type_group", "admission_source_group", "discharge_group", "medical_specialty_group",
                "diag_1_group", "diag_2_group", "diag_3_group", "max_glu_serum", "A1Cresult",
                "insulin", "metformin", "change", "diabetesMed"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "readmit_30"
GROUP = "patient_nbr"
SPECIALTIES = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General",
               "Nephrology", "Orthopedics", "Radiologist", "Pulmonology", "Psychiatry"]


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Modelling data v1.0: encounters after which a readmission is possible, the features, the target and the
    grouping key. Missing medical specialty becomes an explicit, documented 'Not recorded' level."""
    m = df.loc[df["readmission_possible"]].copy()
    spec = m["medical_specialty"].astype("string")
    m["medical_specialty_group"] = np.where(spec.isna(), "Not recorded",
                                            np.where(spec.isin(SPECIALTIES), spec, "Other specialty"))
    for col in ["diag_1_group", "diag_2_group", "diag_3_group"]:
        m[col] = m[col].astype(str)
    m["row_id"] = m.index                     # position in the curated dataset (to join the audit fields back)
    return m[[GROUP, "row_id"] + FEATURES + [TARGET]].reset_index(drop=True)


def patient_split(frame: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Patient-aware split: about 70 % of the encounters for training, 15 % for validation and 15 % for test, every
    patient in one set only, the share of <30 encounters kept equal in the three sets.
    StratifiedGroupKFold with 20 folds: folds 0-2 are the test set, 3-5 the validation set, the rest training."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(frame), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(frame, frame[TARGET], frame[GROUP])):
        fold[idx] = k
    return pd.Series(np.select([fold < 3, fold < 6], ["test", "validation"], "train"), index=frame.index, name="split")


def preprocessor(scale: bool):
    """One-hot encoding of the categorical inputs (unknown levels ignored at inference), and standardisation of the
    numeric inputs for the linear model. Fitted inside each model pipeline, on training data only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("num", num, NUM_FEATURES),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)],
                             verbose_feature_names_out=False)


def original_feature(encoded_name: str) -> str:
    """Name of the input variable behind one encoded column (for example 'discharge_group_Home' -> 'discharge_group')."""
    for f in sorted(FEATURES, key=len, reverse=True):
        if encoded_name == f or encoded_name.startswith(f + "_"):
            return f
    return encoded_name

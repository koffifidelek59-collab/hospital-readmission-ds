"""Readmission risk model, version 1.1: the feature step that turns the raw fields of one discharge into the 20 model
inputs. It works row by row (no whole-file step), so the saved pipeline takes raw fields and returns a risk.

Changes from version 1.0, agreed in the joint review of the Data Science track:
    - diagnosis groups of Strack et al. (2014) instead of ICD-9 chapters (same score, half the levels);
    - codes outside every group become 'Other' (never 'Missing');
    - four inputs removed (max_glu_serum, n_drugs_changed, diabetesMed, change), chosen by grouped 5-fold
      cross-validation on the training patients only;
    - gender and race are not inputs (kept for the subgroup audit only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

VERSION = "1.1.0"

# ============================================================================================
# @title 1. Raw fields expected for one discharge (same names and codes as diabetic_data.csv)
# ============================================================================================
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
         "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
         "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
         "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
RAW_NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
               "number_emergency", "number_inpatient", "number_diagnoses"]
RAW_CODES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
RAW_TEXT = ["age", "medical_specialty", "diag_1", "diag_2", "diag_3", "A1Cresult"]
RAW_FIELDS = ["age"] + RAW_CODES + RAW_NUMERIC + ["medical_specialty", "diag_1", "diag_2", "diag_3", "A1Cresult"] + DRUGS

AGE_BANDS = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]
DRUG_VALUES = {"No", "Steady", "Up", "Down"}
A1C_VALUES = {"None", "Norm", ">7", ">8"}
EXCLUDED_DISCHARGE = {11, 13, 14, 19, 20, 21}      # death or hospice: a readmission is not possible, no score

# ============================================================================================
# @title 2. Groups of the coded fields (same rules as version 1.0)
# ============================================================================================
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
                   18: "Not recorded", 25: "Not recorded", 26: "Not recorded"}
SPECIALTIES = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General",
               "Nephrology", "Orthopedics", "Radiologist", "Pulmonology", "Psychiatry"]


def strack_group(code) -> str:
    """Diagnosis group of one ICD-9-CM code, following Strack et al. (2014), Table 2.
    Missing code -> 'Missing'; V and E codes and any code outside the listed ranges -> 'Other'."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Missing"
    c = str(code).strip()
    if c in ("", "?", "nan", "<NA>"):
        return "Missing"
    if c[0] in ("V", "E"):
        return "Other"
    try:
        v = float(c)
    except ValueError:
        return "Other"
    i = int(v)
    if 390 <= i <= 459 or i == 785:
        return "Circulatory"
    if 460 <= i <= 519 or i == 786:
        return "Respiratory"
    if 520 <= i <= 579 or i == 787:
        return "Digestive"
    if i == 250:
        return "Diabetes"
    if 800 <= i <= 999:
        return "Injury"
    if 710 <= i <= 739:
        return "Musculoskeletal"
    if 580 <= i <= 629 or i == 788:
        return "Genitourinary"
    if 140 <= i <= 239:
        return "Neoplasms"
    return "Other"


# ============================================================================================
# @title 3. The 20 model inputs
# ============================================================================================
NUM_FEATURES = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "n_drugs_used"]
CAT_FEATURES = ["admission_type_group", "admission_source_group", "discharge_group", "medical_specialty_group",
                "diag_1_group", "diag_2_group", "diag_3_group", "A1Cresult", "insulin", "metformin"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def check_raw(raw: pd.DataFrame) -> list[str]:
    """Problems found in raw records (empty list when every record is valid). Used before scoring."""
    problems = [f"missing field: {c}" for c in RAW_FIELDS if c not in raw.columns]
    if problems:
        return problems
    r = raw.astype(str)
    for col, allowed in [("age", set(AGE_BANDS)), ("A1Cresult", A1C_VALUES)] + [(d, DRUG_VALUES) for d in DRUGS]:
        bad = ~r[col].isin(allowed)
        if bad.any():
            problems.append(f"{col}: value(s) not allowed {sorted(r.loc[bad, col].unique())[:5]}")
    for col in RAW_NUMERIC + RAW_CODES:
        if pd.to_numeric(r[col], errors="coerce").isna().any():
            problems.append(f"{col}: not a whole number")
    if not problems:
        excl = pd.to_numeric(r["discharge_disposition_id"]).isin(EXCLUDED_DISCHARGE)
        if excl.any():
            problems.append(f"discharge_disposition_id in {sorted(EXCLUDED_DISCHARGE)} (death or hospice): "
                            f"{int(excl.sum())} record(s) out of scope")
    return problems


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw fields of each discharge -> the 20 model inputs. Row by row: the result of one row never depends on
    another row."""
    r = raw[RAW_FIELDS].astype(str).replace({"?": np.nan})
    out = pd.DataFrame(index=raw.index)
    out["age_years"] = r["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5          # middle of the 10-year band
    for c in RAW_NUMERIC:
        out[c] = pd.to_numeric(r[c]).astype("int64")
    out["n_drugs_used"] = (r[DRUGS] != "No").sum(axis=1).astype("int64")
    codes = {c: pd.to_numeric(r[c]).astype("int64") for c in RAW_CODES}
    out["admission_type_group"] = codes["admission_type_id"].map(ADMISSION_TYPE_GROUP).fillna("Other")
    out["admission_source_group"] = codes["admission_source_id"].map(ADMISSION_SOURCE_GROUP).fillna("Other")
    out["discharge_group"] = codes["discharge_disposition_id"].map(DISCHARGE_GROUP).fillna("Not recorded")
    spec = r["medical_specialty"]
    out["medical_specialty_group"] = np.where(spec.isna(), "Not recorded",
                                              np.where(spec.isin(SPECIALTIES), spec, "Other specialty"))
    for i in (1, 2, 3):
        out[f"diag_{i}_group"] = r[f"diag_{i}"].map(strack_group)
    out["A1Cresult"] = r["A1Cresult"].replace({"None": "Not measured"})
    out["insulin"] = r["insulin"]
    out["metformin"] = r["metformin"]
    return out[FEATURES]


class RawFeatures(BaseEstimator, TransformerMixin):
    """First step of the saved pipeline: raw fields in, 20 model inputs out (nothing is learned here)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return build_features(pd.DataFrame(X))


def make_pipeline(classifier):
    """Feature step + one-hot encoding (unknown levels ignored) + the classifier."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    prep = ColumnTransformer([("num", "passthrough", NUM_FEATURES),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)],
                             verbose_feature_names_out=False)
    return Pipeline([("features", RawFeatures()), ("prep", prep), ("clf", classifier)])

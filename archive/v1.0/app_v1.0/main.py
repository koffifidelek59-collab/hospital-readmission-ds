"""Readmission risk API (AMDOR week 3, programme 03). Learning and research prototype, not a clinical tool.

Run from the project folder:   uvicorn app.main:app --reload
Then open http://127.0.0.1:8000 (form) or http://127.0.0.1:8000/docs (interactive documentation).

Routes
    GET  /          small HTML form that calls /predict
    GET  /health    status, model version and threshold
    GET  /schema    the input contract: fields, types, allowed values and ranges
    POST /predict   estimate for one encounter at discharge

The request is turned into a one-row copy of the raw file and passed through readmission.curate() and
readmission.model_frame(), the same code used to build the training data: training and inference share one
preprocessing path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import readmission as R  # noqa: E402

MODEL = joblib.load(ROOT / "models" / "readmission_xgb.joblib")
META = json.loads((ROOT / "models" / "model_metadata.json").read_text())
CODES = R.read_code_tables(ROOT / "data" / "reference" / "IDS_mapping.csv")
THRESHOLD = float(META["threshold"])
DISCLAIMER = ("Learning and research prototype. This estimate describes a statistical association in historical data; "
              "it is not a diagnosis, a treatment recommendation or a clinical instruction.")
STATUS = Literal["No", "Steady", "Up", "Down"]
OTHER_DRUGS = [d for d in R.DRUGS if d not in ("insulin", "metformin")]
AGE_BANDS = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
LABELS = {"number_inpatient": "inpatient stays in the past year", "number_emergency": "emergency visits in the past year",
          "number_outpatient": "outpatient visits in the past year", "discharge_group": "discharge destination",
          "number_diagnoses": "number of diagnoses", "time_in_hospital": "length of stay",
          "num_medications": "number of medications", "num_lab_procedures": "number of laboratory tests",
          "num_procedures": "number of procedures", "age_years": "age", "admission_source_group": "admission source",
          "admission_type_group": "admission type", "medical_specialty_group": "admitting specialty",
          "diag_1_group": "primary diagnosis group", "diag_2_group": "secondary diagnosis group",
          "diag_3_group": "additional diagnosis group", "n_drugs_used": "diabetes drugs used",
          "n_drugs_changed": "diabetes drugs changed", "insulin": "insulin", "metformin": "metformin",
          "change": "medication change", "diabetesMed": "diabetes medication", "A1Cresult": "HbA1c test",
          "max_glu_serum": "glucose serum test"}


class Encounter(BaseModel):
    """One inpatient encounter of a patient with diabetes, described at discharge with the approved,
    non-identifying fields of diabetic_data.csv (same names and codes)."""
    age: Literal[tuple(AGE_BANDS)] = Field(..., description="age band, as in the file, e.g. [70-80)")
    admission_type_id: int = Field(..., ge=1, le=8)
    discharge_disposition_id: int = Field(..., ge=1, le=30)
    admission_source_id: int = Field(..., ge=1, le=26)
    time_in_hospital: int = Field(..., ge=1, le=14, description="length of stay, days")
    medical_specialty: Optional[str] = Field(None, description="admitting specialty, null if not recorded")
    num_lab_procedures: int = Field(..., ge=0, le=200)
    num_procedures: int = Field(..., ge=0, le=20)
    num_medications: int = Field(..., ge=0, le=150)
    number_outpatient: int = Field(..., ge=0, le=100, description="outpatient visits in the year before")
    number_emergency: int = Field(..., ge=0, le=100, description="emergency visits in the year before")
    number_inpatient: int = Field(..., ge=0, le=100, description="inpatient stays in the year before")
    diag_1: Optional[str] = Field(None, description="primary diagnosis, ICD-9-CM code, e.g. 428 or 250.83")
    diag_2: Optional[str] = None
    diag_3: Optional[str] = None
    number_diagnoses: int = Field(..., ge=1, le=20)
    max_glu_serum: Literal["None", "Norm", ">200", ">300"] = "None"
    A1Cresult: Literal["None", "Norm", ">7", ">8"] = "None"
    insulin: STATUS = "No"
    metformin: STATUS = "No"
    other_diabetes_drugs: dict[str, STATUS] = Field(default_factory=dict,
                                                    description="status of any of the 21 other drugs; absent = No")
    change: Literal["No", "Ch"] = "No"
    diabetesMed: Literal["Yes", "No"] = "No"

    @field_validator("diag_1", "diag_2", "diag_3")
    @classmethod
    def icd9(cls, v):
        if v is None:
            return v
        v = v.strip().upper()
        try:
            if v[0] in "VE":
                int(v[1:].split(".")[0])
            else:
                float(v)
        except (ValueError, IndexError):
            raise ValueError("expected an ICD-9-CM code such as 428, 250.83, V57 or E888")
        return v

    @field_validator("other_diabetes_drugs")
    @classmethod
    def known_drugs(cls, v):
        unknown = sorted(set(v) - set(OTHER_DRUGS))
        if unknown:
            raise ValueError(f"unknown drug(s) {unknown}; allowed: {OTHER_DRUGS}")
        return v


def to_features(e: Encounter) -> pd.DataFrame:
    """Build a one-row copy of the raw file and apply the training curation to it."""
    if e.admission_type_id not in CODES["admission_type_id"]:
        raise HTTPException(422, f"admission_type_id {e.admission_type_id} is not in the official code table")
    if e.discharge_disposition_id not in CODES["discharge_disposition_id"]:
        raise HTTPException(422, f"discharge_disposition_id {e.discharge_disposition_id} is not in the official code table")
    if e.admission_source_id not in CODES["admission_source_id"]:
        raise HTTPException(422, f"admission_source_id {e.admission_source_id} is not in the official code table")
    if e.discharge_disposition_id in R.EXPIRED | R.HOSPICE:
        raise HTTPException(422, "out of scope: the discharge code means death or hospice care, after which the model "
                                 "was not trained to estimate a readmission")
    row = {c: "No" for c in R.DRUGS}
    row.update({d: s for d, s in e.other_diabetes_drugs.items()})
    row.update(insulin=e.insulin, metformin=e.metformin, patient_nbr="0", race="?", gender="?", weight="?", payer_code="?",
               age=e.age, admission_type_id=str(e.admission_type_id), discharge_disposition_id=str(e.discharge_disposition_id),
               admission_source_id=str(e.admission_source_id), time_in_hospital=str(e.time_in_hospital),
               medical_specialty=e.medical_specialty or "?", num_lab_procedures=str(e.num_lab_procedures),
               num_procedures=str(e.num_procedures), num_medications=str(e.num_medications),
               number_outpatient=str(e.number_outpatient), number_emergency=str(e.number_emergency),
               number_inpatient=str(e.number_inpatient), diag_1=e.diag_1 or "?", diag_2=e.diag_2 or "?",
               diag_3=e.diag_3 or "?", number_diagnoses=str(e.number_diagnoses), max_glu_serum=e.max_glu_serum,
               A1Cresult=e.A1Cresult, change=e.change, diabetesMed=e.diabetesMed, readmitted="NO")
    raw = pd.DataFrame([row])
    return R.model_frame(R.curate(raw, CODES))[R.FEATURES]


def explain(x: pd.DataFrame, k: int = 3) -> list[dict]:
    """The k inputs that moved this estimate most (exact tree contributions of the model, in log-odds)."""
    import xgboost as xgb
    prep, booster = MODEL.named_steps["prep"], MODEL.named_steps["clf"].get_booster()
    names = list(prep.get_feature_names_out())
    c = booster.predict(xgb.DMatrix(prep.transform(x), feature_names=names), pred_contribs=True)[0, :-1]
    s = pd.Series(c, index=names).groupby([R.original_feature(n) for n in names]).sum()
    top = s.reindex(s.abs().sort_values(ascending=False).index)[:k]
    return [{"input": f, "label": LABELS.get(f, f), "value": str(x.iloc[0][f]),
             "effect": "raises the estimate" if v > 0 else "lowers the estimate", "log_odds": round(float(v), 3)} for f, v in top.items()]


app = FastAPI(title="Readmission risk API (AMDOR programme 03)", version=META["model_version"],
              description="Estimate of the probability of a readmission within 30 days for one diabetes encounter. " + DISCLAIMER)


@app.get("/health")
def health():
    return {"status": "ok", "model": META["model"], "model_version": META["model_version"],
            "data_version": META["data_version"], "threshold": THRESHOLD}


@app.get("/schema")
def schema():
    return {"inputs": Encounter.model_json_schema(), "other_diabetes_drugs": OTHER_DRUGS,
            "out_of_scope_discharge_codes": sorted(R.EXPIRED | R.HOSPICE), "threshold": THRESHOLD,
            "output": META["output"]}


@app.post("/predict")
def predict(e: Encounter):
    x = to_features(e)
    p = float(MODEL.predict_proba(x)[0, 1])
    flag = int(p >= THRESHOLD)
    ratio = p / META["base_rate"]
    meaning = (f"Estimated chance of a readmission within 30 days: {100*p:.1f} %, about {ratio:.1f} times the average of "
               f"{100*META['base_rate']:.1f} % in the training data. "
               + ("This is above the review threshold: the encounter would be flagged for a follow-up review."
                  if flag else "This is below the review threshold: the encounter would not be flagged."))
    return {"probability": round(p, 4), "predicted_class": flag, "threshold": THRESHOLD,
            "decision": "flag for follow-up review" if flag else "no flag", "meaning": meaning,
            "top_factors": explain(x), "model_version": META["model_version"], "disclaimer": DISCLAIMER}


@app.get("/", response_class=HTMLResponse)
def form():
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")

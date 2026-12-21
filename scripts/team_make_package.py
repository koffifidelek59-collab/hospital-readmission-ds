"""Build the Data Science hand-off package readmission-ds-v1.2-final (team model) for AI Engineering.

    python scripts/team_make_package.py

The package follows the API contract drafted by Ogheneughwe Godwin AKISE in the joint review of the Data Science track
(request with required and optional fields, response with ok / probability_readmit_30d / predicted_class / threshold /
message / model_version / disclaimer, threshold read from model_config.json, integration tests T1 to T7), for the
team model (his model, 37 inputs, raw fields in). It ships HIS delivered model file and threshold record
(external/godwin_final_v1.2, final fit by Godwin, threshold 0.16 recorded before the test) and the results of the
independent check in results/team/ (notebook readmission_team_final.ipynb). Writes package/DS_handoff_v1.2_final/ and its
zip. Then, in that folder:
    python verify_handoff.py --data ../../data/raw/diabetic_data.csv
    python run_integration_tests.py
"""
import hashlib, json, shutil, sys, zipfile
from pathlib import Path

import joblib
import pandas as pd

# ============================================================================================
# @title 1. Paths, the team module, the saved model and its results
# ============================================================================================
# Why: everything is read from the project folder, so the package can be rebuilt on any computer.
ROOT = Path(__file__).resolve().parents[1]                     # project folder (scripts/ is one level below)
RES = ROOT / "results" / "team"                                 # results written by the notebook
GOD = ROOT / "external" / "godwin_final_v1.2"                  # Godwin's final package (final fit, threshold record)
NAME = "DS_handoff_v1.2_final"
PKG = ROOT / "package" / NAME                                   # the package folder, rebuilt from scratch at each run
sys.path.insert(0, str(ROOT))
import readmission as R                                        # noqa: E402  official code tables (allowed IDs)
import readmission_team as M                                   # noqa: E402  team raw fields, allowed values, checks
sys.path.insert(0, str(ROOT / "external" / "godwin_final_v1.2" / "src"))
import readmit_features as rf                                  # noqa: E402  his feature step (the model file needs it)
assert rf.FINAL_INPUTS == M.RAW_FIELDS                         # the same 38 raw fields, same order
summ = json.loads((RES / "team_summary.json").read_text())      # test results recomputed by the independent check
RECORD = json.loads((GOD / "outputs/final/threshold_record.json").read_text())   # threshold fixed before the test
FINAL = json.loads((GOD / "outputs/final/final_metrics.json").read_text())       # his recorded results
MODEL_SHA = "e0d92478a2f11223be368fd74a9f2503e3b3f0ae25e1e360ae895bf366ece942"  # his delivered model file
assert hashlib.sha256((GOD / "outputs/final/model/readmission_pipeline.joblib").read_bytes()).hexdigest() == MODEL_SHA
assert summ["threshold"] == RECORD["threshold"] == 0.16          # the independent rebuild found the same threshold
if PKG.exists():
    shutil.rmtree(PKG)                                         # start clean: no file left from an older build
(PKG / "docs").mkdir(parents=True)
shutil.copy(GOD / "outputs/final/model/readmission_pipeline.joblib", PKG / "readmission_pipeline.joblib")  # his model, unchanged
shutil.copy(GOD / "src" / "readmit_features.py", PKG / "readmit_features.py")      # his feature step: needed to load it
shutil.copy(ROOT / "readmission_team.py", PKG / "readmission_team.py")             # allowed values and input checks
for f in ["threshold_record.json", "final_metrics.json", "test_fairness.csv", "test_time_thirds.csv"]:
    shutil.copy(GOD / "outputs/final" / f, PKG / "docs" / f)                       # his records, for the reviewers
shutil.copy(ROOT / "requirements-model.txt", PKG / "requirements-model.txt")    # pinned libraries
VERSION = RECORD["version"]                                                       # 'readmission-ds-v1.2-final' 

# ============================================================================================
# @title 2. model_config.json: the contract in one file (threshold read from here, never hard-coded)
# ============================================================================================
# Why: T6 of the integration tests: a new threshold must reach the app by changing this file only.
codes = R.read_code_tables(ROOT / "data" / "reference" / "IDS_mapping.csv")
REQUIRED = M.RAW_NUMERIC + ["age"] + M.RAW_CODES + ["diag_1"]                   # 13 fields the model cannot do without
DEFAULTS = {**{d: "No" for d in M.DRUGS}, "A1Cresult": "None", "medical_specialty": "?", "diag_2": "?", "diag_3": "?"}
NOT_USED = {"gender": ["Female", "Male"], "max_glu_serum": [">200", ">300", "None", "Norm"],
            "change": ["Ch", "No"], "diabetesMed": ["No", "Yes"],
            "examide": ["No"], "citoglipton": ["No"]}                       # accepted (older requests), not used
config = {
    "model_version": VERSION,
    "model": "team model (Ogheneughwe Godwin AKISE): raw fields -> 37 inputs -> impute/scale + one-hot (rare < 50 grouped) -> XGBoost depth 5",
    "model_file": "readmission_pipeline.joblib", "model_sha256": MODEL_SHA,
    "final_fit": "Ogheneughwe Godwin AKISE (all training patients); independently rebuilt and checked by KOUAME Koffi Fidèle",
    "chosen_by": "grouped 5-fold cross-validation on the training patients (shared folds), rule fixed in advance",
    "threshold": RECORD["threshold"],
    "cost_ratio_fn_fp": [5, 1],
    "threshold_rule": RECORD["rule"],
    "target": "readmitted '<30' = 1; '>30' and 'NO' = 0",
    "required": REQUIRED,
    "optional_defaults": DEFAULTS,
    "accepted_not_used": sorted(NOT_USED),
    "numeric_ranges": {"time_in_hospital": [1, 14], "num_lab_procedures": [0, 264], "num_procedures": [0, 12],
                       "num_medications": [0, 162], "number_outpatient": [0, 84], "number_emergency": [0, 152],
                       "number_inpatient": [0, 42], "number_diagnoses": [0, 32]},
    "allowed_values": {"age": M.AGE_BANDS, "A1Cresult": sorted(M.A1C_VALUES),
                       "admission_type_id": [str(k) for k in sorted(codes["admission_type_id"])],
                       "discharge_disposition_id": [str(k) for k in sorted(codes["discharge_disposition_id"])],
                       "admission_source_id": [str(k) for k in sorted(codes["admission_source_id"])],
                       **{d: sorted(M.DRUG_VALUES) for d in M.DRUGS}, **NOT_USED},
    "excluded_fields": {"patient_nbr": "grouping key only, never a feature", "readmitted": "target source",
                        "race": "sensitive attribute; kept for fairness checks only",
                        "gender": "sensitive attribute; not used (agreed in the joint review), accepted in requests",
                        "weight": "96.9 % missing", "payer_code": "39.6 % missing, administrative",
                        "max_glu_serum, change, diabetesMed, number of drugs changed": "no measurable value (cross-validation, training patients)",
                        "examide, citoglipton": "constant in the data"},
    "excluded_discharge_ids": sorted(M.EXCLUDED_DISCHARGE),
    "seed": 42, "python": "3.11", "sklearn_version": "1.9.1", "xgboost_version": "3.2.0", "authors": M.MODEL_AUTHOR,
    "raw_fields": rf.FINAL_INPUTS,
}
(PKG / "model_config.json").write_text(json.dumps(config, indent=2))

# ============================================================================================
# @title 3. input_schema.json (JSON Schema of a request, as in the contract draft)
# ============================================================================================
props = {f: {"type": "number", "minimum": lo, "maximum": hi} for f, (lo, hi) in config["numeric_ranges"].items()}
props.update({f: {"type": "integer", "enum": [int(v) for v in config["allowed_values"][f]]} for f in M.RAW_CODES})
props.update({f: {"type": "string", "enum": v} for f, v in config["allowed_values"].items() if f not in M.RAW_CODES})
props.update({f: {"type": "string", "description": "ICD-9-CM code, '?' if unknown"} for f in ["diag_1", "diag_2", "diag_3"]})
props["medical_specialty"] = {"type": "string", "description": "as written in the source file, '?' if not recorded"}
for f, v in DEFAULTS.items():
    props[f]["default"] = v
schema = {"title": "ReadmissionRequest v1.2-final (team model)", "type": "object", "required": REQUIRED, "properties": props}
(PKG / "input_schema.json").write_text(json.dumps(schema, indent=2))

# ============================================================================================
# @title 4. predict.py: the contract in code (one record -> one response; batch scoring for checks)
# ============================================================================================
(PKG / "predict.py").write_text('''"""Prediction helper of the team readmission model readmission-ds-v1.2-final (AMDOR Analytics, Data Science track).

Contract: docs/API_CONTRACT.md (drafted by Ogheneughwe Godwin AKISE). Model: his delivered model file, 37 inputs, threshold 0.16.
    from predict import predict
    predict(request_dict)  ->  {"ok": true, "probability_readmit_30d": ..., "predicted_class": ..., "threshold": ...,
                                "message": ..., "model_version": ..., "disclaimer": ...}
                           or  {"ok": false, "errors": [...]}
A FastAPI route returns 200 when ok is true and 422 with the errors when it is false.
Shell: python predict.py sample_request.json"""

# ===============================================================
# @title 1. Libraries, the team module, the pipeline and the config (loaded once)
# ===============================================================
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readmit_features                        # noqa: E402,F401  his feature step: must be importable to load the model
import readmission_team as M                   # noqa: E402  raw fields and input checks

PIPE = joblib.load(HERE / "readmission_pipeline.joblib")
CONFIG_PATH = HERE / "model_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
DISCLAIMER = ("Learning prototype only. This estimate describes statistical associations in historical "
              "data and is not a diagnosis, treatment recommendation or clinical instruction.")


def load_config(path=CONFIG_PATH):
    """Read a config file (the app reads the threshold from it, never from the code)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ===============================================================
# @title 2. Validate one request: defaults, required fields, types, ranges, allowed values, scope
# ===============================================================
def validate(record, config=None):
    """Return (record with defaults, list of errors). An empty list means the record can be scored."""
    cfg = config or CONFIG
    rec = {**cfg["optional_defaults"], **record}                   # optional fields get their default
    errors = [f"missing field: {f}" for f in cfg["required"] if f not in record]
    for f, (lo, hi) in cfg["numeric_ranges"].items():              # numbers and their plausible range
        if f in rec:
            try:
                v = float(rec[f])
                if not lo <= v <= hi:
                    errors.append(f"{f}={v:g} outside allowed range {lo}-{hi}")
            except (TypeError, ValueError):
                errors.append(f"{f} must be a number")
    for f, allowed in cfg["allowed_values"].items():               # categories the model knows
        if f in rec and str(rec[f]) not in allowed:
            errors.append(f"{f}='{rec[f]}' not in allowed values")
    if str(rec.get("discharge_disposition_id")) in {str(i) for i in cfg["excluded_discharge_ids"]}:
        errors.append("discharge_disposition_id is expired/hospice; out of scope for this model")
    return rec, errors


# ===============================================================
# @title 3. Predict one request (the API response)
# ===============================================================
def predict(record, config=None):
    """One request -> the response of the contract. The threshold comes from the config."""
    cfg = config or CONFIG
    rec, errors = validate(record, cfg)
    if errors:
        return {"ok": False, "errors": errors}
    p = float(PIPE.predict_proba(pd.DataFrame([rec])[M.RAW_FIELDS])[:, 1][0])
    th = cfg["threshold"]
    flag = int(p >= th)
    msg = ("Estimated risk is at or above the follow-up threshold." if flag
           else "Estimated risk is below the follow-up threshold.")
    return {"ok": True, "probability_readmit_30d": round(p, 4), "predicted_class": flag, "threshold": th,
            "message": msg, "model_version": cfg["model_version"], "disclaimer": DISCLAIMER}


# ===============================================================
# @title 4. Score a batch at full precision (used by verify_handoff.py and for files)
# ===============================================================
def score(records) -> pd.DataFrame:
    """Many records (list of dicts or DataFrame) -> full-precision probability and flag. Invalid records raise."""
    raw = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    raw = raw.assign(**{k: raw[k] if k in raw else v for k, v in CONFIG["optional_defaults"].items()})
    problems = M.check_raw(raw)
    if problems:
        raise ValueError("; ".join(problems))
    p = PIPE.predict_proba(raw[M.RAW_FIELDS])[:, 1]
    return pd.DataFrame({"probability_30_day": p, "flag": (p >= CONFIG["threshold"]).astype(int)}, index=raw.index)


if __name__ == "__main__":
    print(json.dumps(predict(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), indent=2))
''', encoding="utf-8")

# ============================================================================================
# @title 5. Sample request and response, fictional reference record, 500 reference scores
# ============================================================================================
# Why: the sample request is Godwin's final one (T1 = 0.1044); the reference record is fictional and stored at full
# precision; the 500 real records check the feature step on real raw rows.
sys.path.insert(0, str(PKG))
import predict as P                                            # noqa: E402  the code just written
sample = json.loads((GOD / "outputs/final/sample_request.json").read_text())
answer = P.predict(sample)
assert answer == json.loads((GOD / "outputs/final/sample_response.json").read_text())   # same answer as his package (0.1044)
(PKG / "sample_request.json").write_text(json.dumps(sample, indent=2))
(PKG / "sample_response.json").write_text(json.dumps(answer, indent=2))
ref = {"age": "[60-70)", "admission_type_id": 1, "discharge_disposition_id": 1, "admission_source_id": 7,
       "time_in_hospital": 5, "num_lab_procedures": 47, "num_procedures": 1, "num_medications": 17,
       "number_outpatient": 0, "number_emergency": 1, "number_inpatient": 2, "number_diagnoses": 9,
       "medical_specialty": "InternalMedicine", "diag_1": "428", "diag_2": "250.02", "diag_3": "401",
       "A1Cresult": ">8", **{d: "No" for d in M.DRUGS}, "metformin": "Steady", "insulin": "Up"}
raw = pd.read_csv(ROOT / "data/raw/diabetic_data.csv", dtype=str, keep_default_na=False)
assert not (raw[M.RAW_FIELDS] == pd.Series({k: str(v) for k, v in ref.items()})[M.RAW_FIELDS]).all(axis=1).any()   # fictional
p_ref = float(P.score([ref])["probability_30_day"].iloc[0])
tp = pd.read_csv(RES / "test_predictions_team.csv").head(500)  # first 500 test discharges (row 0 = first data row)
pd.DataFrame({"row_number": tp["row_id"], "probability_30_day": tp["probability"].map(lambda x: repr(float(x)))}) \
    .to_csv(PKG / "reference_scores.csv", index=False)

# ============================================================================================
# @title 6. manifest.json (fingerprint and reference) and input_contract.csv
# ============================================================================================
man = {"model_version": VERSION, "authors": M.MODEL_AUTHOR, "pipeline_file": "readmission_pipeline.joblib",
       "pipeline_sha256": hashlib.sha256((PKG / "readmission_pipeline.joblib").read_bytes()).hexdigest(),
       "raw_fields": M.RAW_FIELDS, "model_inputs": M.FEATURES, "n_inputs": M.N_INPUTS,
       "reference": {"record": ref, "probability_30_day": p_ref, "tolerance": 1e-9,
                     "predicted_class": int(p_ref >= config["threshold"])},
       "threshold_record": RECORD,
       "test_results": {k: summ["test"][k] for k in ["roc", "pr", "recall", "precision", "flagged"]},
       "test_results_godwin": FINAL["test"]}
assert man["pipeline_sha256"] == MODEL_SHA
(PKG / "manifest.json").write_text(json.dumps(man, indent=2))
rows = [(f, "required" if f in REQUIRED else "optional", "number" if f in config["numeric_ranges"] else
         "integer code" if f in M.RAW_CODES else "text", DEFAULTS.get(f, ""),
         " to ".join(map(str, config["numeric_ranges"][f])) if f in config["numeric_ranges"] else
         ", ".join(config["allowed_values"].get(f, [])) if f not in M.RAW_CODES else "official code (IDS_mapping.csv)")
        for f in M.RAW_FIELDS]
rows += [(f, "accepted, not used", "text", "", ", ".join(v)) for f, v in NOT_USED.items()]
pd.DataFrame(rows, columns=["field", "status", "type", "default", "allowed"]).to_csv(PKG / "input_contract.csv", index=False)

# ============================================================================================
# @title 7. verify_handoff.py (6 checks) and run_integration_tests.py (T1 to T7 of the contract)
# ============================================================================================
(PKG / "verify_handoff.py").write_text('''"""Check the Data Science hand-off readmission-ds-v1.2-final (team model) in your environment (Hospital Readmission Risk, AMDOR Analytics).

    pip install -r requirements-model.txt
    python verify_handoff.py                              checks 1 to 5
    python verify_handoff.py --data diabetic_data.csv     adds check 6 on 500 real raw records
Exit code 0 = all checks passed."""

# ===============================================================
# @title 0. Libraries, manifest, the prediction helper
# ===============================================================
import argparse, hashlib, json, sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P                            # noqa: E402  same code path as the API
import readmission_team as M                   # noqa: E402
import readmit_features as rf                  # noqa: E402  his feature step

MAN = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
ok = True


def check(name, cond, detail=""):
    """Print PASS or FAIL for one check and remember any failure."""
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


ap = argparse.ArgumentParser()
ap.add_argument("--data", help="path to diabetic_data.csv (optional, enables check 6)")
args = ap.parse_args()

# ===============================================================
# @title 1. The file is the one Data Science exported (fingerprint)
# ===============================================================
check("1 checksum of readmission_pipeline.joblib (the delivered model)",
      hashlib.sha256((HERE / "readmission_pipeline.joblib").read_bytes()).hexdigest() == MAN["pipeline_sha256"])

# ===============================================================
# @title 2. The pipeline starts with the feature step (raw fields in)
# ===============================================================
check("2 pipeline loads, raw fields in", P.PIPE.steps[0][0] == "features" and rf.FINAL_INPUTS == M.RAW_FIELDS == MAN["raw_fields"],
      f"{len(M.RAW_FIELDS)} raw fields, {M.N_INPUTS} inputs")

# ===============================================================
# @title 3. Same answer as Data Science on the fictional reference record
# ===============================================================
p = float(P.score([MAN["reference"]["record"]])["probability_30_day"].iloc[0]); r = MAN["reference"]["probability_30_day"]
check("3 reference probability", abs(p - r) <= MAN["reference"]["tolerance"], f"got {p!r}, expected {r!r}")
check("3 decision rule probability >= threshold", int(p >= P.CONFIG["threshold"]) == MAN["reference"]["predicted_class"],
      f"threshold {P.CONFIG['threshold']} from model_config.json")

# ===============================================================
# @title 4. Out-of-scope and invalid requests are refused (ok: false)
# ===============================================================
rec = dict(MAN["reference"]["record"])
check("4 discharge 11 (expired) refused", not P.predict({**rec, "discharge_disposition_id": 11})["ok"])
check("4 value not allowed refused", not P.predict({**rec, "insulin": "Maybe"})["ok"])

# ===============================================================
# @title 5. Library versions match the pinned set
# ===============================================================
pins = dict(l.strip().split("==") for l in (HERE / "requirements-model.txt").read_text().splitlines() if "==" in l)
bad = {k: version(k) for k in pins if version(k) != pins[k]}
check("5 library versions as pinned", not bad, "all equal" if not bad else f"different: {bad}")

# ===============================================================
# @title 6. (optional) 500 real raw records give the stored probabilities
# ===============================================================
# The trees compute in 32-bit floating point: a batch agrees to about 1e-8; 1e-6 is far below any decision change.
if args.data:
    raw = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    ref6 = pd.read_csv(HERE / "reference_scores.csv", dtype=str)
    got = P.score(raw.iloc[ref6["row_number"].astype(int).to_numpy()].reset_index(drop=True))["probability_30_day"].to_numpy()
    diff = abs(got - ref6["probability_30_day"].astype(float).to_numpy()).max()
    check("6 500 real records, same probabilities", diff <= 1e-6, f"largest difference {diff:.1e}")

print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
''', encoding="utf-8")

(PKG / "run_integration_tests.py").write_text('''"""Integration tests T1 to T7 of the API contract (docs/API_CONTRACT.md), run against predict.py.
Tests drafted by Ogheneughwe Godwin AKISE (joint review), for the team model readmission-ds-v1.2-final (T1 = 0.1044).

    python run_integration_tests.py          exit code 0 = all tests passed"""
# ===============================================================
# @title 0. The prediction helper and the sample request/response
# ===============================================================
import copy, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P                            # noqa: E402

REQ = json.loads((HERE / "sample_request.json").read_text(encoding="utf-8"))
RESP = json.loads((HERE / "sample_response.json").read_text(encoding="utf-8"))
ok = True


def test(name, cond, detail=""):
    """Print PASS or FAIL for one test and remember any failure."""
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


# T1 happy path: the sample request gives the sample response
r = P.predict(REQ)
test("T1 happy path", r == RESP, f"probability {r.get('probability_readmit_30d')}, class {r.get('predicted_class')}, "
     f"threshold {r.get('threshold')}, version {r.get('model_version')}")
# T2 missing required field
r = P.predict({k: v for k, v in REQ.items() if k != "diag_1"})
test("T2 missing required field", not r["ok"] and "missing field: diag_1" in r["errors"], "; ".join(r.get("errors", [])))
# T3 out of scope
r = P.predict({**REQ, "discharge_disposition_id": 11})
test("T3 out of scope", not r["ok"] and any("expired/hospice" in e for e in r["errors"]))
# T4 wrong type
r = P.predict({**REQ, "number_inpatient": "abc"})
test("T4 wrong type", not r["ok"] and "number_inpatient must be a number" in r["errors"])
# T5 required fields only: defaults applied
r = P.predict({k: REQ[k] for k in P.CONFIG["required"]})
test("T5 optional fields (defaults)", r["ok"], f"probability {r.get('probability_readmit_30d')}")
# T6 threshold read from the config, never hard-coded
cfg = copy.deepcopy(P.CONFIG); cfg["threshold"] = 0.05
r = P.predict(REQ, config=cfg)
test("T6 threshold from model_config.json", r["threshold"] == 0.05 and r["predicted_class"] == int(r["probability_readmit_30d"] >= 0.05))
# T7 disclaimer present in every successful answer
test("T7 disclaimer returned", all(P.predict(x)["disclaimer"] for x in (REQ, {k: REQ[k] for k in P.CONFIG["required"]})))

print("ALL INTEGRATION TESTS PASSED" if ok else "SOME INTEGRATION TESTS FAILED")
sys.exit(0 if ok else 1)
''', encoding="utf-8")

# ============================================================================================
# @title 8. docs/API_CONTRACT.md and README.md
# ============================================================================================
resp = json.loads((PKG / "sample_response.json").read_text())
(PKG / "docs" / "API_CONTRACT.md").write_text(f"""# AMDOR Analytics API contract: Data Science -> AI Engineering (v1.2-final, team model)

**AMDOR Analytics** · Hospital Readmission Risk Prediction · model `{VERSION}`
Contract drafted by **Ogheneughwe Godwin AKISE** (draft v1.0) and adopted by the Data Science track in the joint review.
Model: his pipeline (37 inputs), chosen on the shared training folds; final fit and threshold record by Godwin; independent
rebuild, package and automated checks by KOUAME Koffi Fidèle. Files: `model_config.json`, `input_schema.json`, `sample_request.json`,
`sample_response.json`, `predict.py`, `requirements-model.txt`.

## How AI Engineering uses it
```python
import sys; sys.path.insert(0, "path/to/DS_handoff_v1.2_final")
from predict import predict          # loads the pipeline and the config once
result = predict(request_dict)       # returns the response below
```
A FastAPI route passes the JSON body to `predict()` and returns 200 when `ok` is true, 422 with `errors` when it is false.

## Request
* **Required ({len(REQUIRED)}):** {", ".join(f"`{f}`" for f in REQUIRED)}
* **Optional, with defaults ({len(DEFAULTS)}):** the 21 medication fields (default `"No"`), `A1Cresult` (default `"None"`,
  not tested), `medical_specialty`, `diag_2`, `diag_3` (default `"?"`, unknown)
* **Accepted but not used:** `gender`, `max_glu_serum`, `change`, `diabetesMed`, `examide`, `citoglipton` (requests
  written for v1.0 keep working)
* **Allowed values and numeric ranges** are in `input_schema.json` and `model_config.json`. IDs are integers from the
  official code tables. `age` is a band such as `"[70-80)"`.
* **Never send** `patient_nbr`, names, race or any identifier. `gender` is not used by the model.

## Response
```json
{json.dumps(resp, indent=2)}
```
Error example: `{{"ok": false, "errors": ["number_inpatient must be a number", "discharge_disposition_id is expired/hospice; out of scope for this model"]}}`

## Changes from draft v1.0
| Item | Draft v1.0 | v1.2 (team model) |
|---|---|---|
| Model | XGBoost depth 5, 42 raw inputs | same model, 38 raw fields -> 37 inputs (gender and four inputs removed) |
| Required fields | 15 (with `gender`, `diabetesMed`) | 13 (`gender`, `diabetesMed` accepted, not used) |
| Threshold | 0.16 (5:1 cost rule) | {config['threshold']} (minimum cost at 5:1 on validation, recorded before the test) |
| Library set | xgboost 3.4.1, pandas 3.0.5, numpy 2.5.3 (need Python 3.12 or later) | `requirements-model.txt` (Python 3.11) |

## Display rules for the app (from the draft, unchanged)
* Always show the disclaimer next to the result.
* Describe the result as "estimated risk", never as "will be readmitted".
* Factors shown to users must come only from the model's global importance (prior inpatient stays, discharge
  destination, diagnosis group). Do not invent medical explanations.
* Read the threshold from the response; never hard-code it.

## Integration tests (T1 to T7)
`python run_integration_tests.py` runs them: T1 happy path, T2 missing required field, T3 out of scope, T4 wrong type,
T5 required fields only, T6 threshold read from the config, T7 disclaimer returned.
""", encoding="utf-8")
t = summ["test"]
(PKG / "README.md").write_text(f"""# Team readmission model: Data Science hand-off ({VERSION})

AMDOR Analytics, Hospital Readmission Risk (Programme 03). Data Science track. Model, final fit, threshold record, API
contract and integration tests: Ogheneughwe Godwin AKISE. Shared split and folds, model-choice rule, independent rebuild,
package and automated checks: KOUAME Koffi Fidèle. Learning and research prototype, not a clinical tool.

## Check it (about one minute)
```
pip install -r requirements-model.txt
python verify_handoff.py --data diabetic_data.csv      -> ALL CHECKS PASSED
python run_integration_tests.py                         -> ALL INTEGRATION TESTS PASSED
python predict.py sample_request.json                   -> the same answer as sample_response.json
```

## Results on the test patients (used once)
ROC-AUC {t['roc']:.3f} (95 % CI {t['roc_ci'][0]:.3f} to {t['roc_ci'][1]:.3f}), PR-AUC {t['pr']:.3f}, recall {t['recall']*100:.1f} %,
precision {t['precision']*100:.1f} %, flagged {t['flagged']*100:.1f} % at the threshold {config['threshold']}
({config['threshold_rule']}). The delivered model and the independent rebuild agree record by record.

## Watch points
1. ROC-AUC is lower for the latest-registered patients (test thirds {', '.join(f"{v:.3f}" for v in t['watch']['time_roc'].values())}): monitor over time.
2. Recall is lower for men than for women at {config['threshold']} (`docs/test_fairness.csv`).
3. {t['watch']['missed_without_prior_inpatient']*100:.0f} % of the missed readmissions had no prior inpatient stay: first-time admissions are the blind spot.

## Library set
`requirements-model.txt` (Python 3.11) is the set the model was fitted and saved with. The set of the contract draft
(xgboost 3.4.1, numpy 2.5.3) needs Python 3.12 or later. Serve the model with the set it was saved with, or ask Data
Science to refit and re-verify under another set.

## Files
| file | role |
|---|---|
| readmission_pipeline.joblib | the delivered model (Godwin's final fit, unchanged): raw fields -> 37 inputs -> XGBoost |
| readmit_features.py | his feature step (must sit next to the model file to load it) |
| readmission_team.py | allowed values and input checks used by `score()` |
| predict.py | `predict(request)` (contract response) and `score(records)` (batch, full precision) |
| model_config.json | threshold, required and optional fields, defaults, ranges, allowed values, exclusions |
| input_schema.json | JSON Schema of a request |
| sample_request.json, sample_response.json | test T1 |
| manifest.json | checksum, raw fields, fictional reference record and its probability, test results |
| input_contract.csv | status, type, default and allowed values of each field |
| reference_scores.csv | probabilities of 500 real discharges (check 6) |
| verify_handoff.py | checks 1 to 6 |
| run_integration_tests.py | tests T1 to T7 |
| docs/API_CONTRACT.md | the contract |
| docs/threshold_record.json, docs/final_metrics.json | threshold recorded before the test; Godwin's final results |
| docs/test_fairness.csv, docs/test_time_thirds.csv | the watch points |
""", encoding="utf-8")

# ============================================================================================
# @title 8b. Team updates of 19 December 2026 (display fields, rounding rule, team input rule)
# ============================================================================================
# Why: on 19 December the Data Science track added display fields for the app (risk to one decimal, decision line,
# reference rate), the rounding rule near the threshold and the team input rule (training values, ranges from the
# training patients). The final files are kept in package/team_updates_19dec/ and replace the generated ones, so the
# package rebuilt here is byte-identical to the one validated with Godwin's package and with AI Engineering (T1 to T7).
UPD = ROOT / "package" / "team_updates_19dec"
for f in ["predict.py", "model_config.json", "input_schema.json", "sample_response.json", "run_integration_tests.py",
          "README.md"]:
    shutil.copy(UPD / f, PKG / f)
shutil.copy(UPD / "API_CONTRACT.md", PKG / "docs" / "API_CONTRACT.md")

# ============================================================================================
# @title 9. Final report and zip
# ============================================================================================
rep = ROOT / "report" / "AMDOR_Readmission_Team_Final_Textbook.pdf"
if rep.exists():
    shutil.copy(rep, PKG / rep.name)
z = ROOT / "package" / f"{NAME}.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(PKG.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            zf.write(f, f"{NAME}/{f.relative_to(PKG).as_posix()}")
print("package", z.relative_to(ROOT), round(z.stat().st_size / 1e6, 2), "MB; reference probability", p_ref,
      "; sample request probability", resp["probability_readmit_30d"])

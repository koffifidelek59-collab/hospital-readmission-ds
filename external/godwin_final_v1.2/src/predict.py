"""Prediction helper for the readmission prototype (used by the API)."""
import json, os, sys
from pathlib import Path
import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readmit_features as rf  # noqa: E402  (needed to unpickle the pipeline)

ROOT = HERE.parent
# The team's final model (outputs/final/model) is used when present; READMISSION_MODEL_DIR overrides it.
_default = ROOT / "outputs/final/model" if (ROOT / "outputs/final/model").exists() else ROOT / "outputs/models"
MODEL_DIR = Path(os.environ.get("READMISSION_MODEL_DIR", _default))
MODEL = joblib.load(MODEL_DIR / "readmission_pipeline.joblib")
CONFIG = json.loads((MODEL_DIR / "model_config.json").read_text())
INPUTS = CONFIG["inputs"]
DEFAULTS = {m: "No" for m in rf.MED_COLS}
DEFAULTS.update({"max_glu_serum": "None", "A1Cresult": "None", "change": "No",
                 "medical_specialty": "?", "diag_2": "?", "diag_3": "?"})
DEFAULTS = {k: v for k, v in DEFAULTS.items() if k in INPUTS}
DISCLAIMER = ("Learning prototype only. This estimate describes statistical associations in historical "
              "data and is not a diagnosis, treatment recommendation or clinical instruction.")


def validate(record):
    errors = []
    rec = {**DEFAULTS, **record}
    for f in INPUTS:
        if f not in rec:
            errors.append(f"missing field: {f}")
    for f in rf.RAW_NUMERIC:
        if f in rec:
            try:
                v = float(rec[f])
                lo, hi = CONFIG["numeric_ranges"][f]
                if not lo <= v <= hi:
                    errors.append(f"{f}={v} outside allowed range {lo}-{hi}")
            except (TypeError, ValueError):
                errors.append(f"{f} must be a number")
    for f, allowed in CONFIG["allowed_values"].items():
        if f in rec and str(rec[f]) not in allowed:
            errors.append(f"{f}='{rec[f]}' not in allowed values")
    if str(rec.get("discharge_disposition_id")) in {str(i) for i in rf.EXCLUDED_DISCHARGE_IDS}:
        errors.append("discharge_disposition_id is expired/hospice; out of scope for this model")
    return rec, errors


def predict(record):
    rec, errors = validate(record)
    if errors:
        return {"ok": False, "errors": errors}
    p = float(MODEL.predict_proba(pd.DataFrame([rec])[INPUTS])[:, 1][0])
    th = CONFIG["threshold"]
    flag = int(p >= th)
    msg = ("Estimated risk is at or above the follow-up threshold." if flag
           else "Estimated risk is below the follow-up threshold.")
    return {"ok": True, "probability_readmit_30d": round(p, 4), "predicted_class": flag,
            "threshold": th, "message": msg, "model_version": CONFIG["model_version"],
            "disclaimer": DISCLAIMER}


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(predict(req), indent=2))

"""Prediction helper of the readmission model v1.1 (AMDOR Analytics, Data Science track), used by the API.

Contract: docs/API_CONTRACT.md (drafted by Ogheneughwe Godwin AKISE, adapted to model 1.1).
    from predict import predict
    predict(request_dict)  ->  {"ok": true, "probability_readmit_30d": ..., "predicted_class": ..., "threshold": ...,
                                "message": ..., "model_version": ..., "disclaimer": ...}
                           or  {"ok": false, "errors": [...]}
A FastAPI route returns 200 when ok is true and 422 with the errors when it is false.
Shell: python predict.py sample_request.json"""

# ===============================================================
# @title 1. Libraries, the v1.1 module, the pipeline and the config (loaded once)
# ===============================================================
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readmission_v11 as M                    # noqa: E402  needed to load the pipeline (feature step RawFeatures)

PIPE = joblib.load(HERE / "pipeline.joblib")
CONFIG_PATH = HERE / "model_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
DISCLAIMER = ("AMDOR Analytics learning prototype only. This estimate describes statistical associations in historical "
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

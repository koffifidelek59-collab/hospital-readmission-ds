# AMDOR Analytics API contract: Data Science -> AI Engineering (v1.2-final, team model)

**AMDOR Analytics** · Hospital Readmission Risk Prediction · model `readmission-ds-v1.2-final`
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
* **Required (13):** `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `diag_1`
* **Optional, with defaults (25):** the 21 medication fields (default `"No"`), `A1Cresult` (default `"None"`,
  not tested), `medical_specialty`, `diag_2`, `diag_3` (default `"?"`, unknown)
* **Accepted but not used:** `gender`, `max_glu_serum`, `change`, `diabetesMed`, `examide`, `citoglipton` (requests
  written for v1.0 keep working)
* **Allowed values and numeric ranges** are in `input_schema.json` and `model_config.json`. IDs are integers from the
  official code tables. `age` is a band such as `"[70-80)"`.
* **Team rule for inputs (19 Dec 2026, same as Godwin's package):** allowed categorical values are the values seen in the training patients; numeric ranges run from 0 to twice the training maximum (length of stay 1 to 14). Expired or hospice discharges (IDs 11, 13, 14, 19, 20, 21) get one clear error: "out of scope for this model".
* **Never send** `patient_nbr`, names, race or any identifier. `gender` is not used by the model.

## Response
```json
{
  "ok": true,
  "probability_readmit_30d": 0.1044,
  "predicted_class": 0,
  "threshold": 0.16,
  "message": "Estimated risk is below the follow-up threshold.",
  "model_version": "readmission-ds-v1.2-final",
  "risk_percent": 10.4,
  "threshold_percent": 16.0,
  "display": {
    "headline": "Estimated 30-day readmission risk: 10.4%",
    "decision": "Below the follow-up threshold (16%).",
    "reference": "Average for all discharges: 11.4%."
  },
  "display_text": "Estimated 30-day readmission risk: 10.4%. Below the follow-up threshold (16%). Average for all discharges: 11.4%.",
  "disclaimer": "Learning prototype only. This estimate describes statistical associations in historical data and is not a diagnosis, treatment recommendation or clinical instruction."
}
```
**Display fields (added 19 Dec 2026, additive, same as Godwin's package):** `risk_percent`, `threshold_percent`, `display` and `display_text` are ready for the app to show. The fields that existed before are unchanged, so T1 to T7 still pass on them. Below the threshold, a risk that would round up to the threshold (for example 15.97%) is rounded down (15.9%), so the number and the decision never disagree. Above the threshold the decision line reads "At or above the follow-up threshold (16%): consider for follow-up." The reference rate (11.4%) is the training patients' 30-day readmission rate, stored as `reference_rate` in `model_config.json`.

* Show the risk as a percentage with one decimal (`risk_percent` or `display.headline`), never as "Class 0" or "Class 1", and always show the decision line and the disclaimer next to it. The model is calibrated to within about 1.5 percentage points, so more decimals suggest false precision.
* Keep reading the threshold (and the reference rate) from `model_config.json`.

Error example: `{"ok": false, "errors": ["number_inpatient must be a number", "discharge_disposition_id is expired/hospice; out of scope for this model"]}`

## Changes from draft v1.0
| Item | Draft v1.0 | v1.2 (team model) |
|---|---|---|
| Model | XGBoost depth 5, 42 raw inputs | same model, 38 raw fields -> 37 inputs (gender and four inputs removed) |
| Required fields | 15 (with `gender`, `diabetesMed`) | 13 (`gender`, `diabetesMed` accepted, not used) |
| Threshold | 0.16 (5:1 cost rule) | 0.16 (minimum cost at 5:1 on validation, recorded before the test) |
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

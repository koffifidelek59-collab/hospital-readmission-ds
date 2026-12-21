# AMDOR Analytics API contract: Data Science -> AI Engineering (v1.1)

**AMDOR Analytics** · Hospital Readmission Risk Prediction · model `readmission-ds-v1.1`
Contract drafted by **Ogheneughwe Godwin AKISE** (draft v1.0) and adopted by the Data Science track in the joint review;
adapted to model 1.1 by KOUAME Koffi Fidèle. Files: `model_config.json`, `input_schema.json`, `sample_request.json`,
`sample_response.json`, `predict.py`, `requirements-model.txt`.

## How AI Engineering uses it
```python
import sys; sys.path.insert(0, "path/to/DS_handoff_v1.1.0")
from predict import predict          # loads the pipeline and the config once
result = predict(request_dict)       # returns the response below
```
A FastAPI route passes the JSON body to `predict()` and returns 200 when `ok` is true, 422 with `errors` when it is false.

## Request
* **Required (13):** `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `diag_1`
* **Optional, with defaults (27):** the 23 medication fields (default `"No"`), `A1Cresult` (default `"None"`,
  not tested), `medical_specialty`, `diag_2`, `diag_3` (default `"?"`, unknown)
* **Accepted but not used by model 1.1:** `gender`, `max_glu_serum`, `change`, `diabetesMed` (requests written for v1.0
  keep working)
* **Allowed values and numeric ranges** are in `input_schema.json` and `model_config.json`. IDs are integers from the
  official code tables. `age` is a band such as `"[70-80)"`.
* **Never send** `patient_nbr`, names, race or any identifier.

## Response
```json
{
  "ok": true,
  "probability_readmit_30d": 0.0652,
  "predicted_class": 0,
  "threshold": 0.155,
  "message": "Estimated risk is below the follow-up threshold.",
  "model_version": "readmission-ds-v1.1",
  "disclaimer": "AMDOR Analytics learning prototype only. This estimate describes statistical associations in historical data and is not a diagnosis, treatment recommendation or clinical instruction."
}
```
Error example: `{"ok": false, "errors": ["number_inpatient must be a number", "discharge_disposition_id is expired/hospice; out of scope for this model"]}`

## Changes from draft v1.0
| Item | Draft v1.0 | v1.1 |
|---|---|---|
| Model | XGBoost depth 5, 42 raw inputs | XGBoost depth 4, 40 raw fields -> 20 inputs (raw fields in) |
| Required fields | 15 (with `gender`, `diabetesMed`) | 13 (`gender`, `diabetesMed` accepted, not used) |
| Threshold | 0.16 (5:1 cost rule) | 0.155 (5:1 cost rule, flat optimum 0.155 to 0.185, confirmed workload) |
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

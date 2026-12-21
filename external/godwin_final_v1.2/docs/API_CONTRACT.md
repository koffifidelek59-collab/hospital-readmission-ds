<p align="center"><img src="../assets/header.png" width="100%" alt="AMDOR Analytics, Intermediate Data Science Internship"></p>

# API contract: Data Science → AI Engineering (final model)

Hospital Readmission Risk Prediction

**Status:** contract for the Data Science track's final model, `readmission-ds-v1.2-final` (team decision, 17 Dec 2026). Koffi builds the package and runs tests T1 to T7 with AI Engineering.
**Files:** `requirements-inference.txt` (Python 3.11 set), `outputs/final/model/readmission_pipeline.joblib`, `outputs/final/model/model_config.json`, `outputs/final/input_schema.json`, `outputs/final/sample_request.json`, `outputs/final/sample_response.json`, `src/predict.py`, `src/readmit_features.py`

## How AI Engineering uses it
```python
import sys; sys.path.insert(0, "src")
from predict import predict          # loads outputs/final/model once (READMISSION_MODEL_DIR can override)
result = predict(request_dict)       # returns the response below
```
A FastAPI route can wrap this directly: `POST /predict` passes the JSON body to `predict()`, returns 200 when `ok` is true and 422 with `errors` when it is false.

## Request (38 fields)
* **Required (13):** `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `diag_1`
* **Optional, with defaults (25):** the 21 medication fields (default `"No"`), `A1Cresult` (default `"None"`, meaning not tested), `medical_specialty`, `diag_2`, `diag_3` (default `"?"`, meaning unknown)
* **No longer used:** `max_glu_serum`, `diabetesMed` and `change` were removed by the team. If they are sent, they are ignored and do not change the score (tested).
* **Allowed values and numeric ranges** are in `input_schema.json`. IDs are integers. `age` is a band such as `"[70-80)"`.
* **Never send** `patient_nbr`, names, race, gender or any identifier. The model does not use them.

## Response
```json
{
  "ok": true,
  "probability_readmit_30d": 0.1044,
  "predicted_class": 0,
  "threshold": 0.16,
  "message": "Estimated risk is below the follow-up threshold.",
  "model_version": "readmission-ds-v1.2-final",
  "disclaimer": "Learning prototype only. This estimate describes statistical associations in historical data and is not a diagnosis, treatment recommendation or clinical instruction."
}
```
Error example: `{"ok": false, "errors": ["number_inpatient must be a number", "discharge_disposition_id is expired/hospice; out of scope for this model"]}`

## Display rules for the app
* Always show the disclaimer next to the result.
* Describe the result as "estimated risk", never as "will be readmitted".
* Factors shown to users must come only from the model's global importance (prior inpatient visits, discharge disposition, diagnosis group). Do not invent medical explanations.
* Read the threshold (0.16) from the response and never hard-code it.

## Environment
Python 3.11 with scikit-learn 1.9.1, XGBoost 3.2.0, pandas 3.1.2, numpy 2.4.6 and joblib 1.6.0 (`requirements-inference.txt`). The model was saved in exactly this set, so it loads without a refit.

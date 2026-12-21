# Readmission risk model v1.1.0: Data Science hand-off (readmission-ds-v1.1)

AMDOR Analytics, Hospital Readmission Risk (Programme 03). Data Science track: KOUAME Koffi Fidèle; API contract and
integration tests drafted by Ogheneughwe Godwin AKISE (joint review). Learning and research prototype, not a clinical tool.

## Check it (about one minute)
```
pip install -r requirements-model.txt
python verify_handoff.py --data diabetic_data.csv      -> ALL CHECKS PASSED
python run_integration_tests.py                         -> ALL INTEGRATION TESTS PASSED
python predict.py sample_request.json                   -> the same answer as sample_response.json
```

## Results on the test patients (used once)
ROC-AUC 0.661 (95 % CI 0.647 to 0.678), PR-AUC 0.213, recall 35.6 %,
precision 20.2 %, flagged 20.1 % at the threshold 0.155.

## Library set
`requirements-model.txt` (Python 3.11) is the set the model was saved with. The set of the contract draft (xgboost 3.4.1,
numpy 2.5.3) needs Python 3.12 or later: with it, this saved file gives the same scores (checks 1 to 4 and 6 pass, with an
XGBoost warning about loading an older pickle), but refitting under it changes 425 of 14,906 test decisions. Serve the
model with the set it was saved with, or ask Data Science to refit and re-verify under the chosen set.

## Files
| file | role |
|---|---|
| pipeline.joblib | fitted pipeline: raw fields -> 20 inputs -> one-hot encoding -> XGBoost |
| readmission_v11.py | feature step and input checks (must sit next to the pipeline) |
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

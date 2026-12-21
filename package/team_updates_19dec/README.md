# Team readmission model: Data Science hand-off (readmission-ds-v1.2-final)

AMDOR Analytics, Hospital Readmission Risk (Programme 03). Data Science track. Model, final fit, threshold record, API
contract and integration tests: Ogheneughwe Godwin AKISE. Shared split and folds, model-choice rule, independent rebuild,
package and automated checks: KOUAME Koffi Fidèle. Learning and research prototype, not a clinical tool.

**Update 19 Dec 2026 (additive):** the response now also carries display fields for the app (`risk_percent`,
`threshold_percent`, `display`, `display_text`), same code and wording as Godwin's package, and `model_config.json` holds
`reference_rate` (0.1139, the training patients' 30-day readmission rate). The model file, threshold and existing fields are unchanged.
Same day, team decisions mirrored from Godwin's package: below the threshold a risk that would round up to 16.0% is
rounded down (15.9%); the input rule is the training values for categories and 0 to twice the training maximum for numbers.

## Check it (about one minute)
```
pip install -r requirements-model.txt
python verify_handoff.py --data diabetic_data.csv      -> ALL CHECKS PASSED
python run_integration_tests.py                         -> ALL INTEGRATION TESTS PASSED
python predict.py sample_request.json                   -> the same answer as sample_response.json
```

## Results on the test patients (used once)
ROC-AUC 0.669 (95 % CI 0.654 to 0.684), PR-AUC 0.227, recall 33.1 %,
precision 22.1 %, flagged 17.1 % at the threshold 0.16
(minimum cost at 5 : 1 (missed : extra call) on validation; grid 0.020 to 0.600 step 0.005; flag rate reported, not targeted). The delivered model and the independent rebuild agree record by record.

## Watch points
1. ROC-AUC is lower for the latest-registered patients (test thirds 0.682, 0.671, 0.653): monitor over time.
2. Recall is lower for men than for women at 0.16 (`docs/test_fairness.csv`).
3. 66 % of the missed readmissions had no prior inpatient stay: first-time admissions are the blind spot.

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

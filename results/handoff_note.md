### Hand-off note: Data Science to AI Engineering, Data Analytics and the project coordinator

**Model.** XGBoost (n_estimators=600, learning_rate=0.03, max_depth=4, min_child_weight=10), trained on 69,538 encounters of 48,988 patients,
curated data v1.0. Package: `models/readmission_xgb.joblib`, `models/model_metadata.json`.

**Contract (AI Engineering).** `POST /predict` takes the raw fields of diabetic_data.csv (same names and codes) and returns
`probability`, `predicted_class`, `threshold` (0.155), `decision`, `meaning`, `top_factors` and `disclaimer`. Discharge
codes 11, 13, 14, 19, 20, 21 (death, hospice) are rejected as out of scope. `GET /schema` gives the full contract.

**Performance on the untouched test set** (14,906 encounters). ROC-AUC 0.660 (0.646 to 0.676),
PR-AUC 0.211 against a chance level of 11.4 %. At the threshold, 20.3 % of
encounters are flagged; recall 36.5 %, precision 20.5 %. The highest-risk tenth of
encounters is readmitted 2.2 times as often as the average.

**Numbers to reconcile (Data Analytics).** 101,766 encounters, 71,518 patients, 11,357 <30
(11.16 %); modelling data 99,343 encounters after removing 2,423 ending in death or hospice.

**Limits to state in the demo.** Association, not causation; data from 1999 to 2008; ranking is moderate (test ROC-AUC
0.660), so the flag supports a review, it does not decide one; no encounter dates, so the order of a patient's encounters
is unknown.
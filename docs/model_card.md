# Model card: readmission-ds-v1.2-final

*AMDOR Analytics, Data Science Internship 2026, week 3: Hospital Readmission Risk Prediction (Data Science track).
Learning and research prototype. It describes associations in historical data; it is not a clinical decision tool.*

## Model

| Item | Value |
|---|---|
| Version | `readmission-ds-v1.2-final` (team model of the Data Science track) |
| Authors | Model, final fit and threshold record: Ogheneughwe Godwin AKISE. Shared split and folds, model-choice rule, independent rebuild, official package and checks: KOUAME Koffi Fidèle |
| Type | scikit-learn pipeline: feature step on the raw fields, imputation and scaling, one-hot encoding (categories under 50 grouped), XGBoost (400 trees, depth 5, learning rate 0.05, seed 42) |
| Inputs | 38 raw fields of one encounter (37 model inputs); no race, gender, weight, payer code or identifier |
| Output | probability of a readmission within 30 days, decision against the threshold, display text (risk to one decimal) |
| Threshold | 0.16: lowest cost at 5 : 1 (missed readmission : extra follow-up call) on validation; grid 0.020 to 0.600, step 0.005; recorded before any test patient was loaded |
| Model file | `package/DS_handoff_v1.2_final/readmission_pipeline.joblib`, SHA-256 `e0d92478a2f11223be368fd74a9f2503e3b3f0ae25e1e360ae895bf366ece942` |
| Library set | Python 3.11, scikit-learn 1.9.1, XGBoost 3.2.0, pandas 3.1.2, numpy 2.4.6 (`requirements-model.txt`) |

## How it was chosen

Two models were compared on the same five training folds (patient-grouped) with a rule fixed in advance: a gap smaller
than the fold spread is a tie and keeps the simpler model. The team model reached PR-AUC 0.2290 against 0.2197 for model
1.1 and was ahead on 5 of 5 folds. Validation was used once (threshold), the test once (final scores).

## Test results (14,906 encounters, scored once)

| Metric | Value | 95 % interval (patient bootstrap) |
|---|---|---|
| ROC-AUC | 0.669 | 0.654 to 0.684 |
| PR-AUC (chance 0.114) | 0.227 | 0.204 to 0.254 |
| Recall at 0.16 | 33.1 % | 30.2 % to 35.9 % |
| Precision at 0.16 | 22.1 % | 20.2 % to 23.9 % |
| Share flagged | 17.1 % | 16.2 % to 18.0 % |

Confusion at 0.16: 562 of 1,699 readmissions caught, 1,137 missed, 1,985 extra calls. Cost at 5 : 1: 7,670 units,
against 8,495 for flagging nobody. Calibration: mean predicted 11.2 %, observed 11.4 %, largest decile gap 1.45 points.

## Watch points

* **Drift:** ROC-AUC 0.682, 0.671 and 0.653 for the early, middle and late thirds of the test patients (patient number as
  a proxy for time; the file has no dates). Monitor on recent data.
* **Groups:** recall 36.2 % for women against 29.1 % for men; groups with fewer than 100 readmissions are not reliable.
* **Blind spot:** 66 % of the missed readmissions had no prior inpatient stay; first-time admissions are hard to rank.

## Intended use and limits

* Intended use: rank discharges for a follow-up review, as a helper. Never a decision on its own.
* Data from 130 US hospitals, 1999 to 2008: a recent local extract is needed before any real use.
* Expired or hospice discharges are out of scope and refused by the API.
* Show the risk to one decimal with the decision line and the disclaimer; never the raw probability or "Class 0/1".

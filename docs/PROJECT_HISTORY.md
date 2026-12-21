<img src="assets/amdor_logo.png" alt="AMDOR Analytics" width="220"/>

# Who Comes Back Within 30 Days? The Team Readmission Model 1.2 for 101,766 Diabetes Encounters

**AMDOR Analytics Data Science Internship 2026, week 3, Programme 03: Hospital Readmission Risk Prediction (Data Science track).**
Author: KOUAME Koffi Fidèle, Data Science Intern (ID AMD-2026-47791).

*Learning and research prototype. It describes associations in historical data; it is not a clinical decision tool.*

## The question

Of 101,766 inpatient encounters of patients with diabetes (130 US hospitals, 1999 to 2008), 11.2 % were followed by a
readmission within 30 days. **Can the information available at discharge estimate which encounters carry a high risk,
honestly enough to support a follow-up review?** Dataset: `diabetic_data.csv`, supplied with the brief (Diabetes
130-US Hospitals for Years 1999-2008, Clore et al., 2014; Strack et al., 2014).

## Final model: the team model `readmission-ds-v1.2-final`

Two members of the Data Science track built a model: KOUAME Koffi Fidèle (models 1.0 and 1.1) and **Ogheneughwe Godwin
AKISE** (an XGBoost pipeline on the raw fields). The joint review agreed three rules: every choice by cross-validation on
the training patients, validation once (threshold), test once (end). The choice between the two models was made on the
**same five training folds** (`results/training_folds.csv`) with a rule fixed in advance (a gap below the fold spread,
0.009, is a tie and keeps the simpler model). Godwin's model was clearly better and is the **team model**
`readmission-ds-v1.2-final`. Godwin made the final fit and recorded the threshold (0.16, lowest cost at 5:1 on validation,
grid 0.020 to 0.600 step 0.005, flag rate reported, not targeted) before any test patient was loaded; his final package
is in `external/godwin_final_v1.2/`. The notebook `readmission_team_final.ipynb` (module `readmission_team.py`) checks
his work independently: same model choice, same threshold, identical test probabilities.

| Model choice (5 shared training folds) | PR-AUC | folds ahead |
|---|---|---|
| model 1.1 (KOUAME, 20 inputs) | 0.2197 | |
| team model (Godwin, 37 inputs), his library set (Python 3.12), reproduced exactly | 0.2310 | 5 / 5 |
| team model, refitted in the service set (Python 3.11) | 0.2290 | 5 / 5 |

| Test result (14,906 encounters, used once) | Model 1.0 | Model 1.1 | Team model (v1.2 final) |
|---|---|---|---|
| ROC-AUC | 0.660 | 0.661 | 0.669 (95 % CI 0.654 to 0.684) |
| PR-AUC (chance 0.114) | 0.211 | 0.213 | 0.227 (95 % CI 0.204 to 0.255) |
| Threshold | 0.155 | 0.155 | 0.16 (lowest 5:1 cost on validation, recorded before the test) |
| Flagged / recall / precision | 20.3 % / 36.5 % / 20.5 % | 20.1 % / 35.6 % / 20.2 % | 17.1 % / 33.1 % / 22.1 % |

Per 1,000 discharges at 0.16: 171 flagged, 38 of the 114 readmissions reached (19 for a random list of the same size),
76 missed. On validation, 0.15 (about 1 discharge in 5) costs 0.3 % more: an equivalent operating point if the
coordinator asks for that workload.

**Watch points** (Godwin's final report, recomputed in Part 6.3 and Part 7): ROC-AUC 0.682, 0.671, 0.653 for the early,
middle and late thirds of the test patients (monitor drift); recall 36.2 % for women against 29.1 % for men; 66 % of the
missed readmissions had no prior inpatient stay (first-time admissions are the blind spot).

Hand-off package: `package/DS_handoff_v1.2_final.zip`: Godwin's delivered model file (sha256 `e0d92478...ece942`,
unchanged), the team API contract, 6 checks and integration tests T1 to T7 (T1: probability 0.1044, class 0, threshold
0.16), all pass.
Reports and decks: `report/AMDOR_Readmission_Team_Final_*.pdf`, `slides/AMDOR_Readmission_Team_*_Deck_CCG.pptx`.
Next: run T1 to T7 with AI Engineering (Godwin joins) and prepare the Data Science section together.

## Model 1.1 (candidate before the model comparison)

Version 1.0 was delivered on Day 5 and reproduced by the Data Science team. The joint review of the track and the
coordinator's remark on the number of inputs led to five agreed changes, applied in **version 1.1, the candidate final model** (the choice between it and Godwin's model is being made on
the same training folds, see below)
(notebook `readmission_v11_final.ipynb`). Rule: every choice on the training patients (grouped 5-fold cross-validation),
the threshold once on the validation patients, the final score once on the test patients.

| Change | Evidence |
|---|---|
| Raw fields in, risk out | the feature step `RawFeatures` is inside the saved pipeline; same inputs as the curation on all 99,343 encounters |
| Strack et al. (2014) diagnosis groups | ties with ICD-9 chapters under cross-validation (PR-AUC difference 0.0001), half the levels |
| Codes outside every group become `Other` | a real code is never read as missing |
| 20 inputs instead of 24 | max_glu_serum, n_drugs_changed, diabetesMed, change ranked last; removing them changes PR-AUC by -0.0008 (fold-to-fold sd 0.0086) |
| Threshold 0.155 by the 5:1 cost rule | flat optimum 0.155 to 0.185 on validation; 0.155 matches the confirmed workload (about 1 discharge in 5) |

| Test result (14,906 encounters, used once) | Version 1.0 | Version 1.1 |
|---|---|---|
| ROC-AUC | 0.660 | 0.661 (95 % CI 0.647 to 0.678) |
| PR-AUC (chance 0.114) | 0.211 | 0.213 (95 % CI 0.190 to 0.240) |
| Flagged / recall / precision at 0.155 | 20.3 % / 36.5 % / 20.5 % | 20.1 % / 35.6 % / 20.2 % |

Calibration: mean predicted risk 11.3 %, observed 11.4 %. To follow: recall 31 % for men against 39 % for women;
ROC-AUC 0.634 for patients aged 70 and over.

## The joint review: what was adopted

Version 1.1 comes from a joint review with **Ogheneughwe Godwin AKISE** (Data Science track), who reproduced version 1.0,
compared his own model with it on the same patients and sent recommendations and a complete hand-off.

| Adopted from the joint review | Where |
|---|---|
| 3 `Unknown/Invalid` gender rows kept; `split_assignment.csv` as team standard; gender not an input | notebook Parts 1 and 2 |
| Strack et al. (2014) diagnosis groups; codes outside every group -> `Other` | `readmission_v11.py`, Part 3.4 |
| Inputs chosen by grouped 5-fold CV on training patients only; PR-AUC primary | Part 3 |
| 5:1 cost rule for the threshold, about 1 discharge in 5 | Part 5 |
| Feature step inside the pipeline and a `predict()` helper | `readmission_v11.py`, package `predict.py` |
| Time-ordered check | Part 5.3 |
| API contract (response format, defaults, disclaimer, threshold read from the config) | package `docs/API_CONTRACT.md`, `model_config.json` |
| Integration tests T1 to T7 and the hand-off tracker | package `run_integration_tests.py`, `docs/HANDOFFS.md` |

Still open: the choice between his 42-input model and version 1.1. On the validation patients the two were within 0.002
PR-AUC, but by the agreed rule the choice is made on the training folds: the fold file has been shared and the decision
rule fixed in advance (a difference smaller than the fold-to-fold spread, about 0.009, is a tie and keeps the simpler
model). Version 1.1 is the candidate final model until then. Not adopted, with the reason: his library set (xgboost 3.4.1 and numpy 2.5.3 need Python
3.12 or later; under it the saved model gives the same scores, but a refit changes 425 of 14,906 test decisions:
`scripts/v11_check_library_set.py`). The library set for the service is decided with AI Engineering.

## Folder

```
AMDOR_Readmission_Final_v1.1/
├── readmission_team_final.ipynb        FINAL notebook (executed): team model v1.2 final, independent check, Parts 0 to 9
├── readmission_team.py                 team model module: Godwin's feature step and pipeline, input checks
├── readmission_v11_final.ipynb         notebook of model 1.1 (executed), Parts 0 to 9
├── readmission_v11.py                  version 1.1 module: raw fields -> 20 inputs, Strack groups, input checks, pipeline
├── readmission_risk_prediction.ipynb   week-3 notebook (executed): version 1.0, Days 1 to 5, model card, references
├── readmission.py                      shared module: reading, cleaning rules, validation checks, features, split
├── data/raw/diabetic_data.csv          dataset supplied with the brief
├── data/reference/IDS_mapping.csv      official code tables of the three coded fields
├── models/                             readmission_team_rebuild.joblib + model_metadata_team.json (independent rebuild of the
│                                       final model; the delivered model is in external/ and the package); v1.1 and v1.0 models
├── results/team/                       team model: model choice (CV), threshold, test predictions, deciles, audit, summary
├── results/v11/                        v11_summary.json, input ranking and selection (CV), threshold cost, test predictions,
│                                       risk deciles, subgroup audit
├── results/                            version 1.0 results; split_assignment.csv (the team standard split)
├── figures/v11/                        the three figures of the final notebook; figures/: version 1.0 figures
├── package/DS_handoff_v1.2_final(.zip)  FINAL hand-off package: Godwin's model file, predict.py, contract, checks, T1 to T7
├── report/notes/                      recommendations to the other groups, replies and notes exchanged with Godwin
├── external/godwin_final_v1.2/         Godwin's final package (final fit, threshold record, results, watch points)
├── package/DS_handoff_v1.1.0(.zip)     package of model 1.1 (superseded)
├── report/                            final report v1.1 in two layouts (textbook and report)
├── slides/                              final decks v1.1 (CCG): technical and plain-language
├── scripts/team_make_package.py        rebuilds the final package around Godwin's delivered model
├── scripts/v11_make_package.py         rebuilds the package of model 1.1
├── scripts/v11_score_file.py           scores a CSV written like diabetic_data.csv with model 1.1
├── scripts/v11_check_library_set.py   refits model 1.1 in the current environment and compares (library-set check)
├── docs/HANDOFFS.md                    hand-off tracker and integration tests T1 to T7
├── scripts/build_curated_data.py       rebuilds the curated data (v1.0 curation, unchanged)
├── scripts/score_file.py               scores a CSV with model 1.0
├── app/, tests/                        FastAPI service and tests of version 1.0
├── WORK_LOG.md                         individual work log, with the version 1.1 entry
├── environment.yml                     conda environment (pinned versions)
├── requirements.txt                    the same environment with pip
└── requirements-model.txt              serving libraries only (for the package)
```

## Run it with Anaconda and JupyterLab

Open **Anaconda Prompt**, go to the project folder and create the environment once:

```
cd path\to\AMDOR_Readmission_Final_v1.1
conda env create -f environment.yml
```

Then, at each working session:

```
conda activate amdor-readmission
jupyter lab
```

Open `readmission_team_final.ipynb` (final) and choose *Kernel > Restart Kernel and Run All Cells* (about five minutes; seed 42,
identical numbers at each run). Without conda: `pip install -r requirements.txt` in a Python 3.11 environment.

## Check the hand-off package (one command)

```
cd package\DS_handoff_v1.2_final
python verify_handoff.py --data ..\..\data\raw\diabetic_data.csv
```

The last line must read `ALL CHECKS PASSED`. Then `python run_integration_tests.py` (tests T1 to T7 of the API
contract) must read `ALL INTEGRATION TESTS PASSED`. To rebuild the package after a new run of the notebook:
`python scripts/team_make_package.py`.

## Score a file with the final model

```
python scripts/v11_score_file.py data/raw/diabetic_data.csv results/v11/scores.csv
```

## Version 1.0 (Day 5): main results

| Result | Value |
|---|---|
| Data contract | all 11 validation checks pass; 101,766 encounters, 71,518 patients, 11,357 <30 (11.16 %), as in the brief |
| Strongest signals | prior inpatient stays (8.4 % with none, 25.7 % with three or more); discharge to a care facility or another hospital (16 to 17 % against 9.3 % home) |
| Split | by patient, 70 / 15 / 15 %, no patient in two sets; 2,423 encounters ending in death or hospice removed |
| Model comparison (grouped 5-fold CV) | XGBoost ROC-AUC 0.668, PR-AUC 0.220; random forest 0.668; logistic regression 0.657; decision tree 0.647 |
| Class imbalance | handled by the threshold; re-weighting left the ranking unchanged and inflated the risks about fourfold |
| Test set (used once, 14,906 encounters) | ROC-AUC 0.660 (95 % CI 0.646 to 0.676), PR-AUC 0.211 (chance 0.114) |
| Decision at threshold 0.155 | 20.3 % flagged, recall 36.5 %, precision 20.5 %; per 1,000 discharges: 42 early readmissions reached, 161 false alarms, 72 missed |
| Calibration | intercept 0.008, slope 0.93; top decile readmitted 2.2 times as often as the average |
| Decision curve | positive net benefit over follow-up-everybody and follow-up-nobody from 2 % to 40 % |
| Subgroups | similar by gender and in the two large race groups; lower ROC-AUC for ages 70 and over (0.630) than under 50 (0.705) |
| Drivers | prior inpatient stays and discharge destination, by SHAP, permutation importance and odds ratios |
| Deployment | model package, FastAPI service and form; training and serving share one preprocessing path; 8 / 8 acceptance checks, 6 / 6 API tests |

## Rebuild the curated data (one command)

```
python scripts/build_curated_data.py
```

## Serve the model (API and form)

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the form, or http://127.0.0.1:8000/docs for the interactive documentation, or send:

```
POST /predict
{"age": "[70-80)", "admission_type_id": 1, "discharge_disposition_id": 3, "admission_source_id": 7, "time_in_hospital": 8,
 "medical_specialty": "InternalMedicine", "num_lab_procedures": 60, "num_procedures": 1, "num_medications": 24,
 "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 3, "diag_1": "428", "diag_2": "250.02", "diag_3": "403",
 "number_diagnoses": 9, "insulin": "Up", "metformin": "No", "change": "Ch", "diabetesMed": "Yes"}
-> {"probability": 0.2794, "predicted_class": 1, "threshold": 0.155, "decision": "flag for follow-up review", ...}
```

## Test the API and score a file

```
pytest -q
python scripts/score_file.py --input data/raw/diabetic_data.csv --output results/scores.csv
```

## Rules of the brief

`<30` = 1, `>30` and `NO` = 0; patient-aware split with seed 42; `patient_nbr` is a grouping key only; the test set is
scored once, after every choice; the same preprocessing is used in training and in the API; every number of the report is
computed by the notebook.

## Licence

MIT, see `LICENSE`. The dataset and its code tables keep the terms of their public release.

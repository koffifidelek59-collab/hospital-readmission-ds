# Work log: KOUAME Koffi Fidèle, Data Science track (AMD-2026-47791)

Programme 03, Hospital Readmission Risk Prediction. Individual evidence required by section 6 of the brief: work
completed, decisions, tools, blockers, and hand-offs. Every item points to the evidence in this project.

## Task statement

Own the Data Science workstream of section 9.2: target and feature specification, baseline, candidate models,
evaluation and threshold, interpretation and packaging, under the shared standards of section 9.1.
**Completion check:** the acceptance checks of section 9.2 pass (notebook Table 5.3) and the model package and API
are usable by the AI Engineering track (`tests/test_api.py` passes).

## Monday: launch and data contract

| Item | Content |
|---|---|
| Work completed | Raw file profiled; data dictionary of the 49 columns; missing-value decisions; target mapping; ten KPIs |
| Decisions | '?' and 'Unknown/Invalid' are missing values; 'None' in the two lab fields means "Not measured"; `<30` = 1 |
| Tools | Python, pandas, the official code tables `IDS_mapping.csv` of the public release |
| Blockers | The supplied file has no `encounter_id` and no dates: encounters of one patient cannot be ordered |
| Evidence | Notebook Day 1; `readmission.py` (`read_raw`, `curate`, `validate`); `results/data_dictionary.csv` |
| Hand-off prepared | Dictionary, target mapping and cleaning rules for Data Engineering and Data Analytics |

## Tuesday: build

| Item | Content |
|---|---|
| Work completed | Analyses A2 to A9 with counts and 95 % intervals; feature specification; patient-aware split; baseline |
| Decisions | Expired and hospice encounters removed from modelling data (2,423); race and gender not used as inputs; the count of encounters in the file excluded (future information) |
| Tools | scikit-learn `StratifiedGroupKFold`, `LogisticRegression`, `Pipeline` |
| Evidence | Notebook Day 2; `results/split_assignment.csv`; `data/curated/readmission_model_v1.0.csv` |
| Hand-off prepared | Input/output contract draft for AI Engineering (feature list, Table 2.9) |

## Wednesday: integrate

| Item | Content |
|---|---|
| Work completed | Grouped 5-fold cross-validation of logistic regression, decision tree, random forest and XGBoost; class-imbalance study; selection |
| Decisions | Best setting per family chosen by PR-AUC; no re-weighting (it inflates the probabilities, ranking unchanged); XGBoost selected, logistic regression kept as reference |
| Evidence | Notebook Day 3; `results/cv_folds.csv` |

## Thursday: test

| Item | Content |
|---|---|
| Work completed | Threshold on validation (maximum F1, 0.155); single test evaluation with patient bootstrap; calibration; decision curve; subgroup audit; SHAP, permutation importance, odds ratios; model package; API and integration test |
| Defects found and fixed | Figure layout (clipped labels) corrected; API builds a raw row and reuses `curate()` so that training and serving share one preprocessing path (200 raw test encounters: identical probabilities) |
| Evidence | Notebook Days 4 and 5; `models/`; `app/main.py`; `tests/test_api.py`; `results/test_predictions.csv` |
| Hand-off prepared | Model package, metadata, `GET /schema` contract and tested `POST /predict` for AI Engineering |

## Friday: demo

| Item | Content |
|---|---|
| Work completed | Model card, limitations, hand-off note, report and slides |
| Evidence | `results/handoff_note.md`; `report/`; `slides/` |
| What I learned | On a rare outcome, accuracy and the 0.5 threshold mislead; a patient-aware split and a single use of the test set are what make the reported numbers honest |

## After Day 5: joint review and final model 1.1

| Item | Content |
|---|---|
| Work completed | Peer review of version 1.0 (reproduced by the team, 9 / 9 checks); coordinator's remark on the number of inputs tested; inputs and diagnosis groups re-chosen on training patients only; final model 1.1 fitted, threshold set once on validation, test scored once; package v1.1.0, final report and decks |
| Decisions | Strack et al. (2014) diagnosis groups (tie with chapters, half the levels); 20 inputs (four inputs with no measurable value removed); feature step inside the pipeline (raw fields in); threshold 0.155 inside the flat optimum of the 5:1 cost rule, matching the confirmed workload |
| Tools | scikit-learn `StratifiedGroupKFold` (5 folds, training patients), XGBoost out-of-fold contributions, patient-level bootstrap |
| Blockers | First check of the number of inputs used the validation patients; corrected after the joint review (choices redone by cross-validation on training patients only) |
| Evidence | `readmission_v11_final.ipynb`; `readmission_v11.py`; `results/v11/`; `package/DS_handoff_v1.1.0` (all checks pass); `report/` |
| Joint review | With Ogheneughwe Godwin AKISE: his recommendations, API contract, integration tests T1 to T7 and hand-off tracker adopted (notebook Part 9, `docs/HANDOFFS.md`); choice between his model and version 1.1 in progress on the same training folds (fold file shared, rule fixed in advance); his library set tested (needs Python 3.12; a refit changes 425 of 14,906 test decisions) |
| Hand-off prepared | Package v1.1.0 for AI Engineering (his contract, 6 checks and T1 to T7 pass); model results and group gaps for Data Analytics; note to the coordinator |

## Team model 1.2 (first build, superseded by the final below)

| Item | Content |
|---|---|
| Work completed | Training folds shared and checked (ALL FOLD CHECKS PASSED); Godwin's fold scores received and reproduced exactly (his library set) and in the Python 3.11 set; team model fitted once, threshold set once on validation, test scored once; package v1.2.0, final report, decks |
| Decisions | By the rule fixed in advance, Godwin's model (37 inputs) kept: PR-AUC 0.2290 vs 0.2197 (Python 3.11), ahead on 5 of 5 folds; threshold 0.15 (5:1 cost rule within the confirmed workload) |
| Results | Test: ROC-AUC 0.669, PR-AUC 0.227, recall 38.0 % with 20.3 % flagged |
| Evidence | `readmission_team_final.ipynb`, `readmission_team.py`, `results/team/`, `package/DS_handoff_v1.2.0` |
| Hand-off prepared | Package v1.2.0 for AI Engineering (same contract; new model file and threshold); results for Data Analytics; verification by Godwin |

## Final: the team model `readmission-ds-v1.2-final`

| Item | Content |
|---|---|
| Work completed | Godwin's final fit and package received (`external/godwin_final_v1.2`); his updated `--reproduce` check run on Linux: "Reproduced", delivered files unchanged; my build aligned on his: same threshold rule, his model file packaged, his sample request (T1 = 0.1044); watch points added to notebook, reports and decks |
| Decisions | Threshold 0.16: lowest cost at 5:1 on validation (grid 0.020 to 0.600, step 0.005), recorded before the test; my 0.15 dropped as the main threshold (choosing it after the test would be test-informed) and kept only as a validation operating point (about 1 in 5, +0.3 % cost) |
| Results | Test (once): ROC-AUC 0.669, PR-AUC 0.227, recall 33.1 %, precision 22.1 %, 17.1 % flagged; my rebuild and his model give identical probabilities |
| Watch points | ROC-AUC 0.682 / 0.671 / 0.653 by time third; recall 36.2 % women vs 29.1 % men; 66 % of missed readmissions with no prior inpatient stay |
| Evidence | `readmission_team_final.ipynb`, `results/team/`, `package/DS_handoff_v1.2_final` (6 checks and T1 to T7 pass in a clean Python 3.11 environment) |
| Next | Done on 19 December (see below) |

## 19 December: display fields, team rules and the joint test with AI Engineering

| Item | Content |
|---|---|
| Work completed | Godwin's updated package checked on Linux (Python 3.11, "Reproduced: identical test numbers") and on Windows (Python 3.13, delivered model unchanged; refit slightly outside the tolerance, a platform effect); the two packages compared file by file (same model file, same answers on every test input); display fields, rounding rule and team input rule added to the official package with Godwin's code; review of Godwin's full repository; joint T1 to T7 session with AI Engineering |
| Decisions | One package, one answer: the official package mirrors Godwin's changes; risk shown to one decimal with the decision line, the reference rate (0.1139, recomputed on the in-scope training encounters) and the disclaimer; a risk just below the threshold is rounded down (15.9 %, never 16.0 % next to "below 16 %"); allowed values are the training values, numeric ranges 0 to twice the training maximum |
| Results | Official package: 8 / 8 integration tests and all hand-off checks pass on Linux and Windows; identical responses to Godwin's package on 14 requests; joint test in the app: 7 / 7 passed (T4 and T5 after a rerun in the session) |
| Evidence | `package/DS_handoff_v1.2_final` (rebuilt by `scripts/team_make_package.py` with `package/team_updates_19dec/`), `package/T1_T7_test_inputs/`, `report/AMDOR_Joint_Integration_Report_DS_AIE.pdf`, `report/notes/` |
| Open items | Count confirmations from Data Engineering and Data Analytics (requested 19 Dec); no blockers |

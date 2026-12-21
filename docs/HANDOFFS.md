# AMDOR Analytics: Data Science hand-offs (team model readmission-ds-v1.2-final)
**AMDOR Analytics** · Hospital Readmission Risk Prediction · KOUAME Koffi Fidèle, Data Science track
Tracker format and integration tests from the hand-off of **Ogheneughwe Godwin AKISE** (joint review), adopted by the track.

Update the **Status** column as each hand-off is sent or received, and record it in `WORK_LOG.md` too.

## 1. Hand-offs I send

| # | Hand-off | To | Files | Status | How the receiver checks it |
|---|---|---|---|---|---|
| S1 | Final model, preprocessing, threshold, API contract | AI Engineering | `package/DS_handoff_v1.2_final.zip` (Godwin's model file, team contract, display fields and team input rule of 19 Dec) | **Delivered; validated in the app (T1 to T7, 7 / 7, 19 Dec)** | `python verify_handoff.py --data diabetic_data.csv` (6 checks) and `python run_integration_tests.py` (T1 to T7) |
| S2 | Model results, group gaps and watch points | Data Analytics | `report/AMDOR_Readmission_Team_Final_Textbook.pdf`, `results/team/` | **Ready** | Test ROC-AUC 0.669, PR-AUC 0.227; recall by group in `subgroup_audit_test_team.csv` |
| S3 | Curated data contract (unchanged, v1.0) | Data Engineering | `DS_to_DE_handoff_v1.0.0` | **Sent** (v1.0) | `verify_curated_data.py`: CURATED DATA MATCHES THE CONTRACT |
| S4 | Method and results for the joint review | Data Science track | `AMDOR_Readmission_Final_v1.1.zip` | **Ready** | `readmission_v11_final.ipynb` runs end to end; same numbers |
| S5 | Final model and decision | Coordinator | team final report, technical deck | **Ready** | Team model v1.2 final, threshold 0.16 (lowest 5:1 cost), 17.1 % flagged; three watch points |
| S6 | Training folds for the model comparison | Ogheneughwe Godwin AKISE (DS) | `DS_training_folds_v1.0.zip` | **Sent** | `python check_folds.py --split split_assignment.csv`: ALL FOLD CHECKS PASSED |

## 2. Hand-offs I receive

| # | Hand-off | From | What I need from it | What I do with it | Status |
|---|---|---|---|---|---|
| R1 | Joint review of version 1.0 | Ogheneughwe Godwin AKISE (DS) | reproduction, comparison, recommendations, API contract, tests | applied in version 1.1 (notebook Part 9) | **Received, applied** |
| R2 | Counts and diagnosis groups confirmation | Data Analytics | Strack et al. (2014) or ICD-9 chapters; the counts | keep Strack (default) or switch and re-run Part 3 | Requested 19 Dec |
| R3 | Library set for the service | AI Engineering | the versions they will serve with | the app serves the official package with `requirements-model.txt` | **Closed (19 Dec)** |
| R4 | Integration run (T1 to T7) in the app | AI Engineering | confirmation of field names, route and results | joint session; T4 and T5 rerun in the session | **Done: 7 / 7 passed (19 Dec)** |
| R5 | His model scored on the shared training folds | Ogheneughwe Godwin AKISE (DS) | fold-by-fold ROC-AUC and PR-AUC of his model | rule applied: his model kept (team model 1.2) | **Received, reproduced** |
| R6 | Final fit, threshold record and final package | Ogheneughwe Godwin AKISE (DS) | `readmission-ds-v1.2-final`, threshold 0.16, watch points | rebuilt independently (identical probabilities), packaged, reproduce check run on Linux | **Received, verified** |

## 3. Count checkpoints (raw `diabetic_data.csv`)

| Checkpoint | Value |
|---|---|
| Encounters / columns | 101,766 / 49 (no `encounter_id`) |
| Unique patients | 71,518 |
| Readmitted `<30` / `>30` / `NO` | 11,357 / 35,545 / 54,864 |
| Expired or hospice discharges (IDs 11, 13, 14, 19, 20, 21) | 2,423 |
| Modelling encounters (3 `Unknown/Invalid` gender rows kept) | 99,343 |
| Train / validation / test (patient-aware, seed 42, `split_assignment.csv`) | 69,538 / 14,899 / 14,906; 0 patients in two sets |

## 4. Integration tests (with AI Engineering), automated in `run_integration_tests.py`

| Test | Input | Expected result | Status (package, and in the app on 19 Dec) |
|---|---|---|---|
| T1 Happy path | `sample_request.json` | `ok: true`, probability 0.1044, class 0, threshold 0.16, version `readmission-ds-v1.2-final` | PASS; app: PASS |
| T2 Missing required field | remove `diag_1` | `ok: false`, "missing field: diag_1" | PASS; app: PASS |
| T3 Out of scope | `discharge_disposition_id = 11` | `ok: false`, expired or hospice message | PASS; app: PASS |
| T4 Wrong type | `number_inpatient = "abc"` | `ok: false`, "must be a number" | PASS; app: PASS |
| T5 Optional fields | required fields only | `ok: true` (defaults applied) | PASS; app: PASS |
| T6 Threshold read from config | change `threshold` in `model_config.json` | the new threshold is used without a code change | PASS; app: PASS |
| T7 Disclaimer shown | any result | the disclaimer is returned (the app must show it next to the estimate) | PASS; app: PASS |

## 5. Data Engineering count confirmation

| # | Hand-off | From | Status |
|---|---|---|---|
| R7 | Record counts of the curated data | Data Engineering | Requested 19 Dec |

<div align="center">

<img src="assets/amdor_logo.png" alt="AMDOR Analytics" width="230">

# Who Comes Back Within 30 Days?

### Hospital Readmission Risk for 101,766 Diabetes Encounters, from Raw Records to a Tested App

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-2E8B57?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-scoring%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Joint test](https://img.shields.io/badge/Joint%20test%20with%20AI%20Engineering-7%2F7%20passed-22C55E?style=for-the-badge)
![Report](https://img.shields.io/badge/Report-14%20pages-B51963?style=for-the-badge&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

**Data audit &nbsp;·&nbsp; Patient-aware split &nbsp;·&nbsp; Shared training folds &nbsp;·&nbsp; Model choice by a rule fixed in advance &nbsp;·&nbsp; Threshold by cost &nbsp;·&nbsp; Test used once &nbsp;·&nbsp; Hand-off package &nbsp;·&nbsp; Joint integration test**

<sub>

[**Question**](#-the-clinical-question) &nbsp;•&nbsp; [**Results**](#-eight-questions-eight-answers) &nbsp;•&nbsp; [**Plan**](#-the-plan-for-the-care-team) &nbsp;•&nbsp; [**Evidence**](#-the-evidence) &nbsp;•&nbsp; [**Method**](#-method) &nbsp;•&nbsp; [**Model**](#-the-model) &nbsp;•&nbsp; [**Run it**](#-run-it)

</sub>

**AMDOR Analytics Data Science Internship 2026 &nbsp;·&nbsp; Week 3, Programme 03: Hospital Readmission Risk Prediction (Data Science track)**

</div>

<br>

> [!IMPORTANT]
> Learning and research prototype. It describes statistical associations in historical data; it is not a diagnosis,
> a treatment recommendation or a clinical decision tool.

## 🎯 The clinical question

Between 1999 and 2008, **130 US hospitals** recorded **101,766 inpatient encounters** of patients with diabetes (71,518 patients). **11.2 %** of these encounters were followed by a new admission **within 30 days**. A readmission is costly for the hospital and hard on the patient, and a follow-up call after discharge can prevent some of them. The care team cannot call everybody, so the useful question is:

<table>
<tr>
<td>

**Can the information available at discharge rank the encounters by risk, honestly enough to choose whom to call first?**

</td>
</tr>
</table>

This project answers it through one reproducible pipeline: **one raw file → 11 data checks → an exploration of who comes back → a split by patient → a model chosen on shared folds → a threshold set by cost → one test on patients never seen → a hand-off package → an API tested with AI Engineering in the app.**

> [!NOTE]
> Accuracy is useless here: a model that predicts "no readmission" for everybody is right **88.8 %** of the time and finds nobody. The model is judged on how well it **ranks** encounters (ROC-AUC, PR-AUC), and the threshold is chosen by **cost**: a missed readmission counts **five times** an unneeded call. The same patient can appear several times in the file, so the split keeps **all encounters of a patient on the same side**.

<p align="center"><img src="figures/fig02_outcome.png" alt="The outcome: three classes of the readmitted field and the binary target" width="78%"><br><sub>Only one encounter in nine is followed by a readmission within 30 days: the classes are imbalanced.</sub></p>

<br>

## ❓ Eight questions, eight answers

| | Question | Answer | |
|:---:|---|---|:---:|
| **Q1** | **Can the data be trusted?** | Yes, after curation. **11 of 11 checks pass**: 101,766 rows, 71,518 patients, no duplicate row, no `?` left, every code found in the official tables. `weight` (96.9 % missing) and `payer_code` (39.6 %) are not used as inputs; a missing `medical_specialty` (49.1 %) becomes its own level. | <sub>`fig01`</sub> |
| **Q2** | **How rare is the event?** | **11.2 %** of encounters (11,357) are readmitted within 30 days, 34.9 % later, 53.9 % never. **23.5 %** of patients have more than one encounter, so encounters are not independent. | <sub>`fig02`</sub> |
| **Q3** | **What signals a readmission?** | **Past hospital use**: the rate rises from **8.4 %** with no prior inpatient stay to **25.7 %** with three or more. Discharge matters too: **16.3 %** after a care facility, **9.3 %** after home. **No patient who died is readmitted**, so expired and hospice discharges (2,423) leave the modelling data. | <sub>`fig05`-`fig07`</sub> |
| **Q4** | **How is the evaluation kept honest?** | **99,343 encounters** split **by patient**: training 69,538, validation 14,899, test 14,906. Every choice is made by **cross-validation on five shared training folds**; validation is used **once** (threshold), the test **once** (final scores). | <sub>`results/`</sub> |
| **Q5** | **Which model?** | Two Data Science models were compared fold by fold with a rule fixed in advance. Ogheneughwe Godwin AKISE's **XGBoost pipeline (37 inputs)** reaches PR-AUC **0.229** against 0.220 for model 1.1 and is **ahead on 5 of 5 folds**: it becomes the **team model**. My independent rebuild gives **identical probabilities**. | <sub>`team/folds`</sub> |
| **Q6** | **Where is the threshold?** | **0.16**: the lowest cost at 5 : 1 on validation, recorded before any test patient was loaded. It flags **17.3 %** of discharges (about 1 in 6) and finds **37.1 %** of the readmissions. The cost is flat between 0.15 and 0.17: **0.15** (about 1 in 5) costs only 0.3 % more. | <sub>`team/threshold`</sub> |
| **Q7** | **How good is it on new patients?** | Test, scored once: **ROC-AUC 0.669** (0.654 to 0.684), **PR-AUC 0.227** (chance 0.114), **recall 33.1 %**, **precision 22.1 %**. Out of 1,000 discharges it lists about **171**; **38** of them come back, twice a random list of the same size. Calibration: **11.2 %** predicted, **11.4 %** observed. | <sub>`team/calibration`</sub> |
| **Q8** | **Is it stable and fair?** | Three **watch points**: ROC-AUC falls from **0.682 to 0.653** from the earliest to the latest patients (drift); recall is **36.2 %** for women against **29.1 %** for men; **66 %** of the missed readmissions had **no prior inpatient stay**, the model's blind spot. | <sub>`team/subgroups`</sub> |

<table>
<tr>
<td width="50%" valign="top">

### 🏥 History beats everything else
No single field separates the patients well, but **prior inpatient and emergency visits** carry the strongest signal. This is also the limit of the model: a patient admitted for the first time gives it little to work with.

</td>
<td width="50%" valign="top">

### 🤝 One team, one answer
Two models, one rule fixed in advance, one winner. The official package answers **exactly** like Godwin's package on every test input, and the app built by AI Engineering passed **T1 to T7, 7 / 7**, in a joint session on 19 December.

</td>
</tr>
</table>

<br>

## 📬 The plan for the care team

| | Action | Evidence |
|:---:|---|---|
| **1** | 📋 **Use the score to rank discharges for a follow-up call** | At 0.16 the list holds about **1 discharge in 6** and finds **1 readmission in 3**, twice the yield of a random list. |
| **2** | 🖥️ **Show the risk to one decimal, with the decision line and the disclaimer** | "Estimated 30-day readmission risk: 10.4 %. Below the follow-up threshold (16 %). Average for all discharges: 11.4 %." Never the raw probability or "Class 0 / 1". |
| **3** | ⚖️ **Move the threshold only by changing `model_config.json`** | 0.15 (about 1 in 5) is a validated alternative for a larger team; the app reads the value without a code change (test T6). |
| **4** | 🚫 **Do not score expired or hospice discharges** | They are out of scope and refused with one clear message (test T3). |
| **5** | 🔍 **Review first-time admissions with the care team, not the score alone** | 66 % of the missed readmissions had no prior inpatient stay. |
| **6** | 📉 **Monitor drift and recall by group** | ROC-AUC falls from 0.682 to 0.653 over time; recall is 7 points lower for men. |
| **7** | 🔄 **Retrain and recalibrate on a recent local extract** | The data stop in 2008 and come from US hospitals. |
| **8** | 🧾 **Keep one package for all teams** | `package/DS_handoff_v1.2_final`: one model file (SHA-256 checked), one contract, 8 / 8 integration tests. |

<br>

## 📈 The evidence

<p align="center"><img src="figures/team/fig_team_threshold.png" alt="Cost of each threshold at 5 to 1 and share of discharges flagged, on validation" width="86%"><br><b>The threshold, chosen by cost</b> · <sub>left: extra cost of each threshold against the lowest; right: share of discharges flagged; green band: within 0.5 % of the lowest cost</sub></p>

<table>
<tr>
<td width="50%" align="center"><img src="figures/team/fig_team_folds.png" alt="PR-AUC of model 1.1 and of the team model on the five shared training folds"><br><b>The model choice</b><br><sub>Q5 · the team model is ahead on 5 of 5 folds</sub></td>
<td width="50%" align="center"><img src="figures/team/fig_team_calibration.png" alt="Predicted against observed readmission rate in ten risk groups"><br><b>Calibration on the test patients</b><br><sub>Q7 · predicted risk follows the observed rate</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/team/fig_team_subgroups.png" alt="Recall by gender, race and age group at the threshold"><br><b>Recall by group</b><br><sub>Q8 · 36 % for women, 29 % for men</sub></td>
<td align="center"><img src="figures/fig06_utilisation.png" alt="Readmission rate by length of stay and by prior visits"><br><b>Past hospital use</b><br><sub>Q3 · from 8.4 % to 25.7 % with prior inpatient stays</sub></td>
</tr>
<tr>
<td align="center"><img src="figures/fig05_admission_discharge.png" alt="Readmission rate by admission type, source and discharge group"><br><b>Where the patient came from and went</b><br><sub>Q3 · care facility 16.3 %, home 9.3 %, expired 0 %</sub></td>
<td align="center"><img src="figures/fig07_diagnosis_medication.png" alt="Readmission rate by primary diagnosis and by medication pattern"><br><b>Diagnoses and medication</b><br><sub>Q3 · differences of a few points only</sub></td>
</tr>
</table>

<sub>All figures are in [`figures/`](figures): `fig01` to `fig15` for the week-3 analysis, [`figures/team/`](figures/team) for the team model, [`figures/v11/`](figures/v11) for model 1.1, and [`figures/plot/`](figures/plot) the same figures without caption, with `captions.json`.</sub>

<br>

## 📄 The reports and the presentations

| Document | Content |
|---|---|
| [`report/AMDOR_Readmission_Team_Final.pdf`](report/AMDOR_Readmission_Team_Final.pdf) | **14 pages**, textbook layout: the model choice on shared folds, the team model, the threshold, the test results, fairness, the three watch points, the hand-off package, who did what, limits and next steps |
| [`report/AMDOR_Joint_Integration_Report_DS_AIE.pdf`](report/AMDOR_Joint_Integration_Report_DS_AIE.pdf) | **9 pages**: the joint test with AI Engineering in the app, T1 to T7 with screenshots, **7 / 7 passed** |
| [`slides/AMDOR_Readmission_Team_Simple.pdf`](slides/AMDOR_Readmission_Team_Simple.pdf) | Simple deck, **9 slides**, for a general audience |
| [`slides/AMDOR_Readmission_Team_Technical.pdf`](slides/AMDOR_Readmission_Team_Technical.pdf) | Technical deck, **14 slides** |

<br>

## 🧪 Method

```mermaid
flowchart LR
    A[(diabetic_data.csv<br/>101,766 encounters)] --> B[Curation<br/>11 data checks]
    B --> C[Exploration<br/>10 KPIs, who comes back]
    C --> D[Split by patient<br/>70 / 15 / 15]
    D --> E[Five shared training folds]
    E --> F[Model 1.1 vs Godwin's XGBoost<br/>rule fixed in advance]
    F --> G[Validation, used once<br/>threshold 0.16 at 5 : 1]
    G --> H{{Test, used once<br/>ROC-AUC 0.669, PR-AUC 0.227}}
    H --> I[Hand-off package<br/>v1.2 final, 8 / 8 tests]
    I --> J[FastAPI and the app<br/>joint test T1 to T7: 7 / 7]
```

<details>
<summary><b>🧹 Data curation and checks</b> <sub>(click to expand)</sub></summary>
<br>

The raw file is read as text so that `?` and `None` stay as written, then curated by one module (`readmission.py`) shared by the team.

| Check or rule | Result |
|---|---|
| Rows, patients, classes | 101,766 rows, 71,518 patients; `<30` 11,357, `>30` 35,545, `NO` 54,864 |
| Duplicate rows, `?` left after curation | 0 and 0 |
| Codes absent from the official ID tables | 0 |
| Length of stay outside 1 to 14 days | 0 |
| Missing values | `weight` 96.9 %, `medical_specialty` 49.1 %, `payer_code` 39.6 %, `race` 2.2 %, `diag_3` 1.4 % |
| Not measured (not missing) | `max_glu_serum` 96,420 and `A1Cresult` 84,748 encounters: kept as a "not measured" level |
| Out of scope | 1,652 expired and 771 hospice discharges removed: **99,343** modelling rows |
| Outcome | binary target `readmitted == "<30"`, checked against the raw field |

</details>

<details>
<summary><b>🔒 Validation design: how the evaluation stays honest</b> <sub>(click to expand)</sub></summary>
<br>

- **Split by patient, not by row.** 23.5 % of patients have several encounters; all of them stay in one set, so the model is never tested on a patient it has seen.
- **Every choice on the training patients.** Inputs, grouping of rare levels and the model choice are decided by **grouped five-fold cross-validation**, on folds shared by the whole team.
- **The model choice is itself a choice.** It was made on the same folds, with a rule written before the comparison: a gap smaller than the fold-to-fold spread (about 0.009) is a tie and keeps the simpler model.
- **Validation used once**, for the threshold (grid 0.020 to 0.600, step 0.005), and the threshold recorded before any test patient was loaded.
- **Test used once**, at the end, with 95 % patient-bootstrap intervals.
- **Outcome fields are never inputs**; race and gender are used only to audit the model.
- **`random_state = 42` everywhere**: every number is identical at each run.

</details>

<details>
<summary><b>📐 Models and scores</b> <sub>(click to expand)</sub></summary>
<br>

Mean PR-AUC on the five shared training folds (validation and test not used).

| Model | Inputs | PR-AUC | Environment |
|---|:---:|:---:|---|
| Model 1.0 (KOUAME) | 24 | 0.2199 | Python 3.11 and 3.12 |
| Model 1.1 (KOUAME) | 20 | 0.2197 | Python 3.11 and 3.12 |
| Logistic baseline (Godwin) | 41 | 0.2133 | Python 3.12 |
| XGBoost (Godwin) | 41 | 0.2298 | Python 3.12 |
| **XGBoost (Godwin), team model** | **37** | **0.2310** | Python 3.12 |
| **Team model, refitted here** | **37** | **0.2290** | Python 3.11 (library set of the service) |

The team model is ahead of model 1.1 on 5 of 5 folds in both library sets (difference 0.009 to 0.011). Its 41-input and 37-input versions tie, so the simpler one is kept. The gain is consistent but modest, about one point of PR-AUC.

</details>

<details>
<summary><b>📊 Statistical approach</b> <sub>(click to expand)</sub></summary>
<br>

- **Rates with 95 % intervals** for the exploration, by admission, discharge, diagnosis group (Strack et al., 2014) and prior use.
- **Grouped (patient) cross-validation** on shared folds for every choice, with a decision rule fixed in advance.
- **ROC-AUC and PR-AUC** to judge the ranking ([Saito and Rehmsmeier, 2015](https://doi.org/10.1371/journal.pone.0118432)), never accuracy.
- **Threshold by expected cost** at 5 : 1 on validation, with the share flagged reported, not targeted.
- **Patient bootstrap** for the 95 % intervals of the test scores.
- **Calibration by risk decile**, **decision curve** ([Vickers and Elkin, 2006](https://doi.org/10.1177/0272989X06295361)) and **recall by group** for the audit.

</details>

<details>
<summary><b>📁 Repository structure</b> <sub>(click to expand)</sub></summary>
<br>

```
hospital-readmission-ds/
├── readmission_team_final.ipynb      # Final notebook: model choice, rebuild, threshold, test, audits, package, executed
├── readmission.py                    # Shared module: reading, curation rules, 11 data checks, modelling rows
├── readmission_team.py               # Team model: raw fields, allowed values, input checks
├── readmission_v11.py                # Model 1.1, the other candidate of the model choice
├── environment.yml                   # Conda environment with pinned versions
├── requirements.txt                  # Same environment with pip
├── requirements-model.txt            # Inference only (the package)
├── data/
│   ├── raw/diabetic_data.csv         # UCI Diabetes 130-US Hospitals (CC BY 4.0)
│   └── reference/IDS_mapping.csv     # Labels of the admission and discharge IDs
├── results/                          # Split, training folds, data checks, KPIs, test predictions, summary.json
│   ├── team/                         # Model choice, threshold cost, test results and audits of the team model
│   ├── v11/                          # Results of model 1.1
│   └── tables/                       # Tables of the notebook in JSON
├── figures/                          # fig01 to fig15 (week-3 analysis)
│   ├── team/  v11/                   # Figures of the team model and of model 1.1
│   └── plot/                         # Same figures without caption, and captions.json
├── models/                           # Independent rebuild of the team model, models 1.0 and 1.1, metadata
├── package/
│   ├── DS_handoff_v1.2_final/        # Official hand-off package (and its zip)
│   ├── T1_T7_test_inputs/            # Inputs of the joint test (and their zip)
│   └── team_updates_19dec/           # Files updated on 19 December
├── app/main.py                       # FastAPI scoring API serving the official package
├── tests/test_api.py                 # 4 API tests
├── scripts/                          # Package builder, file scoring, data curation, notes builders
├── report/                           # Final report (textbook layout) and joint integration report
├── slides/                           # Simple and technical decks (PDF)
├── docs/                             # Model card, datasheet, API contract, hand-offs, project history
├── external/godwin_final_v1.2/       # Godwin's final package: final fit and threshold record
├── archive/                          # Versions 1.0 and 1.1, superseded, kept for traceability
├── assets/                           # amdor_logo.png; fonts/ (TeX Gyre, GUST Font License)
├── WORK_LOG.md                       # What was done, decided and checked, day by day
├── LICENSE
└── .gitignore
```

</details>

<br>

## 🤖 The model

| Field | Value |
|---|---|
| **Version** | `readmission-ds-v1.2-final`, team model of the Data Science track |
| **Model** | scikit-learn pipeline: feature step on the raw fields, median imputation and scaling, one-hot encoding (levels under 50 encounters grouped), **XGBoost** (400 trees, depth 5, learning rate 0.05, subsample and column sample 0.8, seed 42) |
| **Inputs** | 38 raw fields of one encounter → 37 inputs: age in years, the stay counts, total prior visits, number of drugs given, Strack et al. (2014) diagnosis groups, admission and discharge codes, specialty, HbA1c, 21 drug fields |
| **Not inputs** | race and gender (audit only), weight, payer code, identifiers |
| **Output** | probability of a readmission within 30 days, decision against the threshold, risk to one decimal with a decision line, the reference rate (11.4 %) and a disclaimer |
| **Threshold** | **0.16**: lowest cost at 5 : 1 (missed readmission : extra call) on validation |
| **Test results** | ROC-AUC 0.669, PR-AUC 0.227, recall 33.1 %, precision 22.1 %, 17.1 % flagged; 562 readmissions caught, 1,137 missed, 1,985 extra calls |
| **Model file** | `readmission_pipeline.joblib`, SHA-256 `e0d92478...ece942`, checked by `verify_handoff.py` |
| **Intended use** | rank discharges for a follow-up review, as a helper to the care team |
| **Out of scope** | expired or hospice discharges (refused), a decision on its own, other hospitals or periods without retraining |

The full model card is in [`docs/model_card.md`](docs/model_card.md), the data sheet in [`docs/datasheet.md`](docs/datasheet.md).

### Scoring one encounter

```bash
cd package/DS_handoff_v1.2_final
python predict.py ../T1_T7_test_inputs/T1_happy_path.json
```

```
"probability_readmit_30d": 0.1044, "predicted_class": 0, "threshold": 0.16,
"risk_percent": 10.4,
"display_text": "Estimated 30-day readmission risk: 10.4%. Below the follow-up threshold (16%).
                 Average for all discharges: 11.4%."
```

An expired or hospice discharge (`T3_out_of_scope_disposition_11.json`) gets one clear error instead of a score:

```
{"ok": false, "errors": ["discharge_disposition_id is expired/hospice; out of scope for this model"]}
```

### Serving it as an API

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try it. `POST /predict` takes one encounter (JSON) and returns **200** with the response above, or **422** with every error found; `GET /health` returns the status, the model version and the threshold. The threshold is read from `model_config.json` at each request, so a change needs no restart.

### Checking the package

```bash
cd package/DS_handoff_v1.2_final
python verify_handoff.py --data ../../data/raw/diabetic_data.csv   # -> ALL CHECKS PASSED
python run_integration_tests.py                                    # -> ALL INTEGRATION TESTS PASSED (8 / 8)
```

### The joint test with AI Engineering (19 December)

| Test | What it checks | Result |
|:---:|---|:---:|
| T1 | a valid encounter gives the expected risk (10.4 %) and display | ✅ |
| T2 | a missing required field gives a clear error | ✅ |
| T3 | an expired or hospice discharge is refused | ✅ |
| T4 | a wrong type (text for a number) is refused | ✅ |
| T5 | only the required fields: defaults applied, risk 11.0 % | ✅ |
| T6 | a new threshold in `model_config.json` is used without a code change | ✅ |
| T7 | the disclaimer and the decision line are shown next to the risk | ✅ |

<br>

## 🚀 Run it

**🐍 Anaconda and JupyterLab (recommended)**

The conda environment `amdor-readmission` (Python 3.11, conda-forge) is described in [`environment.yml`](environment.yml). Open **Anaconda Prompt**, go to the project folder and create it once:

```bash
git clone https://github.com/koffifidelek59-collab/hospital-readmission-ds.git
cd hospital-readmission-ds
conda env create -f environment.yml
```

Then, at each working session:

```bash
conda activate amdor-readmission
jupyter lab
```

Open `readmission_team_final.ipynb` and choose *Kernel > Restart Kernel and Run All Cells*. A full run takes about one to two minutes on a laptop CPU, and every random step uses `random_state = 42`. Then run the API tests with `pytest -q`.

| Task | Command in Anaconda Prompt |
|---|---|
| Update the environment after a change of `environment.yml` | `conda env update -f environment.yml --prune` |
| Show the installed versions | `conda list -n amdor-readmission` |
| Use the environment from another Jupyter | `python -m ipykernel install --user --name amdor-readmission --display-name "Python (amdor-readmission)"` |
| Remove the environment | `conda env remove -n amdor-readmission` |

**📦 pip**

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS, Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

> [!IMPORTANT]
> The numbers above hold with the versions pinned in `environment.yml`. The model file was written with scikit-learn 1.9.1 and XGBoost 3.2.0; load it with the same versions (`requirements-model.txt`). On Windows, a refit can differ in the third decimal; the delivered model file gives the same answers everywhere.

<br>

## 📚 Data source and limits

- **`data/raw/diabetic_data.csv`**: *Diabetes 130-US Hospitals for Years 1999-2008*, UCI Machine Learning Repository (Clore, Cios, DeShazo and Strack, 2014), [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J), licence CC BY 4.0. De-identified encounters of patients with diabetes, 130 US hospitals, 1999 to 2008. No other data is used.

> [!IMPORTANT]
> **Old data** from US hospitals (1999 to 2008): practice has changed, so a recent local extract is needed before any real use · the model **ranks** encounters, it **does not diagnose** · a **modest** ranking (ROC-AUC 0.669): two readmissions in three are not on the list at 0.16 · **drift** over time and a **recall gap** between women and men must be monitored · **first-time admissions** are the blind spot · the patterns describe **who** comes back, **not why**.

The model helps a care team decide whom to call first. It does not replace clinical judgement, and it must be checked on recent data before any use.

<br>

## 🛠 Tech stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2E8B57?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![JupyterLab](https://img.shields.io/badge/JupyterLab-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Anaconda](https://img.shields.io/badge/Anaconda-44A833?style=flat-square&logo=anaconda&logoColor=white)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=flat-square&logo=latex&logoColor=white)

</div>

<br>

## 📖 Key references

- Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., and Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670. [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670)
- Clore, J., Cios, K., DeShazo, J., and Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5230J](https://doi.org/10.24432/C5230J)
- Chen, T., and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*, 785-794. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- Saito, T., and Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. [doi:10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432)
- Vickers, A. J., and Elkin, E. B. (2006). Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565-574. [doi:10.1177/0272989X06295361](https://doi.org/10.1177/0272989X06295361)
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of FAT\* 2019*, 220-229. [doi:10.1145/3287560.3287596](https://doi.org/10.1145/3287560.3287596)

<br>

## 👥 Team and author

| Who | Part |
|---|---|
| **Ogheneughwe Godwin AKISE** (Data Science track) | the team model: feature step and XGBoost pipeline, final fit, threshold record, API contract |
| **KOUAME Koffi Fidèle** (Data Science track) | data curation and checks, shared split and folds, models 1.0 and 1.1, model-choice rule, independent rebuild, official package, checks, API and tests |
| **AI Engineering track** | integration in the app and the joint test T1 to T7 |

<table>
<tr>
<td>

**KOUAME Koffi Fidèle**<br>
Data Science Intern, AMDOR Analytics (ID AMD-2026-47791) · 28 November to 20 December 2026<br>
MSc Energy and Green Hydrogen (System Analysis), WASCAL IMP-EGH

[![Email](https://img.shields.io/badge/Email-koffifidelek59%40gmail.com-EA4335?style=flat-square&logo=gmail&logoColor=white)](mailto:koffifidelek59@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Koffi%20Fidèle%20Kouame-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/koffi-fidele-kouame/)
[![GitHub](https://img.shields.io/badge/GitHub-koffifidelek59--collab-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/koffifidelek59-collab)

</td>
</tr>
</table>

<div align="center">

<sub>Code and documentation under the [MIT License](LICENSE) · data under the terms of their original source (CC BY 4.0)</sub>

⭐ **If this project is useful to you, consider giving it a star.**

</div>

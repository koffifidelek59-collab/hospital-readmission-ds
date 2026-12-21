<p align="center"><img src="assets/header.png" width="100%" alt="AMDOR Analytics, Intermediate Data Science Internship"></p>

# Final readmission model: package for Koffi and AI Engineering

Model version: **readmission-ds-v1.2-final** (Data Science track decision, 17 Dec 2026).
XGBoost, 38 raw inputs, fitted once in Python 3.11 (scikit-learn 1.9.1, XGBoost 3.2.0). Threshold 0.16, set once on validation (5 : 1 cost rule). Test scored once: ROC-AUC 0.669 (95% CI 0.654 to 0.684), PR-AUC 0.227 (0.204 to 0.254).

1. `pip install -r requirements-inference.txt` (Python 3.11)
2. `python src/predict.py outputs/final/sample_request.json`
   It should return the same result as `outputs/final/sample_response.json` (probability 0.1044).
3. Contract: `docs/API_CONTRACT.md`. Integration tests T1 to T7: `docs/HANDOFFS.md` section 4.
4. Independent check of the numbers: add `data/diabetic_data.csv`, then run `python scripts/final_fit.py --reproduce`. It checks the model file is unchanged and refits into `outputs/final/reproduce_check/`; it prints "Reproduced: identical test numbers" (Linux) or "Reproduced within tolerance" (for example on Windows).

Learning prototype only. Not a clinical tool.

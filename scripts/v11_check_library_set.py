"""Refit model 1.1 in the CURRENT environment and compare it with the saved results (library-set check).

    python scripts/v11_check_library_set.py

Why: the joint review asked for one set of library versions for the service. A model saved with one set is not
guaranteed to load or to give the same scores with another. This script refits version 1.1 exactly as the notebook
does (same training patients, same settings, seed 42), scores the test patients, and compares the probabilities and the
test metrics with results/v11/ (computed with requirements-model.txt). Nothing in results/ is overwritten.
"""
# ===============================================================
# @title 1. Libraries, versions, project modules
# ===============================================================
import json
import sys
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import readmission as R            # noqa: E402  v1.0 curation and split (unchanged)
import readmission_v11 as M        # noqa: E402  v1.1 feature step and pipeline
print("python", sys.version.split()[0], "|", ", ".join(f"{p} {version(p)}" for p in
      ["scikit-learn", "xgboost", "pandas", "numpy", "joblib", "scipy"]))

# ===============================================================
# @title 2. Same data, same split, same settings as the notebook
# ===============================================================
summ = json.loads((ROOT / "results/v11/v11_summary.json").read_text())
raw = R.read_raw(ROOT / "data/raw/diabetic_data.csv")
cur = R.curate(raw, R.read_code_tables(ROOT / "data/reference/IDS_mapping.csv"))
mf = R.model_frame(cur).merge(pd.read_csv(ROOT / "results/split_assignment.csv"), on="patient_nbr")
tr, te = mf[mf.split == "train"], mf[mf.split == "test"]
model = M.make_pipeline(XGBClassifier(**summ["xgboost_settings"])).fit(
    raw.loc[tr["row_id"], M.RAW_FIELDS].reset_index(drop=True), tr[R.TARGET].to_numpy())

# ===============================================================
# @title 3. Compare with the saved results (probabilities and metrics)
# ===============================================================
p = model.predict_proba(raw.loc[te["row_id"], M.RAW_FIELDS].reset_index(drop=True))[:, 1]
y = te[R.TARGET].to_numpy()
ref = pd.read_csv(ROOT / "results/v11/test_predictions_v11.csv")
assert (ref["row_id"].to_numpy() == te["row_id"].to_numpy()).all()
thr = summ["threshold"]
diff = np.abs(p - ref["probability"].to_numpy())
rows = {"ROC-AUC": (roc_auc_score(y, p), summ["test"]["roc"]), "PR-AUC": (average_precision_score(y, p), summ["test"]["pr"]),
        "flagged": ((p >= thr).mean(), summ["test"]["flagged"]),
        "recall": (((p >= thr) & (y == 1)).sum() / y.sum(), summ["test"]["recall"])}
print(pd.DataFrame(rows, index=["this environment", "saved (requirements-model.txt)"]).T.round(4).to_string())
print(f"largest difference in probability: {diff.max():.2e}; decisions changed at {thr}: "
      f"{int(((p >= thr) != (ref['probability'].to_numpy() >= thr)).sum())} of {len(p):,}")

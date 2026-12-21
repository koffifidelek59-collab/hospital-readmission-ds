"""Score a CSV of discharges written like diabetic_data.csv with the final model 1.1.

    python scripts/v11_score_file.py INPUT.csv OUTPUT.csv

Every row is checked first (missing fields, values not allowed). Rows ending in death or hospice care
(discharge_disposition_id 11, 13, 14, 19, 20, 21) get no score: a readmission is not possible after them.
The output keeps the input columns and adds probability_30_day, flag (1 = call first) and model_version.
"""
# ===============================================================
# @title 1. Libraries, the v1.1 module and the saved model
# ===============================================================
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                     # project folder
sys.path.insert(0, str(ROOT))
import readmission_v11 as M                                     # noqa: E402  needed to load the pipeline
model = joblib.load(ROOT / "models" / "readmission_v11.joblib")
THR = json.loads((ROOT / "models" / "model_metadata_v11.json").read_text())["threshold"]   # 0.155

# ===============================================================
# @title 2. Read, split in-scope and out-of-scope rows, check
# ===============================================================
# Why: the whole file is read as text, like the raw file; out-of-scope rows are kept in the output, without a score.
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
raw = pd.read_csv(src, dtype=str, keep_default_na=False)
out_of_scope = pd.to_numeric(raw["discharge_disposition_id"], errors="coerce").isin(M.EXCLUDED_DISCHARGE)
problems = M.check_raw(raw.loc[~out_of_scope])
if problems:
    sys.exit("Input problems, nothing scored:\n  " + "\n  ".join(problems))

# ===============================================================
# @title 3. Score and write
# ===============================================================
raw["probability_30_day"] = np.nan
raw.loc[~out_of_scope, "probability_30_day"] = model.predict_proba(raw.loc[~out_of_scope, M.RAW_FIELDS])[:, 1]
raw["flag"] = np.where(out_of_scope, "", (raw["probability_30_day"] >= THR).astype(int).astype(str))
raw["model_version"] = M.VERSION
raw.to_csv(dst, index=False)
print(f"{(~out_of_scope).sum():,} rows scored, {out_of_scope.sum():,} out of scope; "
      f"{(raw['flag'] == '1').sum():,} flagged at the threshold {THR}; written {dst}")

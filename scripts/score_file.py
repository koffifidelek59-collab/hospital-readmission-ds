"""Score a file of encounters written like diabetic_data.csv (same columns; readmitted and patient_nbr may be absent).

    python scripts/score_file.py --input data/raw/diabetic_data.csv --output results/scores.csv

Writes one row per scorable encounter with the probability, the flag at the model threshold and the patient number
(when present). Encounters ending in death or hospice are skipped, as in training.
"""
import argparse, json, sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import readmission as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
raw = pd.read_csv(a.input, dtype=str, keep_default_na=False)
for col, filler in {"patient_nbr": "0", "readmitted": "NO"}.items():   # not needed for scoring
    if col not in raw:
        raw[col] = filler
model = joblib.load(ROOT / "models" / "readmission_xgb.joblib")
meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
frame = R.model_frame(R.curate(raw, R.read_code_tables(ROOT / "data" / "reference" / "IDS_mapping.csv")))
frame["probability"] = model.predict_proba(frame[R.FEATURES])[:, 1].round(4)
frame["flag"] = (frame["probability"] >= meta["threshold"]).astype(int)
frame[["row_id", R.GROUP, "probability", "flag"]].to_csv(a.output, index=False)
print(f"{len(frame):,} encounters scored; {frame['flag'].mean():.1%} flagged at threshold {meta['threshold']}; written {a.output}")

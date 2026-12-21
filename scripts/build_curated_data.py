"""Rebuild the curated data from the raw file with one command (brief, Data Engineering output 'reproducible pipeline').

    python scripts/build_curated_data.py

Reads data/raw/diabetic_data.csv and data/reference/IDS_mapping.csv, applies readmission.curate(), runs the validation
checks (stops if one fails), and writes:
    data/curated/readmission_curated_v1.0.csv   all encounters, cleaned and derived fields (analytics)
    data/curated/readmission_model_v1.0.csv     encounters after which a readmission is possible, model inputs, target
    results/data_quality_report.csv             the validation checks with PASS / FAIL
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import readmission as R  # noqa: E402

raw = R.read_raw(ROOT / "data" / "raw" / "diabetic_data.csv")
codes = R.read_code_tables(ROOT / "data" / "reference" / "IDS_mapping.csv")
df = R.curate(raw, codes)
checks = R.validate(df)
(ROOT / "results").mkdir(exist_ok=True)
checks.to_csv(ROOT / "results" / "data_quality_report.csv", index=False)
print(checks.to_string(index=False))
if not (checks["result"] == "PASS").all():
    sys.exit("At least one validation check failed: nothing written.")
out = ROOT / "data" / "curated"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / f"readmission_curated_v{R.VERSION}.csv", index=False)
model = R.model_frame(df)
model.to_csv(out / f"readmission_model_v{R.VERSION}.csv", index=False)
print(f"\ncurated v{R.VERSION}: {len(df):,} encounters; modelling data: {len(model):,} encounters "
      f"({len(df) - len(model):,} ending in death or hospice removed)")

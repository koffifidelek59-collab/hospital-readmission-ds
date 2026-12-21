"""Final fit of the DS track's chosen model (team decision, 17 Dec 2026).

Rules agreed with the Data Science track:
  1. every choice is made by grouped cross-validation on the training patients (shared folds);
  2. validation is used once, for the threshold (minimum cost at 5 : 1, missed : extra call);
  3. test is used once, at the end.

Run in the Python 3.11 library set that AI Engineering uses:
    python scripts/final_fit.py
The script writes the threshold to outputs/final/threshold_record.json BEFORE any test patient is loaded.
A second run is refused unless --reproduce is given. --reproduce never touches the delivered files: it checks the
saved model's checksum, refits into outputs/final/reproduce_check/ and compares the threshold exactly and the test
metrics within a tolerance (0.002 for ROC-AUC and PR-AUC, 0.005 for threshold metrics), because refits on other
operating systems can differ in the fourth decimal (floating point). Suggested by Koffi, 17 Dec 2026.
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import readmit_features as rf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reproduce", action="store_true", help="re-run after the test was scored; numbers must match")
args = ap.parse_args()

SEED, COST_FN, COST_FP = 42, 5, 1
VERSION = "readmission-ds-v1.2-final"
GRID = np.round(np.arange(0.02, 0.6001, 0.005), 3)          # threshold grid, fixed in advance
FINAL = ROOT / "outputs/final"; MDIR = FINAL / "model"; FIG = ROOT / "outputs/figures"
LOCK = FINAL / "test_scored.json"
TOL = {"roc_auc": 0.002, "pr_auc": 0.002, "recall": 0.005, "precision": 0.005, "f1": 0.005, "flag_rate": 0.005}
# In --reproduce mode every file is written to its own folder, so the delivered model and results are never overwritten
OUT_DIR = FINAL / "reproduce_check" if args.reproduce else FINAL
OUT_MDIR = OUT_DIR / "model" if args.reproduce else MDIR
OUT_FIG = OUT_DIR if args.reproduce else FIG
for d in (FINAL, MDIR, FIG, OUT_DIR, OUT_MDIR):
    d.mkdir(parents=True, exist_ok=True)
if args.reproduce:
    recorded = json.loads((FINAL / "final_metrics.json").read_text())
    saved_sha = hashlib.sha256((MDIR / "readmission_pipeline.joblib").read_bytes()).hexdigest()
    assert saved_sha == recorded["model_sha256"], "The delivered model file has changed since the final fit"
    print("Check A: the delivered model file is unchanged (checksum matches the record).")
if LOCK.exists() and not args.reproduce:
    sys.exit("The test set has already been scored once (outputs/final/test_scored.json). Use --reproduce to re-run and check.")

# ---------------------------------------------------------------- data and shared split
raw = pd.read_csv(ROOT / "data/diabetic_data.csv", keep_default_na=False, low_memory=False)
raw["target"] = (raw["readmitted"] == "<30").astype(int)
df = raw[~raw["discharge_disposition_id"].isin(rf.EXCLUDED_DISCHARGE_IDS)].reset_index(drop=True)
df = df.merge(pd.read_csv(ROOT / "data/split_assignment.csv"), on="patient_nbr", how="left", validate="many_to_one")
assert len(df) == 99_343 and df["split"].notna().all()
tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "validation"].reset_index(drop=True)
assert (len(tr), len(va)) == (69_538, 14_899)
assert not set(tr.patient_nbr) & set(va.patient_nbr)
X_COLS = rf.FINAL_INPUTS
assert not {"race", "gender", "patient_nbr", "readmitted", "target", "payer_code", "weight"} & set(X_COLS)
assert len(X_COLS) == 38  # 41 raw inputs minus max_glu_serum, diabetesMed, change (n_meds_changed is engineered)


def make_pipeline():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), rf.FINAL_NUM_OUT),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), rf.FINAL_CAT_OUT),
    ])
    model = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", n_jobs=-1, random_state=SEED, eval_metric="logloss")
    return Pipeline([("features", FunctionTransformer(rf.build_features)), ("pre", pre), ("model", model)])


def metrics(y, p, th):
    pr = (p >= th).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "recall": recall_score(y, pr),
            "precision": precision_score(y, pr, zero_division=0), "f1": f1_score(y, pr), "flag_rate": pr.mean()}


# ---------------------------------------------------------------- 1. record: CV on the shared folds (this library set)
folds = pd.read_csv(ROOT / "data/training_folds.csv")[["patient_nbr", "fold"]]
trf = tr.merge(folds, on="patient_nbr", how="left", validate="many_to_one")
assert trf["fold"].notna().all()
cv = []
for k in range(1, 6):
    a, b = (trf.fold != k).values, (trf.fold == k).values
    p = make_pipeline().fit(trf.loc[a, X_COLS], trf.target[a]).predict_proba(trf.loc[b, X_COLS])[:, 1]
    cv.append({"fold": k, "roc_auc": roc_auc_score(trf.target[b], p), "pr_auc": average_precision_score(trf.target[b], p)})
cv = pd.DataFrame(cv); cv.to_csv(OUT_DIR / "cv_shared_folds_final_env.csv", index=False)
print(f"CV on shared folds (this library set): PR-AUC {cv.pr_auc.mean():.4f}, ROC-AUC {cv.roc_auc.mean():.4f}")

# ---------------------------------------------------------------- 2. fit once on all training patients
model = make_pipeline().fit(tr[X_COLS], tr.target)
joblib.dump(model, OUT_MDIR / "readmission_pipeline.joblib")
model_sha = hashlib.sha256((OUT_MDIR / "readmission_pipeline.joblib").read_bytes()).hexdigest()

# ---------------------------------------------------------------- 3. threshold once, on validation
p_va = model.predict_proba(va[X_COLS])[:, 1]; y_va = va.target.values
rows = []
for t in GRID:
    tn, fp, fn, tp = confusion_matrix(y_va, (p_va >= t).astype(int), labels=[0, 1]).ravel()
    rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "cost_5to1": COST_FN * fn + COST_FP * fp,
                 "flag_rate": (p_va >= t).mean(), "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1)})
tt = pd.DataFrame(rows); tt.to_csv(OUT_DIR / "threshold_table_validation.csv", index=False)
THRESHOLD = float(tt.loc[tt["cost_5to1"].idxmin(), "threshold"])
val_m = {k: round(float(v), 4) for k, v in metrics(y_va, p_va, THRESHOLD).items()}
record = {"version": VERSION, "threshold": THRESHOLD, "rule": "minimum cost at 5 : 1 (missed : extra call) on validation; "
          "grid 0.020 to 0.600 step 0.005; flag rate reported, not targeted", "validation_at_threshold": val_m,
          "model_sha256": model_sha, "test_loaded": False}
rec_path = FINAL / "threshold_record.json"
if args.reproduce:
    old = json.loads(rec_path.read_text())
    assert old["threshold"] == THRESHOLD, f"Threshold differs: recorded {old['threshold']}, refit {THRESHOLD}"
    print("Refit: same threshold", THRESHOLD, "| byte-identical model:", old["model_sha256"] == model_sha)
else:
    rec_path.write_text(json.dumps(record, indent=2))
print("Threshold fixed on validation:", THRESHOLD, val_m)

# ---------------------------------------------------------------- 4. test, once
te = df[df["split"] == "test"].reset_index(drop=True)
assert len(te) == 14_906 and not set(te.patient_nbr) & (set(tr.patient_nbr) | set(va.patient_nbr))
p_te = model.predict_proba(te[X_COLS])[:, 1]; y_te = te.target.values
test_m = metrics(y_te, p_te, THRESHOLD)
rng = np.random.default_rng(SEED)
byp = pd.Series(te.patient_nbr).groupby(te.patient_nbr.values).indices; up = np.array(list(byp))
boot = pd.DataFrame([metrics(y_te[i], p_te[i], THRESHOLD) for i in
                     (np.concatenate([byp[u] for u in rng.choice(up, len(up))]) for _ in range(1000))])
ci = pd.DataFrame({"estimate": pd.Series(test_m), "ci_low": boot.quantile(0.025), "ci_high": boot.quantile(0.975)})
ci.index.name = "metric"; ci.round(4).to_csv(OUT_DIR / "test_confidence_intervals.csv")
pred = (p_te >= THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()

# calibration, time thirds, fairness, blind spot (reporting only)
q = pd.qcut(p_te, 10, labels=False, duplicates="drop")
cal = pd.DataFrame({"p": p_te, "y": y_te, "q": q}).groupby("q").mean()
te["p"], te["pred"] = p_te, pred
te["third"] = pd.qcut(te.patient_nbr.rank(method="first"), 3, labels=["early", "middle", "late"])
thirds = te.groupby("third", observed=True).apply(lambda g: pd.Series({
    "encounters": len(g), "roc_auc": roc_auc_score(g.target, g.p), "pr_auc": average_precision_score(g.target, g.p),
    "recall": recall_score(g.target, g.pred)}))
thirds.round(4).to_csv(OUT_DIR / "test_time_thirds.csv")
te["age_group"] = pd.cut(te["age"].map(rf.age_to_years), [0, 50, 70, 100], labels=["<50", "50-69", "70+"], right=False)
te["race_group"] = te["race"].replace({"?": "Missing"})
fr = []
for col in ["gender", "race_group", "age_group"]:
    for lvl, g in te.groupby(col, observed=True):
        pos = int(g.target.sum())
        fr.append({"attribute": col.replace("_group", ""), "group": lvl, "encounters": len(g), "positives": pos,
                   "flag_rate": g.pred.mean(), "recall": recall_score(g.target, g.pred) if pos else np.nan,
                   "precision": precision_score(g.target, g.pred, zero_division=0), "reliable": pos >= 100})
pd.DataFrame(fr).round(4).to_csv(OUT_DIR / "test_fairness.csv", index=False)
missed = te[(te.target == 1) & (te.pred == 0)]; caught = te[(te.target == 1) & (te.pred == 1)]

env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
       "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}
out = {"version": VERSION, "model": "XGBoost (400 trees, depth 5, lr 0.05), 38 raw inputs (team: the 37-input version, 41 minus 4)",
       "inputs": X_COLS, "dropped_inputs": rf.FINAL_DROPPED_RAW + rf.FINAL_DROPPED_ENGINEERED,
       "environment": env, "threshold": THRESHOLD, "threshold_rule": record["rule"],
       "cv_shared_folds_this_env": {"pr_auc": round(float(cv.pr_auc.mean()), 4), "roc_auc": round(float(cv.roc_auc.mean()), 4),
                                    "pr_auc_per_fold": [round(float(x), 4) for x in cv.pr_auc]},
       "validation_at_threshold": val_m,
       "test": {k: round(float(v), 4) for k, v in test_m.items()},
       "test_ci95": {m: [round(float(ci.loc[m, "ci_low"]), 4), round(float(ci.loc[m, "ci_high"]), 4)] for m in ci.index},
       "test_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
       "test_cost_units_5to1": {"model": int(COST_FN * fn + COST_FP * fp), "flag_nobody": int(COST_FN * (tp + fn)),
                                "flag_everyone": int(COST_FP * (tn + fp))},
       "test_calibration": {"mean_predicted": round(float(p_te.mean()), 4), "observed": round(float(y_te.mean()), 4),
                            "max_decile_gap": round(float((cal.p - cal.y).abs().max()), 4)},
       "test_time_thirds_roc_auc": {k: round(float(v), 4) for k, v in thirds.roc_auc.items()},
       "test_missed_with_no_prior_inpatient": round(float((missed.number_inpatient == 0).mean()), 4),
       "test_caught_with_no_prior_inpatient": round(float((caught.number_inpatient == 0).mean()), 4),
       "rows": {"train": len(tr), "validation": len(va), "test": len(te)}, "model_sha256": model_sha}
if args.reproduce:
    diffs = {m: round(abs(out["test"][m] - recorded["test"][m]), 4) for m in TOL}
    report = {"delivered_model_unchanged": True, "threshold_identical": True,
              "refit_byte_identical": recorded["model_sha256"] == model_sha, "abs_differences": diffs, "tolerance": TOL,
              "within_tolerance": all(diffs[m] <= TOL[m] for m in TOL), "environment": out["environment"]}
    (OUT_DIR / "reproduce_report.json").write_text(json.dumps(report, indent=2))
    print("Test metric differences:", diffs)
    assert report["within_tolerance"], "Reproduction is outside the tolerance"
    print("Reproduced: identical test numbers." if diffs == {m: 0.0 for m in TOL} and report["refit_byte_identical"]
          else "Reproduced within tolerance (floating-point differences only).")
else:
    (FINAL / "final_metrics.json").write_text(json.dumps(out, indent=2))
    LOCK.write_text(json.dumps({"scored_once": True, "version": VERSION, "model_sha256": model_sha}, indent=2))

# model config for the API helper
allowed = {c: sorted(tr[c].astype(str).unique().tolist()) for c in
           ["age", "admission_type_id", "discharge_disposition_id", "admission_source_id", "A1Cresult"] + rf.MED_COLS}
ranges = {c: [0, int(df[c].max() * 2)] for c in rf.RAW_NUMERIC}; ranges["time_in_hospital"] = [1, 14]
config = {"model_version": VERSION, "model": out["model"], "threshold": THRESHOLD, "threshold_rule": record["rule"],
          "inputs": X_COLS, "excluded_fields": {**rf.EXCLUDED_FIELDS, **{c: "removed by grouped CV on train (team decision)" for c in rf.FINAL_DROPPED_RAW}},
          "excluded_discharge_ids": rf.EXCLUDED_DISCHARGE_IDS, "allowed_values": allowed, "numeric_ranges": ranges,
          "seed": SEED, "environment": env, "split": "team split_assignment.csv; fitted on train only"}
(OUT_MDIR / "model_config.json").write_text(json.dumps(config, indent=2))
optional = set(rf.MED_COLS + ["A1Cresult", "medical_specialty", "diag_2", "diag_3"])
schema = {"title": "ReadmissionRequest", "type": "object", "required": [f for f in X_COLS if f not in optional],
          "properties": {**{f: {"type": "number", "minimum": ranges[f][0], "maximum": ranges[f][1]} for f in rf.RAW_NUMERIC},
                         **{f: ({"type": "integer", "enum": sorted(int(v) for v in allowed[f])} if f.endswith("_id")
                                else {"type": "string", "enum": allowed[f]}) for f in allowed},
                         **{f: {"type": "string", "description": "ICD-9 or specialty code; '?' if unknown"}
                            for f in ["medical_specialty", "diag_1", "diag_2", "diag_3"]}}}
(OUT_DIR / "input_schema.json").write_text(json.dumps(schema, indent=2))
sample = {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in va.loc[0, X_COLS].to_dict().items()}
(OUT_DIR / "sample_request.json").write_text(json.dumps(sample, indent=2))
(OUT_DIR / "sample_expected_probability.json").write_text(json.dumps({"probability_readmit_30d": round(float(p_va[0]), 4)}))

# figure: final test evaluation (AMDOR colours, no grid)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve
GREEN, ORANGE, DARK, GREY = "#63A537", "#D9730F", "#455F51", "#A6A6A6"
plt.rcParams.update({"axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
cm = np.array([[tn, fp], [fn, tp]]); ax[0].imshow([[0, 0.3], [1, 0.6]], cmap="Greys", vmin=0, vmax=3)
lab = [["True negative", "False positive\n(extra call)"], ["False negative\n(missed)", "True positive\n(caught)"]]
for i in range(2):
    for j in range(2):
        ax[0].text(j, i, f"{lab[i][j]}\n{cm[i, j]:,}", ha="center", va="center", fontsize=8,
                   color=ORANGE if (i, j) == (1, 0) else "black", fontweight="bold" if i == 1 else "normal")
ax[0].set_xticks([0, 1], ["Pred not <30", "Pred <30"]); ax[0].set_yticks([0, 1], ["Actual not <30", "Actual <30"])
ax[0].set_title(f"Final model, test (th={THRESHOLD})", fontweight="bold")
fpr, tpr, _ = roc_curve(y_te, p_te); prc, rcl, _ = precision_recall_curve(y_te, p_te)
ax[1].plot(fpr, tpr, color=ORANGE, label=f"ROC-AUC {test_m['roc_auc']:.3f}"); ax[1].plot([0, 1], [0, 1], color=GREY, lw=0.8)
ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("Recall"); ax[1].legend(frameon=False); ax[1].set_title("ROC (test)", fontweight="bold")
ax[2].plot(rcl, prc, color=ORANGE, label=f"PR-AUC {test_m['pr_auc']:.3f}"); ax[2].axhline(y_te.mean(), color=GREY, lw=0.8)
ax[2].set_xlabel("Recall"); ax[2].set_ylabel("Precision"); ax[2].legend(frameon=False); ax[2].set_title("Precision-recall (test)", fontweight="bold")
plt.tight_layout(); plt.savefig(OUT_FIG / "09_final_test_evaluation.png", dpi=150, bbox_inches="tight")
print(json.dumps({"test": out["test"], "ci": out["test_ci95"], "confusion": out["test_confusion"]}, indent=1))

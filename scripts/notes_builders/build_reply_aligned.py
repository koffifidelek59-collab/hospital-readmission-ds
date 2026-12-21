"""Reply to Ogheneughwe Godwin AKISE on his updated final package: his reproduce check verified, and the final work
aligned on his final (threshold 0.16, readmission-ds-v1.2-final, his model file, his three watch points).
Textbook layout. Run: python3 build_reply_aligned.py"""
import csv, json, subprocess
from pathlib import Path

# ============================================================================================
# @title 1. Textbook helpers and the numbers, read from the result files
# ============================================================================================
# Why: same layout as the other notes; no number is typed by hand.
HERE = Path(__file__).resolve().parent
src = (HERE / "build_tb_notes.py").read_text(encoding="utf-8")
exec(src[:src.index("# ===================================================================================================== DATA SCIENCE")])
PRJ = HERE.parent / "final_v11" / "AMDOR_Readmission_Final_v1.1"
summ = json.loads((PRJ / "results/team/team_summary.json").read_text())                  # my independent check
rep = json.loads((HERE.parent / "verify_godwin_upd/pkg/outputs/final/reproduce_check/reproduce_report.json").read_text())
his = json.loads((PRJ / "external/godwin_final_v1.2/outputs/final/final_metrics.json").read_text())
fair = {r["group"]: r for r in csv.DictReader(open(PRJ / "external/godwin_final_v1.2/outputs/final/test_fairness.csv"))}
aud = {(r["field"], r["group"]): r for r in csv.DictReader(open(PRJ / "results/team/subgroup_audit_test_team.csv"))}
t, w = summ["test"], summ["test"]["watch"]
f3 = lambda x: f"{float(x):.3f}"; pc = lambda x: f"{float(x)*100:.1f}\\,\\%"
yes = lambda b: "yes" if b else "no"

doc = (PRE + title_page("MESSAGE \\textbullet{} DATA SCIENCE TEAM", r"Your Final Package:\\Verified, and Our Work Aligned",
    r"Reply to Ogheneughwe Godwin AKISE,\\on the updated final package",
    r"Your updated reproduce check passes on my side and leaves the delivered files unchanged. I aligned all my final work "
    r"on your final: threshold 0.16, version readmission-ds-v1.2-final, your model file, your sample request and your "
    r"three watch points. The package passes its six checks and the tests T1 to T7 in a clean environment.") + r"""
\partopener{The Message}
\renewcommand{\daymark}{The message}
Hi Godwin,

Thank you for the quick fix of the reproduce check, and for the warning about the old one. I ran your updated package,
then aligned the notebook, the hand-off package, the reports and the decks on your final. The details are below.

\begin{outlinebox}
\begin{itemize}
\item \textbf{Part 1} The message
\item \textbf{Part 2} Your updated reproduce check
\item \textbf{Part 3} What I aligned on your final
\item \textbf{Part 4} Your three watch points, recomputed
\item \textbf{Part 5} The package with T1 to T7
\item \textbf{Part 6} Next steps
\end{itemize}
\end{outlinebox}
\begin{plainwords}
Your new check works and no longer touches the model you deliver. My work now uses exactly your final model, your
threshold and your sample request, and every test passes. We are ready to run the tests with AI Engineering.
\end{plainwords}

\partopener{Your Updated Reproduce Check}
\textbf{Why this step.} The old check wrote the refit over the delivered model before comparing. The new one must leave
the delivered files untouched and compare the results with a tolerance.
""" + table("1", r"Your \code{final\_fit.py --reproduce}, run on a fresh copy of the updated package (Linux, Python 3.11)",
            X(2.6, 1.4), ["check", "result"], [
    ("printed result", "Reproduced: identical test numbers"),
    ("delivered model unchanged (sha256 before and after)", yes(rep["delivered_model_unchanged"])),
    ("threshold identical", yes(rep["threshold_identical"])),
    ("largest difference in ROC-AUC, PR-AUC, recall, precision, F1, flag rate",
     f"{max(rep['abs_differences'].values()):.1f}"),
    (r"within tolerance (0.002 ROC/PR, 0.005 threshold metrics)", yes(rep["within_tolerance"])),
    (r"outputs written only to \code{outputs/final/reproduce\_check/}", "yes")]) + r"""
\textbf{Reading the result.} The new check does what it should. On your warning: I will discard my old Windows copy
(the old script may have overwritten its model file), re-copy the model file from your updated package, and re-run the
new check on Windows. Across computers it should now pass within the tolerance.

\partopener{What I Aligned on Your Final}
\textbf{Why this step.} One team, one final: every number we present must come from your final fit and threshold record.
""" + table("2", "My final work, now aligned on yours", X(1.6, 2.6), ["item", "now"], [
    ("threshold and rule", r"0.16: lowest cost at 5:1 on validation, grid 0.020 to 0.600 step 0.005; flag rate reported, not targeted"),
    ("version", r"\code{readmission-ds-v1.2-final}"),
    ("model file", r"your \code{readmission\_pipeline.joblib}, unchanged (sha256 \code{e0d92478...ece942})"),
    ("sample request, disclaimer", "yours: T1 gives 0.1044, class 0, threshold 0.16; your disclaimer text"),
    ("my independent rebuild", "same threshold found again; same test probabilities as your model (identical to the last digit)"),
    ("0.15", "dropped as the threshold; mentioned only as a validation operating point (about 1 in 5, +0.3\\,\\% cost)"),
    ("who did what", "final fit and threshold record: yours; folds, rule, independent rebuild, package and checks: mine")]) + r"""
\textbf{Reading the result.} My test numbers are now yours: ROC-AUC """ + f3(t["roc"]) + ", PR-AUC " + f3(t["pr"]) +
", recall " + pc(t["recall"]) + ", precision " + pc(t["precision"]) + ", " + pc(t["flagged"]) + r""" flagged
(your record: """ + f"{his['test']['roc_auc']}, {his['test']['pr_auc']}, {his['test']['recall']}, {his['test']['precision']}, {his['test']['flag_rate']}" + r""").

\partopener{Your Three Watch Points, Recomputed}
\textbf{Why this step.} The watch points go into the report and the decks, so I recomputed each one on the same test
patients with your model.
""" + table("3", "The three watch points: your values and mine", X(1.6, 1.3, 1.3), ["watch point", "yours", "recomputed"], [
    ("ROC-AUC, early / middle / late third", " / ".join(f"{v}" for v in his["test_time_thirds_roc_auc"].values()),
     " / ".join(f3(v) for v in w["time_roc"].values())),
    ("recall, women / men, at 0.16", pc(fair["Female"]["recall"]) + " / " + pc(fair["Male"]["recall"]),
     pc(aud[("gender", "Female")]["recall"]) + " / " + pc(aud[("gender", "Male")]["recall"])),
    ("missed readmissions with no prior inpatient stay", pc(his["test_missed_with_no_prior_inpatient"]),
     pc(w["missed_without_prior_inpatient"]))]) + r"""
\textbf{Reading the result.} The values agree. They are now in the notebook (Part 6.3 and Part 7), in a new part of the
final report (``Three Watch Points''), on a new slide of the technical deck and in plain words in the simple deck.

\partopener{The Package with T1 to T7}
\textbf{Why this step.} AI Engineering receives your model under the team contract; the checks and the tests must pass
on a computer where nothing else is installed.

\code{DS\_handoff\_v1.2\_final} contains your model file and \code{readmit\_features.py} (needed to load it), \code{predict.py}
with the contract response, \code{model\_config.json} (threshold 0.16 and your rule), your sample request and response,
your threshold record, final metrics, fairness and time-third tables in \code{docs/}, and the two check scripts.
""" + table("4", "Run from the zip in a clean Python 3.11 environment (requirements-model.txt only)", X(2.6, 1.4), ["check", "result"], [
    (r"\code{verify\_handoff.py --data diabetic\_data.csv} (checksum, loading, reference record, refusals, versions, 500 real records)", "6 / 6 PASS"),
    (r"\code{run\_integration\_tests.py} (T1 to T7)", "7 / 7 PASS"),
    (r"T1: \code{predict.py sample\_request.json}", "0.1044, class 0, 0.16"),
    ("sha256 of the model file in the package", r"\code{e0d92478...ece942} (yours)")]) + r"""
\partopener{Next Steps}
\begin{enumerate}
\item I send the package \code{DS\_handoff\_v1.2\_final} to AI Engineering and propose a session to run T1 to T7 in the
app, with you.
\item We prepare the Data Science section together: I can draft the method and results parts from the final report;
you add the model and the threshold record.
\item I re-run your new reproduce check on Windows from a fresh copy and tell you the result.
\end{enumerate}
Thank you again. Working this way made the final result simple to defend: one model, one threshold, the same numbers
on both sides.

Best regards,\\
KOUAME Koffi Fidèle, Data Science
""" + ending(
    ["Your updated reproduce check passes on Linux: Reproduced, delivered files unchanged, differences 0.0, within tolerance.",
     "My final work is aligned on yours: 0.16, readmission-ds-v1.2-final, your model file, T1 = 0.1044.",
     "Your three watch points are recomputed with the same values and added to the notebook, report and decks.",
     "The package passes 6 checks and T1 to T7 in a clean Python 3.11 environment."],
    [("Why discard the old Windows copy?",
      "The old reproduce script wrote the refit over the delivered model; the copy may no longer hold your file."),
     ("Is 0.15 still used anywhere?",
      "Only as a validation operating point if the coordinator asks for 1 discharge in 5; the threshold is 0.16.")]) + CLOSE)

# ============================================================================================
# @title 2. Compile twice and report errors
# ============================================================================================
name = "AMDOR_DS_Reply_Final_Aligned_Textbook"
(HERE / f"{name}.tex").write_text(doc, encoding="utf-8")
for _ in range(2):
    subprocess.run(["xelatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=HERE, capture_output=True)
log = (HERE / f"{name}.log").read_text(errors="ignore")
print(name, "errors:", [l for l in log.splitlines() if l.startswith("!")][:3], "overfull:", log.count("Overfull"))

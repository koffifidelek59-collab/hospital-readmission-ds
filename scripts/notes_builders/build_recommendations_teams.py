"""Final recommendations of the Data Science track to the other groups (AI Engineering, Data Analytics, Data
Engineering) and to the coordinator, for the team model readmission-ds-v1.2-final. Textbook layout.
Run: python3 build_recommendations_teams.py"""
import csv, json, subprocess
from pathlib import Path

# ============================================================================================
# @title 1. Textbook helpers and every number, read from the result files
# ============================================================================================
# Why: one source of truth; the same numbers as the final report and the package.
HERE = Path(__file__).resolve().parent
src = (HERE / "build_tb_notes.py").read_text(encoding="utf-8")
exec(src[:src.index("# ===================================================================================================== DATA SCIENCE")])
PRJ = HERE.parent / "final_v11" / "AMDOR_Readmission_Final_v1.1"
summ = json.loads((PRJ / "results/team/team_summary.json").read_text())
cfg = json.loads((PRJ / "package/DS_handoff_v1.2_final/model_config.json").read_text())
aud = list(csv.DictReader(open(PRJ / "results/team/subgroup_audit_test_team.csv")))
t, val, w = summ["test"], summ["validation"], summ["test"]["watch"]
wa = val["workload_alternative"]
f3 = lambda x: f"{float(x):.3f}"; pc = lambda x: f"{float(x)*100:.1f}\\,\\%"
pos = round(1000 * t["observed_rate"]); flg = round(1000 * t["flagged"]); found = round(pos * t["recall"])
rnd = round(flg * t["observed_rate"])
lab = lambda r: ("age " if r["field"] == "age_group" else "") + r["group"]
c = lambda s: r"\code{" + s.replace("_", r"\_") + "}"

doc = (PRE + title_page("RECOMMENDATIONS \\textbullet{} DATA SCIENCE TRACK", r"The Final Readmission Model:\\What Each Group Needs",
    r"Recommendations of the Data Science track to AI Engineering,\\Data Analytics, Data Engineering and the coordinator",
    r"The team model \texttt{readmission-ds-v1.2-final} is final, tested once and packaged. This note tells each group what it "
    r"receives, how to check it, what we recommend and what we need back. Learning and research prototype, not a clinical tool.") + r"""
\partopener{The Final Model in One Page}
\renewcommand{\daymark}{The final model}
The Data Science track (KOUAME Koffi Fidèle and Ogheneughwe Godwin AKISE) compared two models on the same five training
folds with a rule fixed in advance, kept the better one, recorded the threshold on the validation patients before any
test patient was loaded, and scored the test patients once. Godwin made the final fit; Koffi rebuilt it independently
(identical probabilities) and packaged it.

\begin{outlinebox}
\begin{itemize}
\item \textbf{Part 1} The final model in one page
\item \textbf{Part 2} AI Engineering: serve the model
\item \textbf{Part 3} Data Analytics: report and monitor
\item \textbf{Part 4} Data Engineering: keep the inputs
\item \textbf{Part 5} The coordinator: the decision and its limits
\item \textbf{Part 6} What we need back, and when
\end{itemize}
\end{outlinebox}
""" + table("1", "The final model at a glance (test patients, used once)", X(1.6, 2.6), ["item", "value"], [
    ("model", r"\texttt{readmission-ds-v1.2-final}: XGBoost on 38 raw fields (37 inputs), seed 42"),
    ("threshold", f"{cfg['threshold']}" + r": lowest cost at 5:1 (missed readmission : extra call) on validation, recorded before the test"),
    ("ranking", "ROC-AUC " + f3(t["roc"]) + f" (95\\,\\% CI {f3(t['roc_ci'][0])} to {f3(t['roc_ci'][1])}); PR-AUC " + f3(t["pr"]) +
     f" (95\\,\\% CI {f3(t['pr_ci'][0])} to {f3(t['pr_ci'][1])}); a random list scores 0.114"),
    ("at the threshold", pc(t["flagged"]) + " flagged, recall " + pc(t["recall"]) + ", precision " + pc(t["precision"])),
    ("per 1,000 discharges", f"{flg} flagged; {found} of the {pos} readmissions reached ({rnd} for a random list); {pos - found} missed"),
    ("calibration", "mean predicted risk " + pc(t["mean_risk"]) + ", observed rate " + pc(t["observed_rate"]))]) + r"""
\begin{plainwords}
Out of 1,000 patients leaving hospital, the model puts about """ + str(flg) + r""" on a call list. """ + str(found) + r""" of them
really come back within 30 days, twice as many as a random list of the same size. It is a helper to choose whom to call
first, never a decision.
\end{plainwords}

\partopener{AI Engineering: Serve the Model}
\textbf{Why this step.} AI Engineering loads the saved model; it never refits it. Everything the service needs is in one
package, with checks that run in about a minute.
""" + table("2", r"What AI Engineering receives: \code{DS\_handoff\_v1.2\_final.zip}", X(1.5, 2.7), ["file", "role"], [
    (c("readmission_pipeline.joblib"), "the model (sha256 " + c("e0d92478...ece942") + "), with " + c("readmit_features.py") + " next to it to load it"),
    (c("predict.py"), r"\code{predict(request)} returns the contract response; 200 when \code{ok} is true, 422 with \code{errors}"),
    (c("model_config.json"), "threshold, required and optional fields, defaults, ranges, allowed values, excluded discharges"),
    (c("docs/API_CONTRACT.md"), "the team contract: request, response, display rules"),
    (c("verify_handoff.py") + ", " + c("run_integration_tests.py"), "6 checks and the integration tests T1 to T7"),
    (c("requirements-model.txt"), "the pinned library set (Python 3.11)")]) + r"""
\textbf{How to check it.}
""" + code(r"pip install -r requirements-model.txt                      (Python 3.11)",
           r"python verify_handoff.py --data diabetic_data.csv         -> ALL CHECKS PASSED",
           r"python run_integration_tests.py                          -> ALL INTEGRATION TESTS PASSED",
           r"python predict.py sample_request.json                    -> 0.1044, class 0, threshold 0.16") + r"""
\textbf{Our recommendations.}
\begin{enumerate}
\item \textbf{Serve with the pinned set.} The model was saved with scikit-learn 1.9.1 and xgboost 3.2.0 (Python 3.11). If
the service needs another set, tell us before changing it: we re-verify the package under it.
\item \textbf{Never hard-code the threshold.} Read it from the response (it comes from \code{model\_config.json}); a new
threshold must reach the app by changing that file only (test T6).
\item \textbf{Send only the 38 fields of the contract.} Never send \code{patient\_nbr}, names, race or any identifier.
\code{gender}, \code{max\_glu\_serum}, \code{change} and \code{diabetesMed} are not used.
\item \textbf{Refuse what the model was not built for.} Expired and hospice discharges (IDs 11, 13, 14, 19, 20, 21) return
\code{ok: false}; keep that answer visible to the user.
\item \textbf{Show the result honestly.} Always show the disclaimer; say ``estimated risk'', never ``will be readmitted'';
show only factors from the model's global importance.
\item \textbf{Log the version.} Store \code{model\_version} with every prediction, so each answer can be traced to this model.
\end{enumerate}
\textbf{What we need back.} The field names and the route you will use, and a session to run T1 to T7 in the app
together (Godwin and Koffi will join).

\partopener{Data Analytics: Report and Monitor}
\textbf{Why this step.} The numbers must be reported as they were measured, with their limits, and followed over time.
""" + table("3", "Results by group, test patients, at the threshold " + f"{cfg['threshold']}", X(1.5, 0.8, 0.8, 0.8, 0.8, 0.8),
            ["group", "discharges", "readmitted", "ROC-AUC", "recall", "flagged"],
            [(lab(r), f"{int(r['n']):,}", pc(r["observed"]), f3(r["roc"]), pc(r["recall"]), pc(r["flagged"])) for r in aud]) + r"""
""" + table("4", "The three watch points", X(1.4, 2.8), ["watch point", "what the test shows, and what to monitor"], [
    ("drift over time", "ROC-AUC " + " / ".join(f3(x) for x in w["time_roc"].values()) +
     " for the early, middle and late thirds of patients: track ROC-AUC and PR-AUC by period on new data"),
    ("gender gap", "recall " + pc([r for r in aud if r["group"] == "Female"][0]["recall"]) + " for women against " +
     pc([r for r in aud if r["group"] == "Male"][0]["recall"]) + " for men: report recall by gender in every update"),
    ("first-time admissions", pc(w["missed_without_prior_inpatient"]) + " of the missed readmissions had no prior inpatient "
     "stay: report this share; it is the main blind spot")]) + r"""
\textbf{Our recommendations.}
\begin{enumerate}
\item Report PR-AUC next to its base rate (0.114), and recall and precision at the threshold, never accuracy.
\item Use the per-1,000 picture for non-specialists: """ + f"{flg} flagged, {found} of {pos} readmissions reached, {rnd} for a random list" + r""".
\item Keep the group table and the three watch points in every dashboard or report update.
\item Do not present a score as a diagnosis or as a reason for a patient's readmission.
\end{enumerate}
\textbf{What we need back.} Confirmation that the Strack et al. (2014) diagnosis groups suit your reports (otherwise we
switch to ICD-9 chapters and re-run the comparison on the training folds).

\partopener{Data Engineering: Keep the Inputs}
\textbf{Why this step.} The model reads the raw fields exactly as they appear in the source file. A change of format
upstream changes the score silently.
""" + table("5", "Format rules for the 38 fields the model reads", X(1.6, 2.6), ["field", "rule"], [
    ("8 counts", "time in hospital, lab procedures, procedures, medications, outpatient, emergency, inpatient visits, diagnoses: numbers within the ranges of the contract"),
    ("age", r"the 10-year band as written, e.g. \code{[60-70)}"),
    ("3 ID codes", "admission type, discharge disposition, admission source: integer codes of the official tables"),
    ("diag\\_1 to diag\\_3", r"ICD-9-CM codes as text, kept exactly (\code{250.01}, \code{V57}); \code{?} when unknown"),
    ("specialty, A1Cresult", r"as written in the source; \code{?} and \code{None} are real categories, not empty values"),
    ("21 medications", r"\code{No}, \code{Steady}, \code{Up} or \code{Down}")]) + r"""
\textbf{Our recommendations.}
\begin{enumerate}
\item Keep the curated data contract v1.0 unchanged; the model does not need \code{gender}, \code{max\_glu\_serum},
\code{change} or \code{diabetesMed}, but sending them does no harm.
\item Keep the prior-visit counts defined as in the source (visits in the year before the admission): they are the
strongest inputs. If a longer patient history becomes available, tell us: it is the best lever on the blind spot of
first-time admissions.
\item Keep \code{patient\_nbr} for grouping and checks only; it must never reach the API.
\item The data cover 130 US hospitals from 1999 to 2008: a recent local extract is needed before any real use.
\end{enumerate}
\textbf{What we need back.} Confirmation that the production extract keeps these formats, and whether a more recent
extract can be prepared for a local validation.

\partopener{The Coordinator: the Decision and Its Limits}
\textbf{Why this step.} The coordinator decides how the score is used; the choices below are the ones open.
""" + table("6", "Operating points on the validation patients (the threshold is a configuration value)", X(1.9, 0.9, 0.9, 0.9, 0.9),
            ["threshold", "flagged", "recall", "precision", "extra cost"], [
    (r"\textbf{" + f"{val['threshold']}" + r" (team threshold, lowest cost)}", pc(val["flagged"]), pc(val["recall"]), pc(val["precision"]), pc(0)),
    (f"{wa['threshold']} (about 1 discharge in 5)", pc(wa["flagged"]), pc(wa["recall"]), pc(wa["precision"]), pc(wa["extra_cost"]))]) + r"""
\textbf{Our recommendations.}
\begin{enumerate}
\item \textbf{Keep 0.16} unless the care team's capacity calls for about 1 discharge in 5; then 0.15 is an equivalent
operating point on validation (0.3\,\% more cost), and it is changed in the configuration, not in the code.
\item \textbf{Use the score to order calls, never to deny care.} ROC-AUC """ + f3(t["roc"]) + r""" is moderate; the care team
always decides.
\item \textbf{Validate locally before any use.} The data are old US records (1999 to 2008).
\item \textbf{Follow the three watch points} (drift, gender gap, first-time admissions) in every review.
\end{enumerate}

\partopener{What We Need Back, and When}
""" + table("7", "Open hand-offs", X(1.3, 2.2, 1.0), ["from", "what we need", "status"], [
    ("AI Engineering", "field names and route; a joint run of T1 to T7 in the app", "waiting"),
    ("AI Engineering", "the library set the service will use (if not the pinned one)", "waiting"),
    ("Data Analytics", "confirmation of the Strack diagnosis groups", "waiting"),
    ("Data Engineering", "same formats in production; a recent extract for local validation", "waiting"),
    ("Coordinator", "threshold 0.16 confirmed, or the 1-in-5 workload requested", "waiting")]) + r"""
Contact: KOUAME Koffi Fidèle and Ogheneughwe Godwin AKISE, Data Science track. The full project (notebook, module,
package, reports and decks) is shared with this note.

KOUAME Koffi Fidèle, Data Science track
""" + ending(
    ["The team model readmission-ds-v1.2-final is final: threshold 0.16, test used once, package checked in a clean environment.",
     "AI Engineering: serve the delivered model with the pinned set, read the threshold from the configuration, run T1 to T7 with us.",
     "Data Analytics: report PR-AUC with its base rate, the group table and the three watch points.",
     "Data Engineering: keep the field formats; a longer history and a recent extract would help most.",
     "Coordinator: keep 0.16 or ask for 1 in 5 (0.15); validate locally before any use."],
    [("Can AI Engineering refit the model?", "No need: they serve the delivered file. A refit on another computer can differ slightly."),
     ("Why not flag more patients?", "Each extra call costs the care team; 0.16 is the lowest total cost when a miss counts five calls.")]) + CLOSE)

# ============================================================================================
# @title 2. Compile twice and report errors
# ============================================================================================
name = "AMDOR_DS_Recommendations_to_Teams_Textbook"
(HERE / f"{name}.tex").write_text(doc, encoding="utf-8")
for _ in range(2):
    subprocess.run(["xelatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=HERE, capture_output=True)
log = (HERE / f"{name}.log").read_text(errors="ignore")
print(name, "errors:", [l for l in log.splitlines() if l.startswith("!")][:3], "overfull:", log.count("Overfull"))

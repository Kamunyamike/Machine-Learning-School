"""Publication-quality notebook for a learner's project (GitHub portfolio ready).

Structure (numbered sections with a table of contents):
  1 Project overview      problem statement, data, target, approach at a glance
  2 Setup                 imports, constants (DATA_PATH, TARGET, RANDOM_STATE), plotting style, load
  3 Dataset understanding data dictionary, missing values figure
  4 Data cleaning         each cleaning decision as a callout, then its code; cleaning summary
  5 Exploratory analysis  target, groups and numeric drivers: figure + observation from the data
  6 Feature engineering   target split, encodings, preparation and train/test split
  7 Modeling              scaling and the chosen model
  8 Evaluation            baseline vs model, confusion matrix or residuals, feature importance
  9 Reflections           decision timeline, how decisions changed, reasoning quality, learner text
  Appendix                how to reproduce

With ``execute=True`` the notebook is run (services/notebook_runner.py) so the
file carries real outputs. Sections that need scikit-learn are left for the
learner to run when it is not installed, with a note saying so.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import nbformat
import pandas as pd

from services import decision_exports as dx
from services import decision_journal as dj
from services import decision_timeline as tl
from services import notebook_runner
from services import portfolio_analysis as pa
from services import reflection_scoring as rs

ACCENT = "#2563eb"
MUTED = "#94a3b8"
SECTIONS = ["Project overview", "Setup", "Dataset understanding", "Data cleaning", "Exploratory data analysis",
            "Feature engineering", "Modeling", "Evaluation", "Reflections"]
READERS = {"csv": "read_csv", "excel": "read_excel", "parquet": "read_parquet"}


@dataclass
class ProjectInput:
    """Everything the notebook is built from."""

    profile: dict[str, Any]
    decisions: list[dict[str, Any]]
    filename: str
    file_format: str = "csv"
    data: bytes | None = None
    learner: dict[str, Any] = field(default_factory=dict)
    portfolio: dict[str, Any] = field(default_factory=dict)


@dataclass
class BuiltNotebook:
    """The notebook and what happened when it ran."""

    notebook: nbformat.NotebookNode
    run: notebook_runner.RunResult | None
    observations: list[str]

    def to_bytes(self) -> bytes:
        """Serialised .ipynb."""
        return nbformat.writes(self.notebook).encode("utf-8")


def title(p: ProjectInput) -> str:
    """The project title (learner's, or a descriptive default)."""
    if (p.portfolio or {}).get("title"):
        return p.portfolio["title"]
    from services import project_roadmap as pr

    target = dj.current_target(p.decisions)
    return pr.project_title(target, dj.task_for(p.profile, target), p.filename)


def _md(text: str, **meta: Any) -> nbformat.NotebookNode:
    cell = nbformat.v4.new_markdown_cell(text.strip())
    cell.metadata.update(meta)
    return cell


def _code(text: str, **meta: Any) -> nbformat.NotebookNode:
    cell = nbformat.v4.new_code_cell(text.strip())
    cell.metadata.update(meta)
    return cell


def _table(rows: list[dict[str, str]]) -> str:
    if not rows:
        return ""
    keys = list(rows[0])
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                     + ["| " + " | ".join(esc(r[k]) for k in keys) + " |" for r in rows])


def _callout(d: dict[str, Any]) -> str:
    details = d.get("details") or {}
    a = details.get("assessment") or {}
    subject = f" (`{d['subject']}`)" if d.get("subject") else ""
    lines = [f"> **Decision: {dj.DECISION_TYPES[d['decision_type']].label}{subject}: {d['choice']}**",
             f"> *Why:* {d['reason']}", f"> *What happened:* {details.get('measured', '')}"
             + (f" {d['outcome']}" if d.get("outcome") else "")]
    if a:
        lines.append(f"> *Assessment:* {dj.VERDICT_LABEL[a['verdict']]}, {a['why']}")
    return "\n>\n".join(lines)


def _read_line(p: ProjectInput) -> str:
    from services import dataset_profiler as dp

    reader = READERS.get(p.file_format, "read_csv")
    options = dp.read_options(p.filename, p.data) if reader == "read_csv" else ""
    return f"df = pd.{reader}(DATA_PATH{options})"


def _cleaned_frame(p: ProjectInput, cleaning: list[dict[str, Any]], task: str) -> pd.DataFrame | None:
    """Apply the cleaning code to the data so observations describe the cleaned data."""
    if not p.data:
        return None
    from services import dataset_profiler as dp

    ns: dict[str, Any] = {"pd": pd, "df": dp.read_dataset(p.filename, p.data)}
    import numpy as np

    ns["np"] = np
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for d in cleaning:
                exec(dx.code_for(d, p.profile, task), ns)
    except Exception:
        return dp.read_dataset(p.filename, p.data)
    return ns["df"]


def _eda_cells(df: pd.DataFrame | None, p: ProjectInput, target: str, task: str) -> tuple[list, list[str]]:
    cells: list = []
    obs = pa.observations(df, p.profile, target, task) if df is not None else []
    if task == "classification":
        plot = (f"shares = df[TARGET].astype(str).value_counts(normalize=True).mul(100)\n"
                f"ax = shares.plot.bar(color=\"{ACCENT}\", figsize=(6, 3.5), rot=0)\n"
                "ax.set(title=f\"Distribution of {TARGET}\", xlabel=None, ylabel=\"Share of rows (%)\")\n"
                "plt.tight_layout()\nplt.show()")
    else:
        plot = (f"ax = df[TARGET].plot.hist(bins=40, color=\"{ACCENT}\", figsize=(6, 3.5))\n"
                "ax.set(title=f\"Distribution of {TARGET}\", xlabel=TARGET, ylabel=\"Rows\")\n"
                "plt.tight_layout()\nplt.show()")
    cells += [_md("### 5.1 The target"), _code(plot, figure="target")]
    if obs:
        cells.append(_md(f"**Observation.** {obs[0]}"))
    groups = pa.category_rates(df, p.profile, target, task) if df is not None else []
    if groups:
        g = groups[0]
        col = g["column"]
        if task == "classification":
            stat = (f"rate = df.groupby(\"{col}\")[TARGET].apply(lambda s: (s.astype(str) == "
                    f"\"{g['positive']}\").mean() * 100).sort_values()\n"
                    f"overall = (df[TARGET].astype(str) == \"{g['positive']}\").mean() * 100\n"
                    f"label = \"Share with {target} = {g['positive']} (%)\"")
        else:
            stat = (f"rate = df.groupby(\"{col}\")[TARGET].mean().sort_values()\noverall = df[TARGET].mean()\n"
                    f"label = \"Mean {target}\"")
        plot = (stat + f"\nax = rate.plot.barh(color=\"{ACCENT}\", figsize=(6.5, 0.4 * len(rate) + 1.2))\n"
                f"ax.axvline(overall, color=\"{MUTED}\", linestyle=\"--\", label=\"Overall\")\n"
                f"ax.set(title=\"{target} by {col}\", xlabel=label, ylabel=None)\nax.legend(handles=ax.lines)\n"
                "plt.tight_layout()\nplt.show()")
        cells += [_md(f"### 5.2 Differences between groups of `{col}`"), _code(plot, figure="groups")]
        cells += [_md(f"**Observation.** {o}") for o in obs if o.startswith("By ")][:2]
    drivers = pa.numeric_drivers(df, p.profile, target, task) if df is not None else []
    if drivers:
        col = drivers[0]["column"]
        if task == "classification":
            plot = (f"ax = df.boxplot(column=\"{col}\", by=TARGET, figsize=(6, 3.5), grid=False, showfliers=False)\n"
                    f"ax.set(title=\"{col} by {target}\", xlabel=TARGET, ylabel=\"{col}\")\n"
                    "plt.suptitle(\"\")\nplt.tight_layout()\nplt.show()")
        else:
            plot = (f"ax = df.plot.scatter(x=\"{col}\", y=TARGET, alpha=0.4, color=\"{ACCENT}\", figsize=(6, 3.5))\n"
                    f"ax.set(title=\"{target} against {col}\")\nplt.tight_layout()\nplt.show()")
        cells += [_md(f"### 5.3 The strongest numeric signal: `{col}`"), _code(plot, figure="driver")]
        cells += [_md(f"**Observation.** {o}") for o in obs if o.startswith(f"`{col}`") or f"`{col}`)" in o][:1]
    findings = (p.portfolio or {}).get("key_findings")
    if findings:
        cells.append(_md(f"### Key findings\n\n{findings}"))
    return cells, obs


def _model_cells(model: dict[str, Any], task: str) -> list:
    module, cls, args = dx.MODEL_IMPORTS[model["choice"]]
    cls = cls.format(task="Classifier" if task == "classification" else "Regressor")
    args = args.replace("random_state=42", "random_state=RANDOM_STATE")
    fit = f"from {module} import {cls}\n\nmodel = {cls}({args})\nmodel.fit(X_train, y_train)\npred = model.predict(X_test)"
    if task == "classification":
        evaluate = ("from sklearn.dummy import DummyClassifier\n"
                    "from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report\n\n"
                    "baseline = DummyClassifier(strategy=\"most_frequent\").fit(X_train, y_train)\n"
                    "print(f\"Baseline accuracy:          {accuracy_score(y_test, baseline.predict(X_test)):.3f}\")\n"
                    "print(f\"Model accuracy:             {accuracy_score(y_test, pred):.3f}\")\n"
                    "print(f\"Model balanced accuracy:    {balanced_accuracy_score(y_test, pred):.3f}\")\n"
                    "print()\nprint(classification_report(y_test, pred, zero_division=0))")
        figure = ("from sklearn.metrics import ConfusionMatrixDisplay\n\n"
                  "ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap=\"Blues\", colorbar=False)\n"
                  "plt.title(\"Confusion matrix (test set)\")\nplt.grid(False)\nplt.tight_layout()\nplt.show()")
    else:
        evaluate = ("from sklearn.dummy import DummyRegressor\n"
                    "from sklearn.metrics import mean_absolute_error, r2_score\n\n"
                    "baseline = DummyRegressor(strategy=\"median\").fit(X_train, y_train)\n"
                    "print(f\"Baseline MAE: {mean_absolute_error(y_test, baseline.predict(X_test)):,.3f}\")\n"
                    "print(f\"Model MAE:    {mean_absolute_error(y_test, pred):,.3f}\")\n"
                    "print(f\"Model R2:     {r2_score(y_test, pred):.3f}\")")
        figure = (f"ax = pd.DataFrame({{\"actual\": y_test, \"predicted\": pred}}).plot.scatter(\n"
                  f"    x=\"actual\", y=\"predicted\", alpha=0.4, color=\"{ACCENT}\", figsize=(5, 4))\n"
                  "lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]\n"
                  f"ax.plot(lims, lims, color=\"{MUTED}\", linestyle=\"--\")\n"
                  "ax.set(title=\"Predicted against actual (test set)\")\nplt.tight_layout()\nplt.show()")
    importance = ("importance = getattr(model, \"feature_importances_\", None)\n"
                  "if importance is None and hasattr(model, \"coef_\"):\n"
                  "    importance = np.abs(np.atleast_2d(model.coef_)).mean(axis=0)\n"
                  "if importance is None:\n"
                  "    print(\"This model has no built-in feature importance.\")\n"
                  "else:\n"
                  "    top = pd.Series(importance, index=X_train.columns).nlargest(10).sort_values()\n"
                  f"    ax = top.plot.barh(color=\"{ACCENT}\", figsize=(6, 0.35 * len(top) + 1))\n"
                  "    ax.set(title=\"Most influential features\", xlabel=\"Importance\", ylabel=None)\n"
                  "    plt.tight_layout()\n    plt.show()")
    return [("model", _code(fit)), ("evaluation", _code(evaluate)), ("evaluation", _code(figure, figure="evaluation")),
            ("evaluation", _code(importance, figure="importance"))]


def build(p: ProjectInput, execute: bool = False) -> BuiltNotebook:
    """Assemble (and optionally run) the project notebook."""
    current = dj.latest(p.decisions)
    target = dj.current_target(p.decisions)
    task = dj.task_for(p.profile, target)
    ordered = lambda types: [d for (t, _), d in current.items() if t in types]  # noqa: E731
    cleaning = sorted(ordered(("duplicates",)), key=lambda d: 0) + ordered(("missing_values",))
    folio = p.portfolio or {}
    cells = [_md(f"# {title(p)}\n\n**{p.learner.get('student_name') or 'ML Mentor AI learner'}**, "
                 f"{datetime.now(timezone.utc):%B %Y}. Built with ML Mentor AI.\n\n"
                 + "**Contents:** " + " / ".join(f"{i}. {s}" for i, s in enumerate(SECTIONS, start=1)))]
    approach = [{"Step": dj.DECISION_TYPES[d["decision_type"]].label + (f" ({d['subject']})" if d.get("subject") else ""),
                 "Choice": d["choice"]} for d in sorted(current.values(),
                                                         key=lambda d: dx.PIPELINE_ORDER.index(d["decision_type"]))]
    overview = [f"## 1. {SECTIONS[0]}", folio.get("problem_statement") or
                f"This project uses `{p.filename}` ({p.profile['rows']:,} rows, {p.profile['columns']} columns)"
                + (f" to predict `{target}` ({task})." if target else " to understand its structure and quality.")]
    if folio.get("audience"):
        overview.append(f"**Who it is for:** {folio['audience']}")
    if approach:
        overview += ["**Approach at a glance**", _table(approach)]
    cells.append(_md("\n\n".join(overview)))
    reader = _read_line(p)
    cells += [_md(f"## 2. {SECTIONS[1]}"),
              _code("from pathlib import Path\n\nimport matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\n\n"
                    f"DATA_PATH = Path(\"data\") / \"{p.filename}\"\n"
                    f"TARGET = \"{target or ''}\"\nRANDOM_STATE = 42\n\n"
                    "plt.rcParams.update({\"figure.dpi\": 110, \"axes.spines.top\": False, \"axes.spines.right\": False,\n"
                    "                     \"axes.grid\": True, \"grid.alpha\": 0.3, \"font.size\": 10})\n"
                    "pd.set_option(\"display.max_columns\", 30)", role="setup"),
              _code(f"{reader}\nprint(f\"{{df.shape[0]:,}} rows x {{df.shape[1]}} columns\")\ndf.head()")]
    cells += [_md(f"## 3. {SECTIONS[2]}\n\n" + _table(pa.data_dictionary(p.profile))),
              _code("missing = df.isna().mean().mul(100).sort_values()\nmissing = missing[missing > 0]\n"
                    "if missing.empty:\n    print(\"No missing values.\")\nelse:\n"
                    f"    ax = missing.plot.barh(color=\"{ACCENT}\", figsize=(6.5, 0.32 * len(missing) + 1.2))\n"
                    "    ax.set(title=\"Missing values by column\", xlabel=\"Missing (%)\", ylabel=None)\n"
                    "    plt.tight_layout()\n    plt.show()", figure="missing")]
    log = pa.cleaning_log(p.profile, p.decisions)
    cells.append(_md(f"## 4. {SECTIONS[3]}"))
    for d in cleaning:
        cells += [_md(_callout(d)), _code(dx.code_for(d, p.profile, task))]
    summary = "print(f\"Rows after cleaning: {len(df):,}\")\nprint(f\"Missing values left: {int(df.isna().sum().sum()):,}\")"
    cells.append(_code(summary))
    if log["open"]:
        cells.append(_md("**Not yet addressed in this project:**\n\n" + _table(log["open"])))
    obs: list[str] = []
    if target:
        df = _cleaned_frame(p, cleaning, task)
        eda, obs = _eda_cells(df, p, target, task)
        cells += [_md(f"## 5. {SECTIONS[4]}")] + eda
        cells.append(_md(f"## 6. {SECTIONS[5]}"))
        for d in [current[("target", "")]] + ordered(("encoding",)):
            cells += [_md(_callout(d)), _code(dx.code_for(d, p.profile, task))]
        cells += [_md("**Preparation and split.** Identifier, date and free-text columns are dropped, numbers "
                      "stored as text are converted, any remaining text columns are one-hot encoded, remaining gaps "
                      "are filled with the median, and the data is split 80/20"
                      + (" with stratification" if task == "classification" else "") + "."),
                  _code(dx.prepare_code(p.profile, p.decisions, task).replace("random_state=42",
                                                                               "random_state=RANDOM_STATE"))]
        cells.append(_md(f"## 7. {SECTIONS[6]}"))
        if ("scaling", "") in current:
            cells += [_md(_callout(current[("scaling", "")])), _code(dx.code_for(current[("scaling", "")], p.profile, task))]
        model = current.get(("model", ""))
        if model:
            parts = _model_cells(model, task)
            cells += [_md(_callout(model)), parts[0][1], _md(f"## 8. {SECTIONS[7]}")] + [c for _, c in parts[1:]]
            if model.get("outcome"):
                cells.append(_md(f"**My reading of the results.** {model['outcome']}"))
        else:
            cells.append(_md("No model has been chosen yet. Record a model decision in the Decision Journal."))
    else:
        cells.append(_md("## 5. Next step\n\nChoose a target in the Decision Journal to add exploratory analysis, "
                         "feature engineering, modeling and evaluation."))
    cells.append(_md(_reflections(p)))
    cells.append(_md("## Appendix: how to reproduce\n\n1. Put the data file at `" + f"data/{p.filename}`.\n"
                     "2. Install the requirements: `pip install pandas numpy matplotlib scikit-learn jupyter`.\n"
                     "3. Run all cells: `jupyter lab`, then *Run > Run All Cells*. Random seeds are fixed "
                     "(`RANDOM_STATE = 42`), so results are reproducible."))
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                        "language_info": {"name": "python"}, "title": title(p)})
    run = _run(nb, p) if execute and p.data else None
    return BuiltNotebook(nb, run, obs)


def _reflections(p: ProjectInput) -> str:
    folio = p.portfolio or {}
    out = [f"## 9. {SECTIONS[8]}", "### Decision timeline", tl.markdown(p.decisions) or "No decisions recorded."]
    if p.decisions:
        s = rs.summary(p.decisions, {p.decisions[0].get("upload_id"): p.profile})
        out += ["### Quality of my reasoning",
                f"Average reasoning score {s['reason_avg']}/100 ({rs.level(s['reason_avg'])}) across "
                f"{s['count']} decisions; my strongest habit was "
                f"{rs.REASON_CRITERIA[max(s['by_criterion'], key=s['by_criterion'].get)].lower()}, and the one "
                f"to build next is {s['weakest_label'].lower()}."]
    for key, heading in (("what_i_learned", "What I learned"), ("limitations", "Limitations"),
                         ("next_steps", "Next steps")):
        if folio.get(key):
            out += [f"### {heading}", folio[key]]
    return "\n\n".join(out)


def _run(nb: nbformat.NotebookNode, p: ProjectInput) -> notebook_runner.RunResult:
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp(prefix="mlm_nb_"))
    data_path = tmp / p.filename
    data_path.write_bytes(p.data or b"")
    run = notebook_runner.execute(nb, overrides={"DATA_PATH": data_path})
    if run.missing_module and run.stopped_at is not None:
        nb.cells.insert(run.stopped_at, _md(
            f"> **Run this notebook to see the results below.** It was exported without `{run.missing_module}` "
            "installed, so the outputs from this point on are produced when you run it yourself."))
    return run


def to_bytes_quick(profile: dict[str, Any], decisions: list[dict[str, Any]], learner: dict[str, Any] | None,
                   filename: str) -> bytes:
    """Unexecuted notebook (fast), used by the Decision Journal download."""
    return build(ProjectInput(profile, decisions, filename, learner=learner or {})).to_bytes()


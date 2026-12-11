"""Portfolio Project Builder: turn a Dataset Workspace project into a professional artifact.

Combines dataset summary, decision log, cleaning log, EDA, modeling,
evaluation and reflections into:

* readiness():  a checklist per section with what is still missing
* readme():     the project write-up (Markdown) with figures from the executed notebook
* repository(): a GitHub-ready zip

    <slug>/
      README.md                     the write-up
      notebooks/<slug>.ipynb        executed, self-documenting notebook
      figures/*.png                 figures used in the README
      reports/decision_log.md       every decision: choice, why, what happened, assessment
      reports/cleaning_log.md       cleaning steps and issues not yet addressed
      reports/data_dictionary.md    one row per column
      data/README.md                where the data goes (the data file is optional)
      requirements.txt, .gitignore
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone

from services import decision_exports as dx
from services import decision_journal as dj
from services import decision_timeline as tl
from services import notebook_builder as nbb
from services import portfolio_analysis as pa
from services import reflection_scoring as rs

FIGURE_TITLES = {"target": "Target distribution", "groups": "Differences between groups",
                 "driver": "Strongest numeric signal", "evaluation": "Model evaluation",
                 "importance": "Most influential features", "missing": "Missing values"}
REQUIREMENTS = "pandas>=2.1\nnumpy>=1.26\nmatplotlib>=3.8\nscikit-learn>=1.4\nopenpyxl>=3.1\npyarrow>=15\njupyterlab>=4\n"
GITIGNORE = ".ipynb_checkpoints/\n__pycache__/\n.venv/\n# Keep raw data out of the repository unless you have the right to share it\ndata/*\n!data/README.md\n"


@dataclass
class Check:
    """One readiness item."""

    section: str
    done: bool
    detail: str
    action: str = ""


def slug(text: str) -> str:
    """'Predicting child diarrhoea' -> 'predicting-child-diarrhoea'."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:60].strip("-") or "ml-project"


def readiness(p: nbb.ProjectInput) -> list[Check]:
    """What each portfolio section has, and what the learner should do next."""
    current = dj.latest(p.decisions)
    types = {t for t, _ in current}
    folio = p.portfolio or {}
    model = current.get(("model", ""))
    cleaning = [t for t in types if t in ("duplicates", "missing_values")]
    has_metric = bool(model and re.search(r"\d", model.get("outcome") or ""))
    score = rs.summary(p.decisions, {p.decisions[0].get("upload_id"): p.profile})["reason_avg"] if p.decisions else 0
    return [
        Check("Dataset summary", True, f"{p.profile['rows']:,} rows, {p.profile['columns']} columns, data dictionary."),
        Check("Problem statement", bool(folio.get("problem_statement")),
              "Written." if folio.get("problem_statement") else "Missing.",
              "Write two or three sentences: what question does this project answer, and for whom?"),
        Check("Decision log", len(current) >= 3 and "target" in types, f"{len(current)} decision{'s' if len(current) != 1 else ''} recorded.",
              "Record at least three decisions, including the target, in the Decision Journal."),
        Check("Cleaning log", bool(cleaning), (f"Recorded: {', '.join(dj.DECISION_TYPES[t].label.lower() for t in sorted(cleaning))}." if cleaning
               else "No cleaning decisions recorded."),
              "Record how you handled duplicates or missing values."),
        Check("EDA", "target" in types and bool(folio.get("key_findings")),
              "Findings written." if folio.get("key_findings") else "Charts are generated; your findings are missing.",
              "Write your key findings: use the observations from your data as a starting point."),
        Check("Modeling", "model" in types, model["choice"] if model else "No model chosen.",
              "Record a model decision in the Decision Journal."),
        Check("Evaluation", has_metric, "Result recorded." if has_metric else "No result with a number recorded.",
              "Run the notebook, then add the model's result (with the metric) to the model decision's "
              "'What happened after' note."),
        Check("Reflections", bool(folio.get("what_i_learned")) and score >= 55,
              f"Reasoning score {score}/100" + ("; reflection written." if folio.get("what_i_learned") else
                                                 "; reflection missing."),
              "Write what you learned, and strengthen any decision reasons below 55."),
    ]


def _figure_md(name: str, figures: dict[str, bytes]) -> str:
    return f"![{FIGURE_TITLES[name]}](figures/{name}.png)\n" if name in figures else ""


def readme(p: nbb.ProjectInput, built: nbb.BuiltNotebook, include_data: bool = False) -> str:
    """The project write-up in Markdown (figure links point at figures/)."""
    folio = p.portfolio or {}
    figures = built.run.figures if built.run else {}
    current = dj.latest(p.decisions)
    target = dj.current_target(p.decisions)
    task = dj.task_for(p.profile, target)
    name = nbb.title(p)
    stem = slug(name)
    results = pa.model_results(p.decisions)
    author = (p.learner or {}).get("student_name")
    byline = f"{author}, " if author else ""
    out = [f"# {name}", "",
           f"*{byline}{datetime.now(timezone.utc):%B %Y}. Notebook: [notebooks/{stem}.ipynb](notebooks/{stem}.ipynb). "
           "Full report: [reports/project_report.md](reports/project_report.md)*", ""]
    out += ["## Overview", "", folio.get("problem_statement") or
            f"An end-to-end analysis of `{p.filename}`" + (f" to predict `{target}` ({task})." if target else "."), ""]
    if folio.get("audience"):
        out += [f"**Audience:** {folio['audience']}", ""]
    highlights = []
    if results["model"]:
        highlights.append(f"Model: {results['model']['choice']}. {results['baseline'].split('. Record')[0]}.")
    if results["result"]:
        highlights.append(f"Result: {results['result']}")
    highlights += built.observations[:2]
    if highlights:
        out += ["## Highlights", ""] + [f"- {h}" for h in highlights] + [""]
    out += ["## Data", "", f"{p.profile['rows']:,} rows and {p.profile['columns']} columns; "
            f"{p.profile['missing_pct']}% of values missing and {p.profile['duplicate_rows']:,} duplicate rows "
            "before cleaning. Full data dictionary: [reports/data_dictionary.md](reports/data_dictionary.md).", "",
            _figure_md("missing", figures)]
    log = pa.cleaning_log(p.profile, p.decisions)
    out += ["## Cleaning", ""] + ([f"- **{s['Step']}:** {s['Choice']}. {s['Effect']}" for s in log["steps"]]
                                  or ["- No cleaning decisions recorded."])
    if log["open"]:
        out.append("- Not yet addressed: " + "; ".join(f"{o['Column']}: {o['Issue']}" for o in log["open"][:4]) + ".")
    out += ["", "Details and reasons: [reports/cleaning_log.md](reports/cleaning_log.md).", ""]
    if target:
        out += ["## Exploratory analysis", ""] + [f"- {o}" for o in built.observations] + [""]
        out += [_figure_md(n, figures) for n in ("target", "groups", "driver")]
        if folio.get("key_findings"):
            out += ["**Key findings.** " + folio["key_findings"], ""]
        out += ["## Modeling and evaluation", ""]
        steps = [d for (t, _), d in current.items() if t in ("encoding", "scaling", "model")]
        out += [f"- **{dj.DECISION_TYPES[d['decision_type']].label}"
                + (f" ({d['subject']})" if d.get("subject") else "") + f":** {d['choice']}. {d['reason']}"
                for d in sorted(steps, key=lambda d: dx.PIPELINE_ORDER.index(d["decision_type"]))]
        if results["result"]:
            out += ["", f"**Result.** {results['result']}"]
        out += ["", _figure_md("evaluation", figures), _figure_md("importance", figures)]
        if built.run and built.run.missing_module:
            out += ["*Run the notebook to produce the evaluation figures.*", ""]
    out += ["## Reflections", "", tl.markdown(p.decisions), ""]
    for key, heading in (("what_i_learned", "What I learned"), ("limitations", "Limitations"),
                         ("next_steps", "Next steps")):
        if folio.get(key):
            out += [f"### {heading}", "", folio[key], ""]
    out += ["## Reproduce", "", "```bash", "pip install -r requirements.txt",
            *([] if include_data else [f"# put {p.filename} in data/"]), "jupyter lab", "```", "",
            "Decision log: [reports/decision_log.md](reports/decision_log.md). Built with ML Mentor AI.", ""]
    return "\n".join(line for line in out if line is not None)


def decision_log_md(p: nbb.ProjectInput) -> str:
    """Every decision (including revisions) with its reason, outcome and assessment."""
    return dx.to_report(p.profile, p.decisions, p.learner).replace("# Project report:", "# Decision log:", 1)


def cleaning_log_md(p: nbb.ProjectInput) -> str:
    """Cleaning steps taken and open issues."""
    log = pa.cleaning_log(p.profile, p.decisions)
    out = [f"# Cleaning log: {p.filename}", "", "## Steps taken", "", nbb._table(log["steps"]) or "None recorded.", ""]
    out += ["## Not yet addressed", "", nbb._table(log["open"]) or "Nothing outstanding.", ""]
    return "\n".join(out)


def data_dictionary_md(p: nbb.ProjectInput) -> str:
    """One row per column."""
    return f"# Data dictionary: {p.filename}\n\n" + nbb._table(pa.data_dictionary(p.profile)) + "\n"


def repository(p: nbb.ProjectInput, built: nbb.BuiltNotebook, include_data: bool = False,
               predictions: list[dict] | None = None, rubric_md: str | None = None) -> bytes:
    """A GitHub-ready zip of the whole project (the rubric report only when the learner opts in)."""
    from services import portfolio_publish as pp

    stem = slug(nbb.title(p))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}/README.md", readme(p, built, include_data and bool(p.data)))
        z.writestr(f"{stem}/notebooks/{stem}.ipynb", built.to_bytes())
        for name, png in (built.run.figures if built.run else {}).items():
            z.writestr(f"{stem}/figures/{name}.png", png)
        z.writestr(f"{stem}/reports/project_report.md", pp.project_report(p, built, predictions))
        z.writestr(f"{stem}/reports/decision_log.md", decision_log_md(p))
        if rubric_md:
            z.writestr(f"{stem}/reports/project_rubric.md", rubric_md)
        z.writestr(f"{stem}/reports/cleaning_log.md", cleaning_log_md(p))
        z.writestr(f"{stem}/reports/data_dictionary.md", data_dictionary_md(p))
        z.writestr(f"{stem}/requirements.txt", REQUIREMENTS)
        z.writestr(f"{stem}/.gitignore", GITIGNORE)
        z.writestr(f"{stem}/data/README.md",
                   f"# Data\n\nPut `{p.filename}` in this folder to run the notebook.\n\n"
                   + ("The data file is included." if include_data and p.data else
                      "The data file is not included in the repository. Share it only if you have the right to, "
                      "and never share personal data.") + "\n")
        if include_data and p.data:
            z.writestr(f"{stem}/data/{p.filename}", p.data)
    return buf.getvalue()


def model_metrics(built: nbb.BuiltNotebook, task: str) -> dict[str, float] | None:
    """Test-set metrics of the model and the baseline from the executed notebook, or None if it did not run."""
    ns = built.run.namespace if built.run else {}
    if not all(k in ns for k in ("y_test", "pred", "baseline", "X_test")):
        return None
    from sklearn import metrics as m

    y, pred, base = ns["y_test"], ns["pred"], ns["baseline"].predict(ns["X_test"])
    if task == "classification":
        return {"accuracy": float(m.accuracy_score(y, pred)), "baseline_accuracy": float(m.accuracy_score(y, base)),
                "balanced_accuracy": float(m.balanced_accuracy_score(y, pred))}
    return {"mae": float(m.mean_absolute_error(y, pred)), "baseline_mae": float(m.mean_absolute_error(y, base)),
            "r2": float(m.r2_score(y, pred))}

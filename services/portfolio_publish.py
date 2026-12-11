"""Portfolio publishing: the long-form project report and the check that a repository is publishable.

* project_report(): reports/project_report.md, the full write-up (summary, roadmap, data,
  method with every decision and its reason, results, findings, limitations, reflection,
  reasoning quality). The README is the landing page; this is the report a reviewer reads.
* publish_check(): opens the repository zip exactly as GitHub would see it and checks that it
  can be published without manual editing: every link and figure resolves, the notebook is
  valid with no errors or machine-specific paths, requirements cover the imports, no section
  is empty and no placeholder text is left.
"""

from __future__ import annotations

import io
import json
import posixpath
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import nbformat

from services import decision_exports as dx
from services import decision_journal as dj
from services import notebook_builder as nbb
from services import portfolio_analysis as pa
from services import project_roadmap as pr
from services import reflection_scoring as rs

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
LOCAL_PATH = re.compile(r"(/tmp/|/home/|/Users/|/mnt/|[A-Za-z]:\\\\|/var/folders/)")
PLACEHOLDERS = re.compile(r"\b(TODO|TBD|FIXME|lorem ipsum|your name here|\[insert)", re.IGNORECASE)
IMPORT_PACKAGES = {"pandas": "pandas", "numpy": "numpy", "matplotlib": "matplotlib", "sklearn": "scikit-learn",
                   "openpyxl": "openpyxl", "pyarrow": "pyarrow"}


@dataclass
class PublishCheck:
    """One publishability check."""

    label: str
    ok: bool
    detail: str


def project_report(p: nbb.ProjectInput, built: nbb.BuiltNotebook, predictions: list[dict[str, Any]] | None = None) -> str:
    """The long-form project report (Markdown)."""
    folio = p.portfolio or {}
    target = dj.current_target(p.decisions)
    task = dj.task_for(p.profile, target)
    road = pr.roadmap(p.profile, p.decisions, predictions or [], folio)
    results = pa.model_results(p.decisions)
    current = sorted(dj.latest(p.decisions).values(), key=lambda d: dx.PIPELINE_ORDER.index(d["decision_type"]))
    author = (p.learner or {}).get("student_name")
    out = [f"# {nbb.title(p)}: project report", "",
           f"{author + ', ' if author else ''}{datetime.now(timezone.utc):%d %B %Y}", "",
           "## 1. Summary", "",
           folio.get("problem_statement") or (f"This project uses `{p.filename}` to predict `{target}` ({task})."
                                              if target else f"This project explores `{p.filename}`."), ""]
    if results["result"]:
        out += [f"**Result:** {results['result']}", ""]
    out += ["## 2. Project plan", "", pr.markdown(road), "",
            "## 3. Data", "",
            f"`{p.filename}`: {p.profile['rows']:,} rows, {p.profile['columns']} columns, "
            f"{p.profile['missing_pct']}% of values missing, {p.profile['duplicate_rows']:,} duplicate rows. "
            "Each column is described in [data_dictionary.md](data_dictionary.md).", "",
            "## 4. Method", "",
            "Every step below was a deliberate decision, recorded with its reason before the result was known.", ""]
    if current:
        out += ["| Step | Choice | Reason | Assessment |", "|---|---|---|---|"]
        for d in current:
            a = (d.get("details") or {}).get("assessment") or {}
            step = dj.DECISION_TYPES[d["decision_type"]].label + (f" ({d['subject']})" if d.get("subject") else "")
            out.append(f"| {step} | {d['choice']} | {_cell(d['reason'])} | {dj.VERDICT_LABEL.get(a.get('verdict'), '')} |")
        out += ["", "The full log, including revised decisions: [decision_log.md](decision_log.md). "
                    "Cleaning details: [cleaning_log.md](cleaning_log.md).", ""]
    else:
        out += ["No decisions were recorded.", ""]
    out += ["## 5. Findings", ""] + ([f"- {o}" for o in built.observations] or ["- Choose a target to see findings."])
    if folio.get("key_findings"):
        out += ["", folio["key_findings"]]
    out += ["", "## 6. Results", ""]
    if results["model"]:
        out.append(f"Model: {results['model']['choice']}. {results['baseline'].split('. Record')[0]}.")
        out.append("")
        out.append(results["result"] or "The model's result is produced by running the notebook.")
    else:
        out.append("No model was chosen yet.")
    out += [""]
    for key, heading in (("limitations", "7. Limitations"), ("next_steps", "8. Next steps"),
                         ("what_i_learned", "9. Reflection")):
        out += [f"## {heading}", "", folio.get(key) or _default(key, task), ""]
    summary = rs.summary(p.decisions, {d.get("upload_id"): p.profile for d in p.decisions}) if p.decisions else {"count": 0}
    if summary["count"]:
        out += ["## 10. Reasoning quality", "",
                f"Average reasoning score across {summary['count']} recorded decisions: {summary['reason_avg']}/100 "
                f"({rs.level(summary['reason_avg'])}). Strongest habit: "
                f"{rs.REASON_CRITERIA[max(summary['by_criterion'], key=summary['by_criterion'].get)].lower()}; "
                f"focus next: {summary['weakest_label'].lower()}.", ""]
    return "\n".join(out)


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "/")


def _default(key: str, task: str) -> str:
    """Honest default text when the learner has not written a section."""
    metric = "MAE and R2" if task == "regression" else "balanced accuracy and recall"
    return {"limitations": "The analysis uses one dataset and one train/test split, so the results may not "
                           "generalise to other populations or time periods.",
            "next_steps": f"Tune the model with cross-validation and compare it on {metric}.",
            "what_i_learned": "See the decision log for how each choice was reasoned and revised."}[key]


def empty_sections(markdown_text: str) -> list[str]:
    """Headings with no content before the next heading of the same or a higher level."""
    lines = markdown_text.splitlines()
    heads = [(i, len(m.group(1)), m.group(2)) for i, line in enumerate(lines)
             for m in [re.match(r"^(#{1,6}) (.+)", line)] if m]
    out = []
    for n, (i, level, title) in enumerate(heads):
        end = next((j for j, lv, _ in heads[n + 1:] if lv <= level), len(lines))
        nested = any(i < j < end for j, _, _ in heads[n + 1:])
        if not nested and not any(line.strip() for line in lines[i + 1:end]):
            out.append(title)
    return out


def publish_check(zip_bytes: bytes) -> list[PublishCheck]:
    """Check that the repository zip can be published on GitHub without manual editing."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = set(z.namelist())
    root = next(iter(names)).split("/", 1)[0] + "/"
    rel = {n[len(root):] for n in names}
    text = {n: z.read(root + n).decode("utf-8", "replace") for n in rel if n.endswith((".md", ".txt", ".ipynb"))}
    checks = []
    readme = text.get("README.md", "")
    checks.append(PublishCheck("README with a title", readme.startswith("# "),
                               "README.md opens with the project title." if readme.startswith("# ")
                               else "README.md is missing or has no title."))
    broken = []
    for name, body in text.items():
        if not name.endswith(".md"):
            continue
        for target in LINK.findall(body):
            if re.match(r"^[a-z]+://|^#|^mailto:", target):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
            if resolved not in rel:
                broken.append(f"{name} -> {target}")
    checks.append(PublishCheck("Links and figures resolve", not broken,
                               "Every link and image points to a file in the repository." if not broken
                               else "Broken: " + ", ".join(broken[:4])))
    nb_name = next((n for n in rel if n.startswith("notebooks/") and n.endswith(".ipynb")), None)
    nb_ok, nb_detail, imports = False, "No notebook in notebooks/.", set()
    if nb_name:
        try:
            nb = nbformat.reads(text[nb_name], as_version=4)
            nbformat.validate(nb)
            errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
                      if o.get("output_type") == "error"]
            nb_ok, nb_detail = not errors, ("Valid notebook with no error outputs." if not errors
                                            else f"{len(errors)} cell(s) show an error.")
            imports = {m.split(".")[0] for c in nb.cells if c.cell_type == "code"
                       for m in re.findall(r"^\s*(?:from|import)\s+([\w.]+)", c.source, re.MULTILINE)}
            sources = "\n".join(c.source for c in nb.cells) + json.dumps(
                [o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])])
            leaked = LOCAL_PATH.search(sources)
            checks.append(PublishCheck("No machine-specific paths", not leaked,
                                       "The notebook reads data/ with a relative path." if not leaked
                                       else f"Found a local path: {leaked.group(0)}"))
        except Exception as exc:
            nb_detail = f"The notebook could not be read: {exc}"
    checks.insert(2, PublishCheck("Notebook runs cleanly", nb_ok, nb_detail))
    reqs = text.get("requirements.txt", "")
    needed = {IMPORT_PACKAGES[i] for i in imports if i in IMPORT_PACKAGES}
    missing = sorted(pkg for pkg in needed if pkg not in reqs)
    checks.append(PublishCheck("Requirements cover the imports", bool(reqs) and not missing,
                               "requirements.txt lists every package the notebook imports." if reqs and not missing
                               else f"Missing from requirements.txt: {', '.join(missing) or 'the file'}"))
    checks.append(PublishCheck(".gitignore present", ".gitignore" in rel,
                               "Keeps data and checkpoints out of the repository." if ".gitignore" in rel
                               else ".gitignore is missing."))
    empty = [h for name, body in text.items() if name.endswith(".md") for h in empty_sections(body)]
    checks.append(PublishCheck("No empty sections", not empty, "Every section has content." if not empty
                               else "Empty: " + ", ".join(empty[:4])))
    written = [text.get(n, "") for n in ("README.md", "reports/project_report.md")]  # not data values
    placeholder = next((m.group(0) for body in written for m in [PLACEHOLDERS.search(body)] if m), None)
    checks.append(PublishCheck("No placeholder text", placeholder is None,
                               "No TODO or placeholder text." if placeholder is None else f"Found '{placeholder}'."))
    has_report = "reports/project_report.md" in rel
    checks.append(PublishCheck("Project report included", has_report,
                               "reports/project_report.md is included." if has_report else "The project report is missing."))
    return checks

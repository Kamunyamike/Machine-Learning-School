"""Portfolio Builder: turn a Dataset Workspace project into a professional, GitHub-ready artifact.

The learner writes the human parts (problem statement, findings, reflection);
everything else (dataset summary, decision and cleaning logs, EDA, modeling,
evaluation, timeline) is generated from their data and Decision Journal. The
export is an executed, self-documenting notebook plus README, figures and
reports, zipped as a repository.
"""

import logging
from typing import Any

import streamlit as st

from components import ui
from components.schema_guard import feature_notice
from components.session import db_guard, require_learner
from database import models
from services import decision_journal as dj
from services import notebook_builder as nbb
from services import portfolio as pf
from services import portfolio_analysis as pa
from services import portfolio_publish as pp
from services import project_coach as pc
from services import project_rubric as rub
from components.project_coach_ui import comparison, challenge
from components.rubric_ui import rubric_tab
from components import tracking

learner = require_learner()
sid = learner["student_id"]
FIELDS = {
    "title": ("Project title", "A specific title, e.g. 'Which water sources are linked to child diarrhoea?'", 1),
    "problem_statement": ("Problem statement", "What question does this project answer, and why does it matter?", 3),
    "audience": ("Audience", "Who would use these results? A county health team, a programme manager...", 1),
    "key_findings": ("Key findings", "What did the analysis show? Use numbers from your data.", 4),
    "limitations": ("Limitations", "What could make these results wrong or hard to generalise?", 3),
    "next_steps": ("Next steps", "What would you try next, and why?", 3),
    "what_i_learned": ("What I learned", "Which decision taught you the most, and what would you do differently?", 4),
}

ui.page_header("Portfolio Builder",
               "Turn your Dataset Workspace project into a professional project you can publish on GitHub.",
               eyebrow="Practice")
if not models.table_available(models.PORTFOLIO_TABLE):
    feature_notice(models.PORTFOLIO_TABLE)
with db_guard():
    uploads = models.get_uploads(sid)
if not uploads:
    st.info("Start in the Dataset Workspace: upload a dataset and record your decisions in the Decision Journal. "
            "Your portfolio project is built from them.")
    if st.button("Open Dataset Workspace", type="primary"):
        st.switch_page("pages/7_Dataset_Workspace.py")
    st.stop()

active = st.session_state.get("active_dataset") or {}
ids = [u["id"] for u in uploads]
default = ids.index(active["id"]) if active.get("id") in ids else 0
upload = st.selectbox("Project dataset", uploads, index=default,
                      format_func=lambda u: f"{u['filename']} ({u['rows']:,} rows)", key="pf_upload")


@st.cache_data(show_spinner=False, max_entries=4)
def _data(storage_path: str | None) -> bytes | None:
    """The stored dataset file (cached per file)."""
    if not storage_path:
        return None
    return models.download_file(models.BUCKET_WORKSPACE, storage_path)


with db_guard():
    decisions = models.get_decisions(sid, upload["id"])
    folio = models.get_portfolio(sid, upload["id"]) or {}
    predictions = models.get_predictions(sid, upload["id"])
    data = _data(upload.get("storage_path"))
tracking.track_project(sid, upload["filename"], upload["profile"], decisions, predictions, folio, upload["id"])
project = nbb.ProjectInput(upload["profile"], decisions, upload["filename"], upload["file_format"], data,
                           learner, {k: folio.get(k, "") for k in FIELDS})

# --- Readiness ---------------------------------------------------------------
checks = pf.readiness(project)
done = sum(c.done for c in checks)
ui.section(f"Readiness: {done} of {len(checks)} sections complete")
st.html(ui.progress_bar(round(100 * done / len(checks))) + "<ul class='mm-list'>" + "".join(
    f"<li style='display:block'><span class='mm-dot {'done' if c.done else ''}'></span>"
    f"<strong>{ui.esc(c.section)}</strong> <span class='mm-meta'>{ui.esc(c.detail)}</span>"
    + ("" if c.done else f"<div class='mm-meta' style='margin-left:1.1rem'>Next: {ui.esc(c.action)}</div>")
    + "</li>" for c in checks) + "</ul>")

rubric = rub.evaluate(upload["profile"], decisions, predictions, folio)
ratings = folio.get("self_assessment") or {}
tab_write, tab_rubric, tab_preview, tab_export = st.tabs(["Write", "Rubric", "Preview", "Export"])
with tab_rubric:
    rubric_tab(sid, upload["id"], rubric, ratings)

# --- Write ---------------------------------------------------------------------
with tab_write:
    st.caption("The data, decisions, charts and results are generated for you. These parts are yours: they "
               "show an employer how you think.")
    suggestions: list[str] = []
    target = next((d["choice"] for d in decisions if d["decision_type"] == "target"), None)
    if data and target:
        from services import dataset_profiler as dp

        try:
            frame = dp.read_dataset(upload["filename"], data)
            suggestions = pa.observations(frame, upload["profile"], dj.current_target(decisions),
                                          dj.task_for(upload["profile"], dj.current_target(decisions)))
        except Exception:
            suggestions = []
    with st.form("portfolio_form"):
        values: dict[str, Any] = {}
        for key, (label, help_text, rows) in FIELDS.items():
            if rows == 1:
                values[key] = st.text_input(label, value=folio.get(key, ""), placeholder=help_text)
            else:
                values[key] = st.text_area(label, value=folio.get(key, ""), placeholder=help_text,
                                           height=40 + 24 * rows)
            if key == "key_findings" and suggestions:
                st.caption("From your data (a starting point; put them in your own words):  \n"
                           + "  \n".join(f"- {s}" for s in suggestions[:4]))
        saved = st.form_submit_button("Save", type="primary",
                                      disabled=not models.table_available(models.PORTFOLIO_TABLE))
    if saved:
        with db_guard():
            models.save_portfolio(sid, upload["id"], values)
        st.session_state.pop("pf_built", None)
        st.success("Saved.")
        st.rerun()

# --- Build (shared by Preview and Export) ----------------------------------------
build_key = (f"{upload['id']}:{len(decisions)}:{max((d.get('updated_at') or '') for d in decisions) if decisions else ''}:"
             f"{folio.get('updated_at', '')}")
task = dj.task_for(upload["profile"], dj.current_target(decisions))
built: nbb.BuiltNotebook | None = None
cached = st.session_state.get("pf_built")
if cached and cached[0] == build_key:
    built = cached[1]

with tab_preview:
    if built is None:
        st.caption("Build the project to preview the README exactly as it will appear on GitHub.")
    else:
        text = pf.readme(project, built)
        figures = built.run.figures if built.run else {}
        for block in text.split("\n"):
            if block.startswith("![") and "(figures/" in block:
                name = block.split("(figures/")[1].split(".png")[0]
                if name in figures:
                    st.image(figures[name], width=640)
            else:
                st.markdown(block)

with tab_export:
    st.html(f"<div><span class='mm-label'>Project rubric</span> <strong>{rubric['score']}/100</strong> "
            f"<span class='mm-meta'>({ui.esc(rubric['level'])}"
            + ("" if ratings else "; rate yourself in the Rubric tab before you export") + ")</span></div>")
    if rubric["improvements"]:
        st.caption("Biggest gain available: " + rubric["improvements"][0]["tip"])
    evaluation = [p for p in predictions if p["challenge"] == "evaluation"]
    if not evaluation and models.table_available(models.PREDICTIONS_TABLE) and dj.current_target(decisions):
        ui.section("Before you build: predict your result")
        challenge(sid, pc.BY_KEY["evaluation"], {"profile": upload["profile"], "df": None}, decisions, predictions,
                  lambda: upload["id"])
    st.caption("Building runs your notebook from top to bottom on your data, so the notebook, README and "
               "figures carry real outputs. It takes a few seconds.")
    if not data:
        st.warning("The dataset file is not available, so the notebook cannot be run. Re-upload it in the "
                   "Dataset Workspace.")
    if st.button("Build portfolio project", type="primary", disabled=not data):
        try:
            with st.spinner("Running your notebook"):
                built = nbb.build(project, execute=True)
        except Exception as exc:  # a project-specific failure must never take the page down
            logging.getLogger("ml_mentor_ai.portfolio").exception("Portfolio build failed for upload %s", upload["id"])
            st.error(f"Building this project failed ({type(exc).__name__}: {exc}). Your work is saved. Try revising "
                     "the decision named in the message, and report it if it happens again.")
            st.stop()
        st.session_state["pf_built"] = (build_key, built)
        metrics = pf.model_metrics(built, task)
        if metrics:
            tracking.track_project(sid, upload["filename"], upload["profile"], decisions, predictions, folio,
                                   upload["id"], extra=["model_trained"])
        pending = [p for p in evaluation if not p.get("actual")]
        if metrics and pending:
            with db_guard():
                for p in pending:
                    verdict, matched, details = pc.evaluation_result(p, metrics, task)
                    models.set_prediction_result(sid, p["id"], verdict, matched, details)
        st.rerun()
    if built is not None:
        run = built.run
        if run and run.error:
            st.error(f"The notebook stopped with an error: {run.error}. The export includes the outputs up to "
                     "that cell.")
        elif run and run.missing_module:
            st.info(f"Exported without {run.missing_module} on this server: sections from modeling onwards will "
                    "show their results when you run the notebook yourself.")
        else:
            st.success(f"Built: {run.executed if run else 0} code cells ran, "
                       f"{len(run.figures) if run else 0} figures.")
        checked = next((p for p in evaluation if p.get("actual")), None)
        if checked:
            ui.section("Your prediction and the result")
            comparison(checked)
            st.caption("To complete Evaluation, add this result to your model decision's 'What happened after' "
                       "note in the Dataset Workspace, compared with the baseline.")
        include = st.checkbox("Include the data file in the repository",
                              help="Only if you have the right to share it. Never share personal data.")
        include_rubric = st.checkbox("Include the rubric report (reports/project_rubric.md)",
                                     help="Off by default: a public repository usually shows the work, not a grade.")
        zip_bytes = pf.repository(project, built, include, predictions,
                                  rub.markdown(rubric, ratings) if include_rubric else None)
        publish = pp.publish_check(zip_bytes)
        passed = sum(c.ok for c in publish)
        ui.section(f"Ready to publish: {passed} of {len(publish)} checks pass")
        st.html("<ul class='mm-list'>" + "".join(
            f"<li style='display:block'><span class='mm-dot {'done' if c.ok else 'fail'}'></span>{ui.esc(c.label)} "
            f"<span class='mm-meta'>{ui.esc(c.detail)}</span></li>" for c in publish) + "</ul>")
        stem = pf.slug(nbb.title(project))
        c1, c2, c3 = st.columns(3)
        exported = {"on_click": tracking.track_project, "args": (sid, upload["filename"], upload["profile"], decisions,
                                                                  predictions, folio, upload["id"], ["portfolio_exported"])}
        c1.download_button("Download repository (.zip)", zip_bytes, **exported,
                           file_name=f"{stem}.zip", mime="application/zip", type="primary", width="stretch")
        c2.download_button("Download notebook (.ipynb)", built.to_bytes(), file_name=f"{stem}.ipynb", **exported,
                           mime="application/x-ipynb+json", width="stretch")
        c3.download_button("Download project report (.md)", pp.project_report(project, built, predictions),
                           file_name="project_report.md",
                           mime="text/markdown", width="stretch")
        st.caption("To publish: create a new GitHub repository, upload the unzipped folder's contents, and GitHub "
                   "shows the README as the project page. You can also submit the notebook to Notebook Review.")

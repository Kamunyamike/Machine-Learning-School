"""Notebook Reviewer: upload a .ipynb, inspect what was extracted, get rubric feedback.

The notebook is parsed in memory (never executed). The original notebook and
the Markdown report are stored in Supabase Storage; the review is recorded in
notebook_reviews.
"""

import streamlit as st

from components import session
from components.errors import render_ai_notice
from components.session import db_guard, require_learner
from components import ui
from components.ui import fmt_date, render_review, render_static_analysis, service_notices
from database import models
from services import notebook_reviewer as nr
from services import progress_tracker as pt
from services import static_analysis as sa

learner = require_learner()
sid = learner["student_id"]
name = learner["student_name"]

ui.page_header("Notebook Review",
               "Upload a Jupyter notebook for static analysis and instructor feedback against a "
               "six-part rubric.", eyebrow="Practice")
service_notices(ai=True)

with st.expander("How is my notebook graded?"):
    st.markdown("\n".join(f"- **{nr.RUBRIC_LABELS[k]}** ({w}%)" for k, w in nr.RUBRIC_WEIGHTS.items()))
    st.caption("Tip: run *Restart & Run All* before uploading so outputs are included, and use "
               "markdown cells to explain your reasoning.")

uploaded = st.file_uploader("Upload a notebook (.ipynb, max 5 MB)", type=["ipynb"])

if uploaded is not None:
    raw = uploaded.getvalue()
    try:
        parsed = nr.parse_notebook(raw)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    analysis = sa.analyze_notebook(parsed)   # deterministic, instant, no AI
    ui.section("Step 1. Static analysis")
    st.caption("Computed instantly from your notebook's code and markdown (nothing is executed). "
               "These facts are sent to the AI reviewer in Step 2.")
    render_static_analysis(analysis)

    with st.expander("See what was extracted"):
        t_md, t_code, t_out = st.tabs(["Markdown", "Code", "Outputs"])
        with t_md:
            for cell in parsed.markdown_cells[:30]:
                st.caption(f"Cell {cell.index}")
                st.markdown(cell.source)
        with t_code:
            for cell in parsed.code_cells[:30]:
                st.code(cell.source, language="python")
        with t_out:
            for cell in parsed.code_cells[:30]:
                for out in cell.outputs:
                    st.text(f"[Cell {cell.index}] {out[:300]}")

    ui.section("Step 2. Instructor feedback")
    retry = st.session_state.pop("review_retry", False)
    if st.button("Get feedback", type="primary") or retry:
        with st.spinner("Reviewing your notebook"):
            report = nr.review_notebook(parsed, analysis)
            report_md = nr.report_markdown(uploaded.name, report, name, sid)
            with db_guard():
                row = models.save_review(sid, uploaded.name, report["score"], report,
                                         notebook_bytes=raw, report_text=report_md)
                new_level = pt.refresh_level(sid)
        if new_level:
            session.set_level(new_level)
            st.toast(f"Level updated: you are now {new_level}.")
        st.session_state["last_review"] = (row["id"], uploaded.name, report, report_md)

last = st.session_state.get("last_review")
if last:
    review_id, fname, report, report_md = last
    ui.section(f"Feedback: {fname}")
    if report.get("ai_error"):
        if render_ai_notice(report["ai_error"], key=f"retry_review_{review_id}",
                            retry_label="Retry AI review") and uploaded is not None:
            st.session_state["review_retry"] = True
            st.rerun()
        if uploaded is None:
            st.caption("Upload the notebook again to retry the AI review.")
    render_review(report, key=f"current_{review_id}")
    st.download_button("Download report (.md)", report_md.encode("utf-8"),
                       file_name=f"{fname.rsplit('.', 1)[0]}_review.md", mime="text/markdown")

with db_guard():
    past = models.get_reviews(sid)
if past:
    ui.section("Past reviews")
    for r in past:
        with st.expander(f"{r['filename']}  ({r['score']}/100, {fmt_date(r['created_at'], True)})"):
            render_review(r["feedback"], key=f"past_{r['id']}")
            cols = st.columns(2)
            for col, (bucket, key, label, fname, mime) in zip(cols, [
                (models.BUCKET_REPORTS, "report_path", "report", f"{r['filename'].rsplit('.', 1)[0]}_review.md",
                 "text/markdown"),
                (models.BUCKET_NOTEBOOKS, "notebook_path", "notebook", r["filename"],
                 "application/x-ipynb+json"),
            ]):
                if not r.get(key):
                    continue
                state_key = f"file_{bucket}_{r['id']}"
                if col.button(f"Prepare {label} download", key=f"prep_{state_key}"):
                    with db_guard():
                        st.session_state[state_key] = models.download_file(bucket, r[key])
                if st.session_state.get(state_key):
                    col.download_button(f"Download {label}", st.session_state[state_key],
                                        file_name=fname, mime=mime, key=f"dl_{state_key}")

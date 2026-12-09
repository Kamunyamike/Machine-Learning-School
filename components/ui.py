"""Shared UI helpers: styling, notices and reusable widgets."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from database.supabase_client import is_demo_mode
from services.notebook_reviewer import RUBRIC_LABELS
from services.openai_client import ai_available

BRAND = "#4F46E5"

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.mm-hero h1 {margin-bottom: 0; font-size: 2.2rem;}
.mm-hero p {color: #6B7280; font-size: 1.05rem; margin-top: .25rem;}
.mm-muted {color: #6B7280; font-size: .9rem;}
.mm-pill {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem;
          background: rgba(79,70,229,.12); color: #4338CA; margin: 0 6px 4px 0;}
.mm-badge {text-align: center; border-radius: 12px; padding: .8rem .4rem;
           border: 1px solid rgba(128,128,128,.25); height: 100%;}
.mm-badge .icon {font-size: 2rem;}
.mm-badge.locked {opacity: .35; filter: grayscale(1);}
.mm-score {font-size: 3rem; font-weight: 700; line-height: 1; color: #4F46E5;}
[data-testid="stHeaderActionElements"] {display: none;}
</style>
"""


def inject_css() -> None:
    """Inject the shared ML Mentor AI stylesheet into the current page."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str = "") -> None:
    """Page title block with an optional subtitle."""
    st.markdown(f"<div class='mm-hero'><h1>{title}</h1><p>{subtitle}</p></div>",
                unsafe_allow_html=True)


def fmt_date(ts: str | None, with_time: bool = False) -> str:
    """Format a Supabase ISO timestamp for display."""
    if not ts:
        return ""
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return str(ts)[:16]
    return dt.strftime("%d %b %Y, %H:%M UTC" if with_time else "%d %b %Y")


def service_notices(ai: bool = False) -> None:
    """Tell the learner when we're running without Supabase or OpenAI."""
    if is_demo_mode():
        st.warning("**Demo mode:** Supabase isn't configured, so your progress is kept in "
                   "memory and will be lost when the app restarts. Add `SUPABASE_URL` and "
                   "`SUPABASE_KEY` to the app secrets to save it permanently.", icon="🧪")
    if ai and not ai_available():
        st.info("**Offline AI mode:** no `OPENAI_API_KEY` is configured, so the instructor "
                "teaches from the built-in curriculum and reviews use automated checks.", icon="🔌")


def open_lesson(lesson: dict[str, Any]) -> None:
    """Jump to a lesson on the Learning Paths page (and mark it in progress)."""
    from components.session import db_guard
    from services import progress_tracker as pt

    name = st.session_state.get("student_name")
    if name:
        with db_guard():
            pt.start_lesson(name, lesson["id"])
    st.session_state["lp_path"] = lesson["path_id"]
    st.session_state["lp_lesson"] = lesson["id"]
    st.switch_page("pages/2_Learning_Paths.py")


def rubric_chart(rubric: dict[str, int]) -> go.Figure:
    """Radar chart of the six rubric scores (0-100)."""
    labels = [RUBRIC_LABELS[k] for k in rubric]
    values = list(rubric.values())
    fig = go.Figure(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1],
                                    fill="toself", line_color=BRAND, name="Score"))
    fig.update_layout(polar={"radialaxis": {"range": [0, 100]}}, showlegend=False,
                      margin={"l": 40, "r": 40, "t": 20, "b": 20}, height=320)
    return fig


def render_review(report: dict[str, Any], key: str) -> None:
    """Full feedback report: score, rubric radar, strengths, weaknesses, next lesson."""
    from services import curriculum_manager as cm

    if report.get("note"):
        st.warning(report["note"])
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("<div class='mm-muted'>Notebook Score</div>"
                    f"<div class='mm-score'>{report['score']}"
                    "<span style='font-size:1.2rem'>/100</span></div>", unsafe_allow_html=True)
        st.caption("AI instructor review" if report.get("mode") == "ai"
                   else "Automated checks (offline)")
        for k, v in report["rubric"].items():
            st.progress(v / 100, text=f"{RUBRIC_LABELS[k]}: {v}")
    with right:
        st.plotly_chart(rubric_chart(report["rubric"]), key=f"radar_{key}")
    if report.get("summary"):
        st.markdown(f"> {report['summary']}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ✅ Strengths")
        for s in report.get("strengths", []):
            st.markdown(f"- {s}")
    with c2:
        st.markdown("#### 🔧 Areas for Improvement")
        for w in report.get("weaknesses", []):
            st.markdown(f"- {w}")
    if report.get("recommended_topics"):
        st.markdown("#### 📚 Recommended Topics")
        st.markdown(" ".join(f"<span class='mm-pill'>{t}</span>"
                             for t in report["recommended_topics"]), unsafe_allow_html=True)
    nxt = report.get("recommended_next_lesson")
    if nxt:
        st.markdown(f"#### ➡️ Recommended next lesson: **{nxt['title']}** · {nxt['path_title']}")
        lesson = cm.get_lesson(nxt["id"])
        if lesson and st.button("Open this lesson", key=f"open_next_{key}", type="primary"):
            open_lesson(lesson)


WORKFLOW_LABELS = {
    "data_loading": "Load data", "data_inspection": "Inspect data", "missing_values": "Missing values",
    "duplicates": "Duplicates", "outliers": "Outliers", "category_cleaning": "Clean categories",
    "encoding": "Encoding", "scaling": "Scaling", "train_test_split": "Train/test split",
    "model_training": "Model training", "evaluation": "Evaluation metrics",
    "visualization": "Visualisations", "cross_validation": "Cross-validation (bonus)",
    "pipeline": "Pipeline (bonus)",
}


def render_static_analysis(analysis: dict[str, Any]) -> None:
    """Deterministic notebook facts: structure metrics, workflow checklist, risks."""
    s, d, w, r = analysis["structure"], analysis["documentation"], analysis["workflow"], analysis["risks"]
    cov = analysis["workflow_coverage"]
    m = st.columns(6)
    m[0].metric("Markdown cells", s["markdown_cells"])
    m[1].metric("Code cells", s["code_cells"])
    m[2].metric("Lines of code", s["lines_of_code"])
    m[3].metric("Plots", w["visualization"]["plot_calls"] or w["visualization"]["image_outputs"])
    m[4].metric("Cells with errors", s["cells_with_errors"])
    m[5].metric("Workflow coverage", f"{cov['steps_detected']}/{cov['steps_total']}")

    items = []
    for key, label in WORKFLOW_LABELS.items():
        step = w[key]
        detail = ""
        if key == "train_test_split" and step["detected"]:
            bits = [f"test_size={step['test_size']}" if step["test_size"] is not None else "",
                    "stratified" if step["stratified"] else "not stratified",
                    "random_state set" if step["random_state"] else "no random_state"]
            detail = ", ".join(b for b in bits if b)
        elif key == "model_training" and step["detected"]:
            detail = ", ".join(step["estimators"]) or f"{step['fit_calls']} .fit() call(s)"
        elif key == "evaluation" and step["detected"]:
            detail = ", ".join(step["metrics"])
        elif key == "visualization" and step["detected"]:
            detail = ", ".join(step["libraries"])
        cells = f"cell {', '.join(map(str, step['cells'][:5]))}" if step["cells"] else ""
        extra = " · ".join(x for x in (detail, cells) if x)
        items.append(f"{'✅' if step['detected'] else '⬜'} **{label}**"
                     + (f" <span class='mm-muted'>({extra})</span>" if extra else ""))
    half = (len(items) + 1) // 2
    c1, c2 = st.columns(2)
    c1.markdown("  \n".join(items[:half]), unsafe_allow_html=True)
    c2.markdown("  \n".join(items[half:]), unsafe_allow_html=True)

    notes = []
    if not d["has_title"]:
        notes.append("No title: start with a `# Title` markdown cell.")
    if not d["has_conclusion"]:
        notes.append("No conclusion or findings section detected.")
    if r["unexecuted_code_cells"]:
        notes.append(f"{r['unexecuted_code_cells']} code cell(s) were never run.")
    if r["unparsed_cells"]:
        notes.append(f"Cells {r['unparsed_cells']} contain invalid Python, so text matching was used.")
    if r["possible_leakage"]:
        st.error(f"⚠️ Possible data leakage: {r['leakage_detail']}")
    for n in notes:
        st.caption(f"• {n}")

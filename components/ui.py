"""Shared UI building blocks. Minimal, typographic, theme-aware, no emojis.

All colours come from CSS variables set by components/theme_manager.py, so
every helper works in both the Dark Blue and Light themes. Any text that can
come from a learner (file names, dataset values) is HTML-escaped.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import theme_manager as tm
from database.supabase_client import credential_status, is_demo_mode
from services.notebook_reviewer import RUBRIC_LABELS
from services.openai_client import ai_available

esc = html.escape


# ---------------------------------------------------------------------------
# Layout primitives
# ---------------------------------------------------------------------------

def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """Page title with an optional small eyebrow line above and a subtitle below."""
    parts = []
    if eyebrow:
        parts.append(f"<div class='mm-eyebrow'>{esc(eyebrow)}</div>")
    parts.append(f"<h1 class='mm-title'>{esc(title)}</h1>")
    if subtitle:
        parts.append(f"<p class='mm-subtitle'>{esc(subtitle)}</p>")
    else:
        parts.append("<div style='height:1.2rem'></div>")
    st.html("".join(parts))


def section(title: str) -> None:
    """Small uppercase section label."""
    st.html(f"<div class='mm-section'>{esc(title)}</div>")


def progress_bar(pct: float) -> str:
    """Thin accent progress bar (HTML)."""
    pct = max(0.0, min(100.0, float(pct)))
    return f"<div class='mm-bar'><span style='width:{pct:.0f}%'></span></div>"


def stat_card(label: str, value: Any, sub: str = "", pct: float | None = None) -> str:
    """HTML for a dashboard number card."""
    bar = progress_bar(pct) if pct is not None else ""
    sub_html = f"<div class='mm-meta'>{esc(sub)}</div>" if sub else ""
    return (f"<div class='mm-card'><div class='mm-label'>{esc(label)}</div>"
            f"<div class='mm-value'>{esc(str(value))}</div>{bar}{sub_html}</div>")


def card(title: str, body: str = "", label: str = "", body_is_html: bool = False) -> str:
    """HTML for a content card with an optional label, title and body text."""
    label_html = f"<div class='mm-label'>{esc(label)}</div>" if label else ""
    body_html = body if body_is_html else f"<p>{esc(body)}</p>"
    return f"<div class='mm-card'>{label_html}<h4>{esc(title)}</h4>{body_html}</div>"


def render_cards(cards: list[str]) -> None:
    """Render HTML cards in equal-width columns."""
    for col, html_card in zip(st.columns(len(cards)), cards):
        col.html(html_card)


def item_list(rows: Iterable[tuple[str, str]], dot: str | None = None) -> str:
    """HTML list of (text, right-aligned meta) rows."""
    items = []
    for text, meta in rows:
        d = f"<span class='mm-dot {dot}'></span>" if dot is not None else ""
        items.append(f"<li><span>{d}{esc(text)}</span><span class='mm-meta'>{esc(meta)}</span></li>")
    return "<ul class='mm-list'>" + "".join(items) + "</ul>"


def status_label(status: str) -> str:
    """Lesson status as a coloured dot + word: completed / in progress / not started."""
    cls = {"completed": "done", "in progress": "active"}.get(status, "")
    return f"<span class='mm-dot {cls}'></span><span class='mm-meta'>{esc(status.capitalize())}</span>"


# ---------------------------------------------------------------------------
# Data display
# ---------------------------------------------------------------------------

def table_html(df: pd.DataFrame, max_rows: int = 50, index: bool = False) -> str:
    """Theme-aware HTML table (escaped). Numbers right-aligned, missing values muted."""
    data = df.head(max_rows)
    if index:
        data = data.reset_index()
    head = "".join(f"<th>{esc(str(c))}</th>" for c in data.columns)
    rows = []
    for _, row in data.iterrows():
        cells = []
        for value in row:
            if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
                cells.append("<td class='null'>null</td>")
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                text = f"{value:,.4g}" if isinstance(value, float) else f"{value:,}"
                cells.append(f"<td class='num'>{esc(text)}</td>")
            else:
                cells.append(f"<td>{esc(str(value))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f"<div class='mm-table-wrap'><table class='mm-table'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>")


def table(df: pd.DataFrame, max_rows: int = 50, index: bool = False) -> None:
    """Render a DataFrame as a themed HTML table."""
    st.html(table_html(df, max_rows, index))


def chart(fig: go.Figure, key: str) -> None:
    """Render a Plotly figure styled for the active theme."""
    st.plotly_chart(tm.style_figure(fig), key=key, theme=None,
                    config={"displaylogo": False, "displayModeBar": False})


def fmt_date(ts: str | None, with_time: bool = False) -> str:
    """Format a Supabase ISO timestamp for display."""
    if not ts:
        return ""
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return str(ts)[:16]
    return dt.strftime("%d %b %Y, %H:%M UTC" if with_time else "%d %b %Y")


# ---------------------------------------------------------------------------
# Notices & navigation helpers
# ---------------------------------------------------------------------------

def service_notices(ai: bool = False) -> None:
    """Quiet notices when running without Supabase or OpenAI."""
    if is_demo_mode():
        status = credential_status()
        if not status["url_set"] and not status["key_set"]:
            st.caption("Supabase credentials missing. Running in demo mode: progress is kept in memory "
                       "until the app restarts. Add SUPABASE_URL and SUPABASE_KEY to the app secrets.")
        else:
            st.caption("Supabase credentials incomplete: " + " ".join(status["problems"])
                       + " Running in demo mode until this is fixed.")
    else:
        problems = credential_status()["problems"]
        if problems:
            st.warning("Supabase configuration problem: " + " ".join(problems)
                       + " Open Settings, System Diagnostics for details.")
    if ai and not ai_available():
        st.caption("Offline AI mode. No OPENAI_API_KEY is configured, so the instructor teaches "
                   "from the built-in curriculum and reviews use static analysis only.")


def open_lesson(lesson: dict[str, Any]) -> None:
    """Jump to a lesson on the Learning Paths page (and mark it in progress)."""
    from components.session import db_guard
    from services import progress_tracker as pt

    sid = st.session_state.get("student_id")
    if sid:
        with db_guard():
            pt.start_lesson(sid, lesson["id"])
    st.session_state["lp_path"] = lesson["path_id"]
    st.session_state["lp_lesson"] = lesson["id"]
    st.switch_page("pages/2_Learning_Paths.py")


# ---------------------------------------------------------------------------
# Notebook review rendering
# ---------------------------------------------------------------------------

def rubric_chart(rubric: dict[str, int]) -> go.Figure:
    """Radar chart of the six rubric scores (0-100)."""
    labels = [RUBRIC_LABELS[k] for k in rubric]
    values = list(rubric.values())
    t = tm.current_theme()
    fig = go.Figure(go.Scatterpolar(r=values + values[:1], theta=labels + labels[:1], fill="toself",
                                    line_color=t.accent, fillcolor=t.accent_soft, name="Score"))
    fig.update_layout(polar={"radialaxis": {"range": [0, 100]}}, showlegend=False,
                      margin={"l": 40, "r": 40, "t": 20, "b": 20}, height=320)
    return fig


def render_review(report: dict[str, Any], key: str) -> None:
    """Full feedback report: score, rubric, strengths, weaknesses, next lesson."""
    from services import curriculum_manager as cm

    if report.get("note"):
        if report.get("ai_error"):
            st.caption(report["note"])  # the full AI notice is shown by the page
        else:
            st.warning(report["note"])
    left, right = st.columns([1, 1.4])
    with left:
        source = "AI instructor review" if report.get("mode") == "ai" else "Static analysis (offline)"
        st.html(f"<div class='mm-label'>Notebook score</div>"
                f"<div class='mm-score'>{report['score']}<small> / 100</small></div>"
                f"<div class='mm-meta' style='margin:.4rem 0 1rem'>{source}</div>")
        for k, v in report["rubric"].items():
            st.progress(v / 100, text=f"{RUBRIC_LABELS[k]}  {v}")
    with right:
        chart(rubric_chart(report["rubric"]), key=f"radar_{key}")
    if report.get("summary"):
        st.markdown(report["summary"])
    c1, c2 = st.columns(2)
    with c1:
        section("Strengths")
        st.markdown("\n".join(f"- {s}" for s in report.get("strengths", [])))
    with c2:
        section("Areas for improvement")
        st.markdown("\n".join(f"- {w}" for w in report.get("weaknesses", [])))
    if report.get("recommended_topics"):
        section("Recommended topics")
        st.markdown(" · ".join(report["recommended_topics"]))
    nxt = report.get("recommended_next_lesson")
    if nxt:
        section("Recommended next lesson")
        a, b = st.columns([4, 1])
        a.markdown(f"**{nxt['title']}**  \n<span class='mm-meta'>{esc(nxt['path_title'])}</span>",
                   unsafe_allow_html=True)
        lesson = cm.get_lesson(nxt["id"])
        if lesson and b.button("Open lesson", key=f"open_next_{key}", type="primary", width="stretch"):
            open_lesson(lesson)


WORKFLOW_LABELS = {
    "data_loading": "Load data", "data_inspection": "Inspect data", "missing_values": "Missing values",
    "duplicates": "Duplicates", "outliers": "Outliers", "category_cleaning": "Clean categories",
    "encoding": "Encoding", "scaling": "Scaling", "train_test_split": "Train/test split",
    "model_training": "Model training", "evaluation": "Evaluation metrics",
    "visualization": "Visualisations", "cross_validation": "Cross-validation (optional)",
    "pipeline": "Pipeline (optional)",
}


def _step_detail(key: str, step: dict[str, Any]) -> str:
    if not step["detected"]:
        return ""
    if key == "train_test_split":
        bits = [f"test_size={step['test_size']}" if step["test_size"] is not None else "",
                "stratified" if step["stratified"] else "not stratified",
                "random_state set" if step["random_state"] else "no random_state"]
        return ", ".join(b for b in bits if b)
    if key == "model_training":
        return ", ".join(step["estimators"]) or f"{step['fit_calls']} fit call(s)"
    if key == "evaluation":
        return ", ".join(step["metrics"])
    if key == "visualization":
        return ", ".join(step["libraries"])
    return ""


def render_static_analysis(analysis: dict[str, Any]) -> None:
    """Deterministic notebook facts: structure metrics, workflow checklist, risks."""
    s, d, w, r = analysis["structure"], analysis["documentation"], analysis["workflow"], analysis["risks"]
    cov = analysis["workflow_coverage"]
    plots = w["visualization"]["plot_calls"] or w["visualization"]["image_outputs"]
    render_cards([stat_card("Markdown cells", s["markdown_cells"]), stat_card("Code cells", s["code_cells"]),
                  stat_card("Lines of code", s["lines_of_code"]), stat_card("Plots", plots),
                  stat_card("Errors", s["cells_with_errors"]),
                  stat_card("Workflow", f"{cov['steps_detected']}/{cov['steps_total']}",
                            pct=100 * cov["steps_detected"] / cov["steps_total"])])
    rows = []
    for key, label in WORKFLOW_LABELS.items():
        step = w[key]
        detail = _step_detail(key, step)
        cells = f"cell {', '.join(map(str, step['cells'][:5]))}" if step["cells"] else ""
        meta = " · ".join(x for x in (detail, cells) if x) or ("" if step["detected"] else "not found")
        dot = "done" if step["detected"] else ""
        rows.append(f"<li><span><span class='mm-dot {dot}'></span>{esc(label)}</span>"
                    f"<span class='mm-meta'>{esc(meta)}</span></li>")
    half = (len(rows) + 1) // 2
    c1, c2 = st.columns(2)
    c1.html("<ul class='mm-list'>" + "".join(rows[:half]) + "</ul>")
    c2.html("<ul class='mm-list'>" + "".join(rows[half:]) + "</ul>")
    if r["possible_leakage"]:
        st.error(f"Possible data leakage: {r['leakage_detail']}")
    notes = []
    if not d["has_title"]:
        notes.append("No title. Start with a `# Title` markdown cell.")
    if not d["has_conclusion"]:
        notes.append("No conclusion or findings section detected.")
    if r["unexecuted_code_cells"]:
        notes.append(f"{r['unexecuted_code_cells']} code cell(s) were never run.")
    if r["unparsed_cells"]:
        notes.append(f"Cells {r['unparsed_cells']} are not valid Python; text matching was used.")
    for n in notes:
        st.caption(n)

"""Plotly figures for the progress tracker.

Every function takes the summary from ``progress_tracker.get_summary()`` and
returns a ``plotly.graph_objects.Figure``, or ``None`` when there is nothing to
plot yet (the page then shows a short hint instead). Colours here are only
placeholders: components.theme_manager.style_figure maps them to the theme.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BRAND = "#4f8cff"
SKY = "#64b5f6"
GREEN = "#2ea043"
LAYOUT: dict[str, Any] = {"height": 340, "margin": {"l": 0, "r": 10, "t": 40, "b": 0}}


def completion_by_path(summary: dict[str, Any]) -> go.Figure:
    """Horizontal bars: % of lessons completed in each learning path."""
    df = pd.DataFrame([{"Path": p['title'], "Completion %": p["pct"],
                        "Lessons": f"{p['completed']}/{p['total']}"}
                       for p in summary["paths"].values()])
    fig = px.bar(df, x="Completion %", y="Path", orientation="h", text="Lessons",
                 range_x=[0, 100], title="Completion by learning path",
                 color_discrete_sequence=[BRAND])
    fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": df["Path"][::-1]},
                      yaxis_title=None, **LAYOUT)
    return fig


def module_completion(path_progress: dict[str, Any]) -> go.Figure:
    """Bars for each module of one path (from curriculum_manager.path_progress)."""
    df = pd.DataFrame([{"Module": f"M{m['number']} {m['module']}", "Completion %": m["pct"],
                        "Lessons": f"{m['completed']}/{m['total']}"} for m in path_progress["modules"]])
    fig = px.bar(df, x="Completion %", y="Module", orientation="h", text="Lessons",
                 range_x=[0, 100], title=f"{path_progress['title']}: modules",
                 color_discrete_sequence=[BRAND])
    fig.update_layout(yaxis={"categoryorder": "array", "categoryarray": df["Module"][::-1]},
                      yaxis_title=None, **{**LAYOUT, "height": 120 + 30 * len(df)})
    return fig


def activity_timeline(summary: dict[str, Any]) -> go.Figure | None:
    """Cumulative lessons completed by day."""
    done = [r for r in summary["progress_rows"] if r["status"] == "completed"]
    if not done:
        return None
    df = pd.DataFrame(done)
    df["date"] = pd.to_datetime(df["updated_at"], utc=True, format="ISO8601").dt.date.astype(str)
    daily = df.groupby("date").size().rename("lessons").reset_index()
    daily["cumulative"] = daily["lessons"].cumsum()
    fig = px.bar(daily, x="date", y="cumulative", text="lessons",
                 title="Lessons completed over time (labels = lessons that day)",
                 color_discrete_sequence=[BRAND])
    fig.update_layout(yaxis_title="Total lessons", xaxis_title=None, xaxis_type="category", **LAYOUT)
    return fig


def skills_developed(summary: dict[str, Any], top: int = 10) -> go.Figure | None:
    """Lessons completed per skill tag."""
    if not summary["skills"]:
        return None
    df = pd.DataFrame({"Skill": list(summary["skills"]),
                       "Lessons": list(summary["skills"].values())}).head(top)
    fig = px.bar(df, x="Lessons", y="Skill", orientation="h",
                 title="Skills developed (lessons per skill)", color_discrete_sequence=[SKY])
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None,
                      **{**LAYOUT, "height": min(340, 110 + 34 * len(df))})
    return fig


def review_scores(summary: dict[str, Any]) -> go.Figure | None:
    """Notebook review scores in submission order."""
    if not summary["reviews"]:
        return None
    df = pd.DataFrame(summary["reviews"])[::-1].reset_index(drop=True)
    df["Submission"] = df.index + 1
    fig = px.line(df, x="Submission", y="score", markers=True, range_y=[0, 100],
                  hover_data=["filename"], title="Notebook review scores",
                  color_discrete_sequence=[GREEN])
    fig.update_layout(yaxis_title="Score", **LAYOUT)
    return fig


def activity_mix(summary: dict[str, Any]) -> go.Figure:
    """Lessons, datasets and notebook submissions side by side."""
    df = pd.DataFrame({"Activity": ["Lessons completed", "Datasets generated", "Notebooks reviewed"],
                       "Count": [summary["lessons_completed"], summary["datasets_generated"],
                                 summary["notebooks_reviewed"]]})
    fig = px.bar(df, x="Activity", y="Count", text="Count", title="Learning activity",
                 color="Activity", color_discrete_sequence=[BRAND, SKY, GREEN])
    fig.update_layout(showlegend=False, xaxis_title=None, **{**LAYOUT, "height": 300})
    return fig

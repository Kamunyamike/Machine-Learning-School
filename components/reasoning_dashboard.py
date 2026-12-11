"""My Progress: the Reasoning Growth Dashboard.

Answers three questions from the learner's own data, computed locally
(services/reasoning_analytics.py): is my reasoning improving, which reasoning
category is weakest, and which decisions do I revise most? Also shows journal
quality and how well the learner's predictions matched the mentor and the data.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import theme_manager as tm
from components import ui
from services import reasoning_analytics as ra
from services import reflection_scoring as rs


def render(decisions: list[dict[str, Any]], profiles: dict[int, dict[str, Any]],
           predictions: list[dict[str, Any]]) -> None:
    """The dashboard (nothing is shown until the learner has recorded a decision)."""
    if not decisions:
        return
    g = ra.growth(decisions, profiles, predictions)
    t = tm.current_theme()
    ui.section("Reasoning growth")
    pred = g["predictions"]
    ui.render_cards([
        ui.stat_card("Average reasoning", f"{g['average']}/100", rs.level(g["average"]), pct=g["average"]),
        (ui.stat_card("Trend", "Too early", f"Record {ra.MIN_FOR_TREND} or more decisions")
         if g["trend"]["change"] is None else
         ui.stat_card("Trend", f"{g['trend']['change']:+d} points", g["trend"]["verdict"])),
        ui.stat_card("Journal quality", f"{g['journal']['score']}/100",
                     f"{g['count']} decisions recorded", pct=g["journal"]["score"]),
        ui.stat_card("Predictions", str(pred["count"]),
                     (f"{pred['agreement']}% agreed with the mentor" if pred["agreement"] is not None
                      else "Make predictions in the Project Coach")),
    ])
    st.html("<ul class='mm-list'>" + "".join(
        f"<li style='display:block'><strong>{ui.esc(q)}</strong><div style='margin-top:.2rem'>{ui.esc(a)}</div></li>"
        for q, a in ra.answers(g)) + "</ul>")

    left, right = st.columns([3, 2], gap="large")
    with left:
        series = pd.DataFrame(g["series"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series["n"], y=series["score"], mode="markers", name="Each decision",
                                 marker={"color": t.muted, "size": 7}, customdata=series[["type"]],
                                 hovertemplate="Decision %{x}: %{customdata[0]}<br>Score %{y}<extra></extra>"))
        fig.add_trace(go.Scatter(x=series["n"], y=series["rolling"], mode="lines", name="Average of last 3",
                                 line={"color": t.accent, "width": 3}))
        fig.update_layout(height=260, margin={"l": 0, "r": 10, "t": 30, "b": 0}, title="Reasoning score over time",
                          yaxis={"range": [0, 100], "title": None}, xaxis={"title": "Decision number", "dtick": 1},
                          legend={"orientation": "h", "y": -0.3}, meta={"keep_colors": True})
        ui.chart(fig, key="growth_trend")
    with right:
        crit = g["reason_criteria"]
        colors = [t.warning if k == g["weakest"] else t.accent for k in crit]
        fig = go.Figure(go.Bar(x=list(crit.values()), y=[rs.REASON_CRITERIA[k] for k in crit], orientation="h",
                               marker_color=colors, hovertemplate="%{y}: %{x:.2f} of 3<extra></extra>"))
        fig.update_layout(height=260, margin={"l": 0, "r": 10, "t": 30, "b": 0}, title="Reasoning by category (0 to 3)",
                          xaxis={"range": [0, 3]}, yaxis={"autorange": "reversed"}, meta={"keep_colors": True})
        ui.chart(fig, key="growth_criteria")

    left, right = st.columns([3, 2], gap="large")
    with left:
        revised = [r for r in g["revisions"] if r["total"]]
        if revised:
            fig = go.Figure([go.Bar(name="Changed choice", y=[r["label"] for r in revised],
                                    x=[r["choice_changes"] for r in revised], orientation="h", marker_color=t.accent),
                             go.Bar(name="Rewrote reason", y=[r["label"] for r in revised],
                                    x=[r["reason_rewrites"] for r in revised], orientation="h", marker_color=t.success)])
            fig.update_layout(barmode="stack", height=60 + 40 * len(revised), title="Most revised decisions",
                              margin={"l": 0, "r": 10, "t": 30, "b": 0}, yaxis={"autorange": "reversed"},
                              legend={"orientation": "h", "y": -0.4}, xaxis={"dtick": 1}, meta={"keep_colors": True})
            ui.chart(fig, key="growth_revisions")
        else:
            st.caption("No revisions yet. When new evidence changes your mind, record the new choice and why.")
    with right:
        comp = g["journal"]["components"]
        st.html("<span class='mm-label'>Journal quality</span>" + "".join(
            f"<div style='margin:.45rem 0'><div class='mm-meta'>{ui.esc(k)}: {v}/100</div>{ui.progress_bar(v)}</div>"
            for k, v in comp.items()))
        if g["weakest_note_label"]:
            st.caption(f"Your notes on what happened are weakest on {g['weakest_note_label'].lower()}.")
    st.caption("Computed on this device from your Decision Journal with a transparent rubric; no AI is involved.")

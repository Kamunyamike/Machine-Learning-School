"""Settings > Project Analytics: the project completion funnel, the primary product KPI.

Shows where learners stop between uploading a dataset and exporting a portfolio project.
Aggregate counts only: no names or Student IDs are shown or exported. When the secret
ANALYTICS_PASSWORD is set, the page asks for it first.
"""

from __future__ import annotations

import hmac

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import theme_manager as tm
from components import ui
from components.schema_guard import feature_notice
from components.session import db_guard
from database import models
from services import completion_analytics as ca
from services.runtime_config import read_setting

PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "All time": None}
SOURCES = {"All datasets": "all", "Own data": "own", "Sample dataset": "sample", "Dataset Lab": "dataset_lab"}

ui.page_header("Project Analytics", "Where do learners stop between uploading a dataset and exporting a "
               "portfolio project? Aggregate counts only.", eyebrow="Settings")

password = read_setting("ANALYTICS_PASSWORD")
if password and not st.session_state.get("analytics_unlocked"):
    entered = st.text_input("Analytics password", type="password")
    if st.button("Open analytics", type="primary"):
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state["analytics_unlocked"] = True
            st.rerun()
        st.error("That password is not correct.")
    st.stop()

if not models.table_available(models.EVENTS_TABLE):
    feature_notice(models.EVENTS_TABLE)
    st.stop()

c1, c2, c3 = st.columns([1.4, 1, 1.2], vertical_alignment="bottom")
period = c1.segmented_control("Projects started", list(PERIODS), default="Last 30 days", key="pa_period") or "All time"
src = c2.selectbox("Dataset", list(SOURCES), key="pa_source")
backfilled = c3.checkbox("Include projects from before tracking", key="pa_backfilled",
                         help="Projects started before this release, reconstructed from saved work. Their "
                              "timings are unknown, so they never count towards time-to-complete.")
with db_guard():
    events = models.get_events()
f = ca.funnel(events, PERIODS[period], SOURCES[src], backfilled)

st.html(f"<div style='font-size:1.05rem;margin:.6rem 0 .2rem'>{ui.esc(ca.headline(f))}</div>")
hours = f["median_hours_to_export"]
ui.render_cards([
    ui.stat_card("Completion rate", f"{f['completion_rate']:g}%", "projects that reached a portfolio export",
                 pct=f["completion_rate"]),
    ui.stat_card("Projects started", f"{f['started']:,}", f"by {f['learners']:,} learner{'s' if f['learners'] != 1 else ''}"),
    ui.stat_card("Active in the last 7 days", f"{f['active_7d']:,}", "projects with a new milestone"),
    ui.stat_card("Median time to export", ca.duration(hours), "from upload to export"),
])

if f["started"]:
    t = tm.current_theme()
    steps = f["steps"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        fig = go.Figure(go.Funnel(y=[s["label"] for s in steps], x=[s["reached"] for s in steps],
                                  textinfo="value+percent initial", marker={"color": t.accent},
                                  connector={"line": {"color": t.border}}))
        fig.update_layout(title="Completion funnel", height=380, margin={"l": 0, "r": 10, "t": 40, "b": 0},
                          meta={"keep_colors": True})
        ui.chart(fig, key="pa_funnel")
    with right:
        stopped = steps[:-1]
        if not any(s["stopped_here"] for s in stopped):
            st.caption("No project has stopped yet: every project in this period reached a portfolio export.")
        else:
            colors = [t.warning if f["biggest_drop"] and s["label"] == f["biggest_drop"]["from"] else t.muted
                      for s in stopped]
            fig = go.Figure(go.Bar(x=[s["stopped_here"] for s in stopped], y=[s["label"] for s in stopped],
                                   orientation="h", marker_color=colors,
                                   hovertemplate="Stopped after %{y}: %{x}<extra></extra>"))
            fig.update_layout(title="Where projects stopped (furthest milestone)", height=380,
                              margin={"l": 0, "r": 10, "t": 40, "b": 0}, yaxis={"autorange": "reversed"},
                              xaxis={"dtick": 1 if max(s["stopped_here"] for s in stopped) < 10 else None},
                              meta={"keep_colors": True})
            ui.chart(fig, key="pa_stopped")
    ui.table(pd.DataFrame([{
        "Milestone": s["label"], "Projects": s["reached"], "% of started": f"{s['pct']:g}%",
        "From previous": "" if s["conversion"] is None else f"{s['conversion']:g}%",
        "Stopped here": s["stopped_here"] if s["key"] != "portfolio_exported" else "",
        "Median time from upload": "" if s["median_hours"] is None else ca.duration(s["median_hours"])}
        for s in steps]))
    if f["skipped_steps"]:
        st.caption(f"{f['skipped_steps']} milestone(s) were skipped by projects that reached a later one (for example "
                   "exporting before finishing cleaning), so a later step can be higher than an earlier one.")
    st.download_button("Download funnel (.csv)", ca.csv(f), file_name="project_completion_funnel.csv",
                       mime="text/csv")
else:
    st.caption("No projects in this period. Projects appear here as soon as a learner opens a dataset in the "
               "Dataset Workspace.")

with st.expander("How each milestone is measured"):
    st.markdown("""
| Milestone | Recorded when |
|---|---|
| Dataset uploaded | A dataset (own file, the sample, or a Dataset Lab dataset) is opened in the Dataset Workspace |
| Roadmap generated | Its project roadmap is shown (at the same time, on the same page) |
| Cleaning completed | Every column with missing values has a decision, and duplicates have one |
| EDA completed | Both EDA predictions are made in the Project Coach, or key findings are written |
| Feature engineering completed | Every categorical column has an encoding decision, and scaling is decided |
| Model trained | The Portfolio Builder's notebook run trained the model, or the learner recorded the model's result with a number |
| Portfolio exported | The repository zip or the notebook is downloaded from the Portfolio Builder |

A project is one dataset of one learner. Each milestone is recorded once, the first time it is reached; the period
filter selects projects by the day they started. Stage milestones use the same rules as the learner's project roadmap.
""")

with st.expander("Projects from before tracking"):
    st.caption("Reconstructs the milestones of projects saved before this release from their decisions, predictions "
               "and portfolio text. Safe to run more than once. Portfolio exports before this release were not "
               "recorded, so they cannot be reconstructed.")
    if st.button("Reconstruct earlier projects"):
        with db_guard(), st.spinner("Reading saved projects"):
            rows = ca.backfill(models.get_backfill_sources())
            added = sum(models.record_events(r["student_id"], r["project_key"], r["events"], r["upload_id"],
                                             r["details"]) for r in rows)
        st.success(f"Checked {len(rows)} saved project{'s' if len(rows) != 1 else ''}; added {added} milestone"
                   f"{'s' if added != 1 else ''}. Tick 'Include projects from before tracking' to see them.")

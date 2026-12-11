"""Dataset Workspace: upload your own CSV, Excel or Parquet file, profile it, and
learn machine learning with it.

"Learn using this dataset" saves the file and its profile, makes it the active
dataset, and opens the AI Instructor in Dataset Mentor mode, where the
dataset profile, column names and sample rows become the teaching context.
"""

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from components import ui
from components.decision_journal_ui import journal_section
from components import tracking
from components.project_coach_ui import coach_section, roadmap_section
from components.schema_guard import feature_notice
from components.session import db_guard, require_learner
from database import models
from services import dataset_generator as dg
from services import dataset_guidance as guide
from services import dataset_mentor as dm
from services import dataset_profiler as dp
from services import project_roadmap as pr

learner = require_learner()
sid = learner["student_id"]
SAMPLE_DOMAIN = "WASH"


def _load(filename: str, data: bytes, upload_id: int | None = None, stage: int = 0,
          origin: str | None = None) -> None:
    """Parse + profile a file and make it the dataset shown on this page."""
    try:
        df = dp.read_dataset(filename, data)
    except dp.DatasetError as exc:
        st.error(str(exc))
        return
    st.session_state["ws_view"] = {
        "filename": filename, "format": dp.file_format(filename), "data": data, "df": df,
        "profile": dp.profile_dataset(df, filename), "upload_id": upload_id, "stage": stage,
        "key": f"{filename}:{len(data)}", "origin": origin}


def _save(view: dict[str, Any]) -> int | None:
    """Save the upload once (file to Storage, profile to uploaded_datasets); returns its id."""
    if view["upload_id"] is None:
        if not models.table_available(models.UPLOADS_TABLE):
            feature_notice(models.UPLOADS_TABLE)
            return None
        with db_guard():
            row = models.save_upload(sid, view["filename"], view["format"], view["profile"], view["data"])
        view["upload_id"], view["stage"] = row["id"], row["journey_stage"]
    return view["upload_id"]


def _open_saved(u: dict[str, Any]) -> None:
    """Show a previously saved dataset (re-reading the stored file when available)."""
    data = b""
    if u.get("storage_path"):
        with db_guard():
            data = models.download_file(models.BUCKET_WORKSPACE, u["storage_path"])
    if data:
        _load(u["filename"], data, u["id"], u["journey_stage"])
    else:
        st.session_state["ws_view"] = {"filename": u["filename"], "format": u["file_format"], "data": b"",
                                       "df": None, "profile": u["profile"], "upload_id": u["id"],
                                       "stage": u["journey_stage"], "key": f"saved:{u['id']}"}


def _activate(view: dict[str, Any]) -> None:
    """Save the upload (once) and make it the Dataset Mentor's teaching context."""
    if _save(view) is None:
        return
    st.session_state["active_dataset"] = {"id": view["upload_id"], "filename": view["filename"],
                                          "profile": view["profile"], "stage": view["stage"]}
    st.session_state.pop(f"journey_{view['upload_id']}", None)
    st.switch_page("pages/3_AI_Instructor.py")


ui.page_header("Dataset Workspace",
               "Bring your own data. Profile it, then learn every step of machine learning with it.",
               eyebrow="Practice")
ui.service_notices()
saving_enabled = models.table_available(models.UPLOADS_TABLE)
if not saving_enabled:
    feature_notice(models.UPLOADS_TABLE)

active = st.session_state.get("active_dataset")
if active:
    st.info(f"Active dataset: **{active['filename']}**, step {active['stage'] + 1} of "
            f"{dm.STEP_COUNT} ({dm.step(active['stage']).title}). The AI Instructor is teaching with it.")

# --- Upload -------------------------------------------------------------------
up_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
uploaded = up_col.file_uploader("Upload a dataset (CSV, Excel or Parquet, up to 25 MB)",
                                type=["csv", "xlsx", "parquet"])
if sample_col.button("Use a sample dataset", width="stretch",
                     help="A realistic, messy WASH household survey from the Dataset Lab"):
    ds = dg.generate_dataset(SAMPLE_DOMAIN, "Intermediate", 1000, seed=7)
    _load("wash_household_survey.csv", ds.df.to_csv(index=False).encode("utf-8"), origin="sample")
if uploaded is not None:
    key = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("ws_last_upload") != key:  # process each new upload once
        st.session_state["ws_last_upload"] = key
        _load(models.safe_filename(uploaded.name), uploaded.getvalue())

# Opened from the AI Instructor ("Open Decision Journal"): show that saved dataset.
requested = st.session_state.pop("ws_open_upload", None)
if requested is not None and st.session_state.get("ws_view", {}).get("upload_id") != requested:
    with db_guard():
        match = next((u for u in models.get_uploads(sid) if u["id"] == requested), None)
    if match:
        _open_saved(match)

view = st.session_state.get("ws_view")

# --- Profile ------------------------------------------------------------------
if view:
    profile = view["profile"]
    df: pd.DataFrame | None = view["df"]
    ui.section(view["filename"])
    ui.render_cards([
        ui.stat_card("Rows", f"{profile['rows']:,}"),
        ui.stat_card("Columns", profile["columns"]),
        ui.stat_card("Missing cells", f"{profile['missing_cells']:,}", f"{profile['missing_pct']}% of all values"),
        ui.stat_card("Duplicate rows", f"{profile['duplicate_rows']:,}"),
    ])
    decisions: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    folio: dict[str, Any] | None = None
    if view["upload_id"] is not None:
        with db_guard():
            decisions = models.get_decisions(sid, view["upload_id"])
            predictions = models.get_predictions(sid, view["upload_id"])
            folio = models.get_portfolio(sid, view["upload_id"])
    road = pr.roadmap(profile, decisions, predictions, folio)
    roadmap_section(road)
    tracking.track_project(sid, view["filename"], profile, decisions, predictions, folio, view["upload_id"],
                           origin=view.get("origin"))

    learn_l, learn_r = st.columns([1, 2], vertical_alignment="center")
    if learn_l.button("Learn using this dataset", type="primary", width="stretch",
                      disabled=not saving_enabled):
        _activate(view)
    learn_r.caption("Your AI Instructor receives this profile, the column names and sample rows, "
                    "then guides you through eight steps: columns, data types, missing values, "
                    "distributions, outliers, feature engineering, model selection and evaluation.")

    cols_df = pd.DataFrame([{
        "Column": c["name"], "Kind": c["kind"], "Type": c["dtype"], "Missing %": c["missing_pct"],
        "Unique": c["unique"],
        "Summary": (f"median {c['stats']['median']}, range {c['stats']['min']} to {c['stats']['max']}"
                    if "stats" in c else
                    ", ".join(f"{v} ({n})" for v, n in c.get("top_values", [])[:3]) or
                    ", ".join(c["examples"]))}
        for c in profile["column_profiles"]])

    t_cols, t_guide, t_missing, t_clean, t_stats, t_dist, t_sample = st.tabs(
        ["Columns", "Column guide", "Missing values", "Cleaning plan", "Summary statistics",
         "Distributions", "Sample rows"])
    with t_guide:
        st.caption("What each column is and how to treat it. Computed locally from the profile; "
                   "available even when the AI instructor is offline.")
        st.html("<ul class='mm-list'>" + "".join(
            f"<li style='display:block'><strong>{ui.esc(c['name'])}</strong> "
            f"<span class='mm-meta'>{ui.esc(c['kind'])}</span>"
            f"<div class='mm-meta' style='margin-top:.2rem'>{ui.esc(guide.column_explanation(c, profile))}</div></li>"
            for c in profile["column_profiles"]) + "</ul>")
    with t_clean:
        plan = guide.cleaning_suggestions(profile)
        if not plan:
            st.caption("No cleaning issues were found.")
        else:
            st.caption(f"{len(plan)} suggested actions, highest priority first. Decide on each one before "
                       "you apply it: the code is a starting point, not a rule.")
            for i, item in enumerate(plan, start=1):
                st.html(f"<div style='margin-top:.9rem'><span class='mm-label'>{ui.esc(item['priority'])}"
                        f"</span>&nbsp; <strong>{i}. {ui.esc(item['column'])}</strong>: {ui.esc(item['issue'])}"
                        f"<div class='mm-meta'>{ui.esc(item['action'])}</div></div>")
                st.code(item["code"], language="python")
    with t_cols:
        ui.table(cols_df, max_rows=100)
        if profile["target_candidates"]:
            st.caption("Likely target: " + "; ".join(
                f"{t['column']} ({t['task']}, {t['reason']})" for t in profile["target_candidates"]))
        if profile["warnings"]:
            ui.section("Data quality notes")
            st.markdown("\n".join(f"- {w}" for w in profile["warnings"]))
    with t_missing:
        miss = cols_df[cols_df["Missing %"] > 0].sort_values("Missing %", ascending=False)
        if miss.empty:
            st.caption("No missing values found.")
        else:
            fig = px.bar(miss, x="Missing %", y="Column", orientation="h", range_x=[0, 100],
                         title="Missing values by column", color_discrete_sequence=["#4f8cff"])
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None,
                              height=min(520, 120 + 28 * len(miss)), margin={"l": 0, "r": 10, "t": 40, "b": 0})
            ui.chart(fig, key="ws_missing")
    with t_stats:
        numeric = [c for c in profile["column_profiles"] if "stats" in c]
        if numeric:
            ui.table(pd.DataFrame([{"Column": c["name"], **c["stats"], "Outliers (IQR)": c.get("outliers", 0)}
                                   for c in numeric]), max_rows=100)
        else:
            st.caption("No numeric columns found.")
    with t_dist:
        if df is None:
            st.caption("Distributions are available for files uploaded in this session.")
        else:
            col = st.selectbox("Column", [c["name"] for c in profile["column_profiles"]
                                          if c["kind"] in ("numeric", "numeric_text", "categorical", "boolean")])
            info = next(c for c in profile["column_profiles"] if c["name"] == col)
            if info["kind"] in ("numeric", "numeric_text"):
                values = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
                fig = px.histogram(values.dropna().to_frame(col), x=col, nbins=40, title=f"Distribution of {col}",
                                   color_discrete_sequence=["#4f8cff"])
            else:
                counts = df[col].astype(str).value_counts().head(20).rename_axis(col).reset_index(name="count")
                fig = px.bar(counts, x="count", y=col, orientation="h", title=f"Most frequent values of {col}",
                             color_discrete_sequence=["#4f8cff"])
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
            fig.update_layout(height=360, margin={"l": 0, "r": 10, "t": 40, "b": 0}, yaxis_title=None)
            ui.chart(fig, key="ws_dist")
    with t_sample:
        if df is not None:
            ui.table(df.head(10), max_rows=10)
        else:
            ui.table(pd.DataFrame(profile["sample_rows"]))
    st.code("import numpy as np\nimport pandas as pd\n" + dp.load_code(view["filename"], view.get("data")), language="python")
    coach_section(sid, view, decisions, predictions, road, lambda: _save(view))
    journal_section(sid, learner, view, lambda: _save(view))
else:
    st.caption("Upload a file to see its shape, columns, missing values and summary statistics, "
               "or start with the sample dataset.")

# --- Previous datasets ----------------------------------------------------------
with db_guard():
    uploads = models.get_uploads(sid)
if uploads:
    ui.section("Your datasets")
    for u in uploads[:8]:
        a, b, c = st.columns([4, 1, 1], vertical_alignment="center")
        a.html(f"<div><strong>{ui.esc(u['filename'])}</strong></div>"
               f"<div class='mm-meta'>{u['rows']:,} rows, {u['columns']} columns, step "
               f"{u['journey_stage'] + 1} of {dm.STEP_COUNT} ({dm.step(u['journey_stage']).title}), "
               f"last used {ui.fmt_date(u['updated_at'])}</div>")
        if b.button("View", key=f"view_{u['id']}", width="stretch"):
            _open_saved(u)
            st.rerun()
        if c.button("Continue", key=f"cont_{u['id']}", type="primary", width="stretch"):
            _activate({"filename": u["filename"], "format": u["file_format"], "data": b"",
                       "profile": u["profile"], "upload_id": u["id"], "stage": u["journey_stage"]})

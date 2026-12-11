"""Synthetic Dataset Lab: generate messy, realistic practice datasets.

Generated CSVs are uploaded to the Supabase 'datasets' bucket (never written
to local disk) and logged in generated_datasets.
"""

import secrets

import pandas as pd
import plotly.express as px
import streamlit as st

from components.session import db_guard, require_learner
from components import ui
from components.ui import fmt_date, service_notices
from database import models
from services import dataset_generator as dg
from services import dataset_profiler as dp

learner = require_learner()
sid = learner["student_id"]

ui.page_header("Dataset Lab",
               "Realistic, deliberately messy practice datasets from African contexts. Clean them, "
               "explore them, model them.", eyebrow="Practice")
service_notices()

groups = dg.domains_by_category()
category = st.segmented_control("Domain group", list(groups), default=dg.GENERAL,
                                key="lab_category") or dg.GENERAL
if category == dg.DEVELOPMENT:
    st.caption("**Baseline, Midline and Endline surveys are linked.** Generate them with the "
               "same seed to get the same households in each round, then merge them on "
               "`household_id` to measure programme impact.")

with st.form("generate"):
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 0.8, 0.8])
    domain = c1.selectbox("Domain", groups[category])
    difficulty = c2.radio("Difficulty", dg.DIFFICULTIES, horizontal=True,
                          index=dg.DIFFICULTIES.index(learner["level"])
                          if learner["level"] in dg.DIFFICULTIES else 0)
    rows = c3.selectbox("Rows", dg.ROW_OPTIONS, index=1)
    seed = c4.number_input("Seed (optional)", min_value=0, value=0, step=1,
                           help="Same seed = identical dataset (great for a whole class, and for linking survey rounds). 0 = pick one for me; it is shown after generating.")
    submitted = st.form_submit_button("Generate dataset", type="primary")

with st.expander("What does each difficulty include?"):
    ui.table(pd.DataFrame(dg.DIFFICULTY_SETTINGS).T.rename(columns={
        "missing_frac": "missing %/col", "missing_cols": "cols with missing",
        "dup_frac": "duplicate %", "outlier_frac": "outlier %/col",
        "outlier_cols": "cols with outliers", "messy_categories": "messy labels",
        "string_numbers": "numbers stored as text"}), index=True)

if submitted:
    seed_used = int(seed) or secrets.randbelow(99_999) + 1  # always reproducible
    with st.spinner("Generating and saving your dataset"):
        ds = dg.generate_dataset(domain, difficulty, rows, seed=seed_used)
        dataset_name = ds.filename.replace(".csv", f"_seed{seed_used}.csv")
        with db_guard():
            models.save_dataset(sid, domain, difficulty, rows, dataset_name, dg.to_csv_bytes(ds))
    st.session_state["lab_dataset"] = ds
    st.session_state["lab_seed"] = seed_used
    st.toast(f"Saved {dataset_name}")

ds: dg.GeneratedDataset | None = st.session_state.get("lab_dataset")
if ds is not None:
    t = ds.template
    summary = dg.dataset_summary(ds)
    ui.section(f"{ds.domain}, {ds.difficulty}")
    st.markdown(f"### {t.title}")
    st.markdown(f"**Suggested project.** {t.project}")
    seed_used = st.session_state.get("lab_seed")
    if seed_used:
        tip = (" Use the same seed for the other survey rounds to get the same households."
               if ds.domain.endswith("Survey") else "")
        st.caption(f"Seed used: **{seed_used}**. Enter it again to regenerate this exact dataset.{tip}")
    st.markdown(f"**Problem description.** {t.description}")
    st.markdown("**Learning objectives**\n" + "\n".join(f"- {o}" for o in ds.learning_objectives))

    ui.render_cards([
        ui.stat_card("Rows", f"{summary['rows']:,}", "Includes injected duplicates"),
        ui.stat_card("Columns", summary["columns"]),
        ui.stat_card("Missing cells", f"{summary['missing_cells']:,}"),
        ui.stat_card("Duplicate rows", summary["duplicate_rows"]),
        ui.stat_card("Task", t.task_type.title(), f"Target: {t.target}"),
    ])

    file_name = ds.filename.replace(".csv", f"_seed{seed_used}.csv") if seed_used else ds.filename
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download CSV", dg.to_csv_bytes(ds), file_name=file_name,
                       mime="text/csv", width="stretch")
    if d2.button("Learn using this dataset", type="primary", width="stretch"):
        data = dg.to_csv_bytes(ds)
        df = dp.read_dataset(file_name, data)
        st.session_state["ws_view"] = {
            "filename": file_name, "format": "csv", "data": data, "df": df,
            "profile": dp.profile_dataset(df, file_name), "upload_id": None, "stage": 0,
            "key": f"lab:{file_name}", "origin": "dataset_lab"}
        st.switch_page("pages/7_Dataset_Workspace.py")

    tab_preview, tab_quality, tab_ex, tab_key = st.tabs(
        ["Preview", "Dataset summary", "Suggested exercises", "Answer key (spoilers)"])
    with tab_preview:
        ui.table(ds.df.head(50))
    with tab_quality:
        q = dg.quality_summary(ds.df).reset_index(names="column")
        a, b = st.columns([1.1, 1])
        with a:
            ui.table(q, max_rows=60)
        fig = px.bar(q.sort_values("missing_%"), x="missing_%", y="column", orientation="h",
                     title="Missing values by column (%)", color_discrete_sequence=["#4f8cff"])
        fig.update_layout(height=380, margin={"l": 0, "r": 10, "t": 40, "b": 0}, yaxis_title=None)
        with b:
            ui.chart(fig, key="missing_chart")
        num = ds.df.select_dtypes("number").columns.drop(t.target, errors="ignore")
        if len(num):
            col = st.selectbox("Explore a numeric column", list(num))
            ui.chart(px.box(ds.df, y=col, points="outliers",
                            title=f"{col}: can you spot the outliers?"), key="box_chart")
    with tab_ex:
        st.markdown(f"**Target variable:** `{t.target}` ({t.task_type})")
        for i, ex in enumerate(ds.exercises, start=1):
            st.markdown(f"{i}. {ex}")
        st.markdown("**Starter code**")
        st.code(f"import pandas as pd\n\ndf = pd.read_csv('{ds.filename}')\n"
                "print(df.shape)\ndf.info()\nprint(df.isna().sum())\n"
                "print('duplicates:', df.duplicated().sum())", language="python")
    with tab_key:
        st.caption("Try to find the problems yourself first.")
        if st.checkbox("I've explored the data. Show me what was injected."):
            iss = ds.issues
            st.markdown(f"- **Duplicate rows added:** {iss['duplicates']}")
            st.markdown("- **Missing values injected:** "
                        + ", ".join(f"`{c}` ({n})" for c, n in iss["missing"].items()))
            st.markdown("- **Outliers injected:** "
                        + ", ".join(f"`{c}` ({n})" for c, n in iss["outliers"].items()))
            if iss["messy_categories"]:
                st.markdown("- **Inconsistent category labels in:** "
                            + ", ".join(f"`{c}`" for c in iss["messy_categories"]))
            if iss["string_numbers"]:
                st.markdown("- **Numbers stored as text (with commas) in:** "
                            + ", ".join(f"`{c}`" for c in iss["string_numbers"]))

with db_guard():
    history = models.get_datasets(sid)
if history:
    ui.section("Your saved datasets")
    for d in history[:20]:
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.html(f"<div><strong>{ui.esc(d['dataset_name'])}</strong></div>"
               f"<div class='mm-meta'>{ui.esc(d['domain'])}, {ui.esc(d['difficulty'])}, {d['rows']:,} rows, "
               f"{fmt_date(d['created_at'], True)}</div>")
        if d.get("storage_path"):
            if b.button("Prepare download", key=f"prep_ds_{d['id']}", width="stretch"):
                with db_guard():
                    st.session_state[f"ds_bytes_{d['id']}"] = models.download_file(
                        models.BUCKET_DATASETS, d["storage_path"])
            data = st.session_state.get(f"ds_bytes_{d['id']}")
            if data:
                b.download_button("Download", data, file_name=d["dataset_name"], mime="text/csv",
                                  key=f"dl_ds_{d['id']}", width="stretch")

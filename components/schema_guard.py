"""Startup schema validation.

On every app run (cached for 60 seconds per Supabase project) this checks
that the live database has the tables the code needs:

* a REQUIRED table is missing: the app shows a "Database setup required"
  page naming the missing tables, instead of failing later at runtime;
* a FEATURE table is missing (e.g. uploaded_datasets after an upgrade): the
  app runs and only that feature is disabled, with a clear notice;
* the database cannot be reached: a warning links to System Diagnostics,
  and each operation still reports its own precise error.

Demo mode (no Supabase secrets) is skipped: the in-memory store has every table.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.ui import esc, page_header, section
from database import models
from database import supabase_client as sc
from database.errors import SCHEMA_FIX, describe


@st.cache_data(ttl=60, show_spinner=False)
def schema_state(project_host: str) -> dict[str, Any]:
    """Probe each table once. Cached per project; cleared by System Diagnostics."""
    client = sc.get_client()
    missing: list[str] = []
    for table in models.TABLES:
        try:
            client.table(table).select("*").limit(1).execute()
        except Exception as exc:
            info = describe(exc, sc.last_http_status())
            if info.category == "missing_table":
                missing.append(table)
            else:
                return {"missing": [], "error": f"{info.summary()}. {info.cause}"}
    return {"missing": missing, "error": None}


def clear_cache() -> None:
    """Forget the cached result (after the schema was fixed)."""
    schema_state.clear()


def check() -> dict[str, Any]:
    """Run the startup check. Returns {"required_missing", "feature_missing", "error"}."""
    if sc.is_demo_mode() or sc.get_config() is None:
        models.set_unavailable_tables([])
        return {"required_missing": [], "feature_missing": [], "error": None}
    state = schema_state(sc.credential_status()["url_host"])
    feature_missing = [t for t in state["missing"] if t in models.FEATURE_TABLES]
    models.set_unavailable_tables(feature_missing)
    return {"required_missing": [t for t in state["missing"] if t in models.REQUIRED_TABLES],
            "feature_missing": feature_missing, "error": state["error"]}


def setup_required_page(missing: list[str], diagnostics_page: Any) -> None:
    """Shown instead of the app when a required table is missing."""
    page_header("Database setup required",
                "The connected Supabase database is missing tables that ML Mentor AI needs.",
                eyebrow="Schema check")
    st.error("**Missing required tables:** " + ", ".join(f"`public.{t}`" for t in missing))
    section("How to fix it")
    st.markdown(
        "1. In Supabase, open **SQL Editor** and click **New query**.\n"
        "2. Paste the whole of `database/schema.sql` from this repository and click **Run**. "
        "It is safe to re-run and keeps existing data.\n"
        "3. Return here and click **Check again**.")
    st.caption(SCHEMA_FIX)
    st.code("select t as missing_table\nfrom unnest(array[" + ", ".join(f"'{t}'" for t in models.TABLES)
            + "]) as t\nwhere to_regclass('public.' || t) is null;", language="sql")
    c1, c2 = st.columns([1, 3])
    if c1.button("Check again", type="primary"):
        clear_cache()
        st.rerun()
    c2.page_link(diagnostics_page, label="Open System Diagnostics")


def feature_notice(table: str) -> None:
    """Notice on a page whose feature table is missing."""
    st.warning(f"**{esc(models.FEATURE_TABLES[table])} is not set up yet.** The table `{table}` is "
               "missing from the database, so datasets can be profiled here but not saved or used "
               "with the AI Instructor. Re-run `database/schema.sql` in Supabase, then reload this page.")

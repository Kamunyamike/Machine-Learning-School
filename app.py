"""ML Mentor AI: entry point.

    streamlit run app.py

1. Page config, theme stylesheet (components/theme_manager.py) and Focus Mode.
2. Startup schema validation (components/schema_guard.py), then onboarding
   (components/onboarding.py) until the session has a student_id.
3. Navigation in four groups: Learn, Practice, Progress, Settings (incl. System Diagnostics).
4. Uncaught page errors: friendly message, or the full trace when DEBUG_MODE is on.
"""

from __future__ import annotations

import html
import logging

import streamlit as st

from components import errors, schema_guard, session
from components import theme_manager as tm
from components.diagnostics_page import diagnostics_page
from components.onboarding import onboarding_page
from components.settings import reset_page, theme_page
from database import models

st.set_page_config(page_title="ML Mentor AI", page_icon="assets/favicon.svg", layout="wide",
                   initial_sidebar_state="expanded")
st.logo("assets/logo.svg")
tm.apply()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Reachable before onboarding too: a broken database also breaks onboarding.
diagnostics = st.Page(diagnostics_page, title="System Diagnostics", url_path="diagnostics")
analytics = st.Page("pages/9_Project_Analytics.py", title="Project Analytics", url_path="analytics")
errors.register_diagnostics_page(diagnostics)

# Startup schema validation: a missing required table shows a setup page, not a runtime error.
try:
    schema = schema_guard.check()
except Exception as exc:  # never let the check itself take the app down
    schema = {"required_missing": [], "feature_missing": [], "error": f"{type(exc).__name__}: {exc}"}

FOCUS_TOGGLE = "sidebar_focus_toggle"


def _sync_focus_toggle() -> None:
    tm.set_focus_mode(st.session_state[FOCUS_TOGGLE])


if tm.focus_mode():
    _, right = st.columns([6, 1])
    if right.button("Exit focus mode", type="tertiary", width="stretch"):
        tm.set_focus_mode(False)
        st.session_state[FOCUS_TOGGLE] = False  # set before the toggle is created this run
        st.rerun()

if schema["required_missing"]:
    missing = schema["required_missing"]
    pages = {"Setup": [st.Page(lambda: schema_guard.setup_required_page(missing, diagnostics),
                               title="Database setup required", url_path="setup", default=True)],
             "Settings": [diagnostics]}
elif session.is_onboarded():
    pages = {
        "Learn": [
            st.Page("pages/1_Home.py", title="Home", default=True),
            st.Page("pages/2_Learning_Paths.py", title="Learning Paths"),
            st.Page("pages/3_AI_Instructor.py", title="AI Instructor"),
        ],
        "Practice": [
            st.Page("pages/7_Dataset_Workspace.py", title="Dataset Workspace"),
            st.Page("pages/4_Dataset_Lab.py", title="Dataset Lab"),
            st.Page("pages/5_Notebook_Review.py", title="Notebook Review"),
            st.Page("pages/8_Portfolio.py", title="Portfolio Builder"),
        ],
        "Progress": [
            st.Page("pages/6_My_Progress.py", title="My Progress"),
        ],
        "Settings": [
            st.Page(theme_page, title="Theme", url_path="theme"),
            st.Page(reset_page, title="Reset Session", url_path="reset"),
            diagnostics,
            analytics,
        ],
    }
    with st.sidebar:
        name = html.escape(st.session_state.get("student_name") or "")
        sid = html.escape(st.session_state.get("student_id") or "")
        level = html.escape(st.session_state.get("level") or "")
        st.html(f"<div class='mm-sidebar-user'><div class='name'>{name}</div>"
                f"<div class='mm-meta'>{level}</div>"
                f"<div style='margin-top:.45rem'><span class='mm-id'>{sid}</span></div></div>")
        st.toggle("Focus mode", value=tm.focus_mode(), key=FOCUS_TOGGLE, on_change=_sync_focus_toggle)
else:
    pages = {"": [st.Page(onboarding_page, title="Welcome", default=True)], "Settings": [diagnostics, analytics]}

if schema["error"]:
    st.warning(f"Database check failed: {schema['error']}")
    st.page_link(diagnostics, label="Open System Diagnostics")

try:
    st.navigation(pages).run()
except Exception as exc:  # st.stop / st.rerun are BaseException and pass through
    if isinstance(exc, models.DatabaseError):
        errors.render_db_error(exc)
    else:
        errors.render_unexpected(exc)

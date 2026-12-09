"""Error display and debug mode.

DEBUG_MODE (st.secrets or environment; true/1/yes/on) controls how much a
failure shows:

* off (default): a short, user-friendly message, the failed operation, and
  a collapsed "Technical details" section (type, code, message, cause, fix).
* on: the same, plus the full stack trace, expanded.

Every failure is also written to the server log with its traceback, which
Streamlit Cloud shows under Manage app.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from database import models
from database.errors import describe
from database.supabase_client import read_setting

log = logging.getLogger("ml_mentor_ai")
LAST_ERROR_KEY = "last_db_error"
_diagnostics_page: Any = None  # set by app.py so error messages can link to it


def debug_mode() -> bool:
    """True when DEBUG_MODE is enabled in st.secrets or the environment."""
    return read_setting("DEBUG_MODE").lower() in ("true", "1", "yes", "on")


def register_diagnostics_page(page: Any) -> None:
    """Remember the System Diagnostics page (an st.Page) for links in error messages."""
    global _diagnostics_page
    _diagnostics_page = page


def _details_markdown(operation: str, info: Any) -> str:
    rows = [("Operation", f"`{operation}`" if operation else "unknown"),
            ("Exception type", f"`{info.exc_type}`"),
            ("Error code", f"`{info.code}`" if info.code else "none"),
            ("HTTP status", info.status or "none"),
            ("Message", info.message or "none"),
            ("Likely cause", info.cause), ("Fix", info.fix)]
    if info.missing:
        rows.insert(4, ("Missing object", f"`{info.missing}`"))
    return "\n".join(f"- **{k}:** {v}" for k, v in rows)


def render_db_error(exc: models.DatabaseError) -> None:
    """Show a database failure with its operation, type and message."""
    info = exc.info or describe(exc.__cause__ or exc)
    operation = exc.operation or "unknown"
    st.session_state[LAST_ERROR_KEY] = {"operation": operation, **info.as_dict()}
    st.error(f"**Database connection failed**  \nOperation: `{operation}`  \n"
             f"Error: {info.summary()}  \n{info.cause}")
    debug = debug_mode()
    with st.expander("Technical details" + (" and stack trace" if debug else ""), expanded=debug):
        st.markdown(_details_markdown(operation, info))
        if debug:
            st.exception(exc.__cause__ or exc)
        else:
            st.caption("Set DEBUG_MODE = true in the app secrets to show the full stack trace here.")
    if _diagnostics_page is not None:
        st.page_link(_diagnostics_page, label="Open System Diagnostics")


def render_unexpected(exc: Exception) -> None:
    """Show any other uncaught page error: friendly by default, full trace in debug mode."""
    log.error("Unhandled error: %s: %s", type(exc).__name__, exc, exc_info=exc)
    if debug_mode():
        st.error(f"**Unexpected error**  \n{type(exc).__name__}: {exc}")
        st.exception(exc)
    else:
        st.error("Something went wrong on this page. Please try again. If it keeps happening, "
                 f"share this with your instructor: `{type(exc).__name__}`.")
        st.caption("Set DEBUG_MODE = true in the app secrets to show the full stack trace.")

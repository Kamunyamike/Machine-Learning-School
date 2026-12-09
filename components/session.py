"""Learner identity for V1: no authentication, just ``st.session_state``.

Session-state contract::

    st.session_state["student_id"]     MLA-YYYY-NNNN, the key for every table and file
    st.session_state["student_name"]   display only
    st.session_state["goal"]           learning goal chosen at onboarding
    st.session_state["level"]          Beginner | Intermediate | Advanced
    st.session_state["learning_path"]  active path id, e.g. "machine_learning"

When Supabase Auth arrives, only this module changes: ``current_learner()``
will read the authenticated user instead of the onboarding values.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import streamlit as st

from database import models

IDENTITY_KEYS = ("student_id", "student_name", "goal", "level", "learning_path")
_TRANSIENT_KEYS = ("lp_path", "lp_lesson", "chats", "instructor_ctx", "lab_dataset",
                   "last_review", "onboarding", "active_dataset", "ws_view", "ws_last_upload")


@contextmanager
def db_guard() -> Iterator[None]:
    """On a database failure: show the operation, error and cause (stack trace in
    DEBUG_MODE, see components/errors.py), then stop the page."""
    try:
        yield
    except models.DatabaseError as exc:
        from components.errors import render_db_error

        render_db_error(exc)
        st.stop()


def start_session(profile: dict[str, Any]) -> None:
    """Load a profile into session state (after onboarding or ID sign-in)."""
    for key in _TRANSIENT_KEYS:
        st.session_state.pop(key, None)
    for key in IDENTITY_KEYS:
        st.session_state[key] = profile.get(key)


def end_session() -> None:
    """Forget the current learner and session state. Saved data is untouched."""
    st.session_state.clear()


def is_onboarded() -> bool:
    """True when this browser session has a learner (a student_id) loaded."""
    return bool(st.session_state.get("student_id"))


def current_learner() -> dict[str, Any] | None:
    """Identity fields from session state, or None before onboarding."""
    if not is_onboarded():
        return None
    return {k: st.session_state.get(k) for k in IDENTITY_KEYS}


def require_learner() -> dict[str, Any]:
    """Return the learner for this page, refreshed from Supabase.

    Pages are only registered after onboarding (see app.py), so the
    not-onboarded branch is a safety net.
    """
    if not is_onboarded():
        st.info("Complete onboarding on the welcome page to start learning.")
        st.stop()
    with db_guard():
        profile = models.get_profile(st.session_state["student_id"])
    if profile is None:  # deleted elsewhere: start again
        end_session()
        st.rerun()
    for key in ("student_name", "goal", "level"):
        st.session_state[key] = profile[key]
    if profile.get("learning_path"):
        st.session_state["learning_path"] = profile["learning_path"]
    learner = current_learner()
    learner["readiness"] = profile.get("readiness")  # type: ignore[index]
    learner["recommended_path"] = profile.get("recommended_path")  # type: ignore[index]
    return learner  # type: ignore[return-value]


def set_learning_path(path_id: str) -> None:
    """Persist a new active learning path to Supabase and session state."""
    with db_guard():
        models.update_profile(st.session_state["student_id"], learning_path=path_id)
    st.session_state["learning_path"] = path_id


def set_level(level: str) -> None:
    """Update the cached level after a level-up (the database is already updated)."""
    st.session_state["level"] = level

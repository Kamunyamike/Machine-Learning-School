"""Record project milestones for Project Completion Analytics, without ever interrupting the learner.

track_project() derives the milestones a project has reached and records the new ones once
per session (the database also keeps only the first occurrence). Any failure is logged and
ignored: analytics must never break learning.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from database import models
from services import completion_analytics as ca

SEEN_KEY = "tracked_events"
log = logging.getLogger("ml_mentor_ai.analytics")


def track(student_id: str, key: str, events: list[str], upload_id: int | None = None,
          details: dict[str, Any] | None = None) -> None:
    """Record milestones not yet recorded in this session (best effort)."""
    seen: set[str] = st.session_state.setdefault(SEEN_KEY, set())
    new = [e for e in events if f"{key}|{upload_id}|{e}" not in seen]
    if not new or not models.table_available(models.EVENTS_TABLE):
        return
    try:
        models.record_events(student_id, key, new, upload_id, details)
        seen.update(f"{key}|{upload_id}|{e}" for e in new)
    except Exception as exc:  # analytics must never break the learner's flow
        log.warning("Milestone tracking failed for %s: %s", key, exc)


def track_project(student_id: str, filename: str, profile: dict[str, Any], decisions: list[dict[str, Any]],
                  predictions: list[dict[str, Any]], portfolio: dict[str, Any] | None,
                  upload_id: int | None, extra: list[str] | None = None, origin: str | None = None) -> None:
    """Record every milestone the project has reached so far (plus ``extra`` ones)."""
    try:
        reached = ca.milestones(profile, decisions, predictions, portfolio) + list(extra or [])
    except Exception as exc:
        log.warning("Milestone derivation failed for %s: %s", filename, exc)
        reached = ["dataset_uploaded"] + list(extra or [])
    key = ca.project_key(student_id, filename, profile["rows"], profile["columns"])
    track(student_id, key, reached, upload_id, {"source": ca.source(filename, origin)})

"""Project Completion Analytics data: milestone events and the reads behind the funnel.

project_events (migration 006) records the first time each project reaches a milestone.
Recording is best-effort by design: it never raises into the learner's flow, because
analytics must not break learning. Reads return [] when the table is missing.

The funnel is a product view across all learners, so the reads here are not filtered by
student; they page through PostgREST's row limit. Re-exported by database/models.py.
"""

from __future__ import annotations

from typing import Any

from database.core import (EVENTS_TABLE, JOURNAL_TABLE, PORTFOLIO_TABLE, PREDICTIONS_TABLE, UPLOADS_TABLE,
                           _db_call, _unavailable_tables, describe, log, table_available)
from database.supabase_client import get_client

PAGE = 1000


@_db_call
def record_events(student_id: str, project_key: str, events: list[str], upload_id: int | None = None,
                  details: dict[str, Any] | None = None) -> int:
    """Record milestones (each at most once per project); returns how many were new. Never raises."""
    if not events or not table_available(EVENTS_TABLE):
        return 0
    rows = [{"student_id": student_id, "project_key": project_key, "event": e,
             "upload_id": int(upload_id) if upload_id is not None else None, "details": details or {}}
            for e in dict.fromkeys(events)]
    try:
        res = (get_client().table(EVENTS_TABLE)
               .upsert(rows, on_conflict="project_key,event", ignore_duplicates=True).execute())
        return len(res.data or [])
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == EVENTS_TABLE:
            _unavailable_tables.add(EVENTS_TABLE)
        log.warning("Could not record project events %s for %s: %s", events, project_key, info.summary())
        return 0


def _all_rows(table: str, columns: str = "*", since: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    start = 0
    while True:
        page = (get_client().table(table).select(columns).order("id")
                .range(start, start + PAGE - 1).execute().data or [])
        out += page
        if len(page) < PAGE:
            break
        start += PAGE
    if since:
        out = [r for r in out if (r.get("created_at") or "") >= since]
    return out


@_db_call
def get_events(since: str | None = None) -> list[dict[str, Any]]:
    """All milestone events (optionally from an ISO timestamp on). [] if the table is missing."""
    if not table_available(EVENTS_TABLE):
        return []
    try:
        return _all_rows(EVENTS_TABLE, since=since)
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == EVENTS_TABLE:
            _unavailable_tables.add(EVENTS_TABLE)
            return []
        raise


@_db_call
def get_backfill_sources() -> dict[str, list[dict[str, Any]]]:
    """Every upload, decision, prediction and portfolio row, to derive milestones reached before tracking began."""
    out: dict[str, list[dict[str, Any]]] = {}
    for key, table in (("uploads", UPLOADS_TABLE), ("decisions", JOURNAL_TABLE),
                       ("predictions", PREDICTIONS_TABLE), ("portfolios", PORTFOLIO_TABLE)):
        out[key] = _all_rows(table) if table_available(table) else []
    return out

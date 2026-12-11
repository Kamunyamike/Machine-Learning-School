"""Dataset Workspace data: uploaded datasets, the Decision Journal and portfolio projects.

These are feature tables (database/migrations 002-004): when one is missing from
the live database, its read functions return empty results and its write
functions raise a clear DatabaseError, so the rest of the app keeps working.
Imported and re-exported by database/models.py.
"""

from __future__ import annotations

from typing import Any

from database.core import (BUCKET_WORKSPACE, JOURNAL_TABLE, PORTFOLIO_FIELDS, PORTFOLIO_TABLE,
                           UPLOAD_CONTENT_TYPES, UPLOADS_TABLE, _db_call, _feature_missing_error, _now,
                           _unavailable_tables, describe, log, storage_key, table_available)
from database.supabase_client import get_client

# ---------------------------------------------------------------------------
# Uploaded datasets: Dataset Workspace (+ Storage)
# ---------------------------------------------------------------------------

@_db_call
def save_upload(student_id: str, filename: str, file_format: str, profile: dict[str, Any],
                data: bytes | None = None) -> dict[str, Any]:
    """Store a learner's own dataset in the 'workspace' bucket and record its profile."""
    if file_format not in UPLOAD_CONTENT_TYPES:
        raise ValueError(f"Unsupported format: {file_format}")
    if not table_available(UPLOADS_TABLE):
        raise _feature_missing_error("save_upload()", UPLOADS_TABLE)
    client = get_client()
    storage_path = None
    if data is not None:
        storage_path = storage_key(student_id, filename)
        client.storage.from_(BUCKET_WORKSPACE).upload(
            storage_path, data, {"content-type": UPLOAD_CONTENT_TYPES[file_format], "upsert": "true"})
    row = {"student_id": student_id, "filename": filename, "file_format": file_format,
           "rows": int(profile["rows"]), "columns": int(profile["columns"]), "profile": profile,
           "journey_stage": 0, "storage_path": storage_path}
    return client.table(UPLOADS_TABLE).insert(row).execute().data[0]


@_db_call
def get_uploads(student_id: str) -> list[dict[str, Any]]:
    """A learner's uploaded datasets, most recently used first.

    Returns [] when the uploaded_datasets table is missing (migration 002 not
    applied yet), so Home and My Progress keep working.
    """
    if not table_available(UPLOADS_TABLE):
        return []
    try:
        res = (get_client().table(UPLOADS_TABLE).select("*")
               .eq("student_id", student_id).order("updated_at", desc=True).execute())
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == UPLOADS_TABLE:
            log.warning("Table %s is missing; the Dataset Workspace is disabled until the pending "
                        "migrations are applied.", UPLOADS_TABLE)
            _unavailable_tables.add(UPLOADS_TABLE)
            return []
        raise
    return res.data


@_db_call
def set_upload_stage(student_id: str, upload_id: int, stage: int) -> dict[str, Any] | None:
    """Save the learner's position (0-7) in the Dataset Journey for one upload."""
    stage = int(stage)
    if not 0 <= stage <= 7:
        raise ValueError("Journey stage must be between 0 and 7.")
    if not table_available(UPLOADS_TABLE):
        raise _feature_missing_error("set_upload_stage()", UPLOADS_TABLE)
    res = (get_client().table(UPLOADS_TABLE)
           .update({"journey_stage": stage, "updated_at": _now()})
           .eq("id", upload_id).eq("student_id", student_id).execute())
    return res.data[0] if res.data else None


# ---------------------------------------------------------------------------
# Decision Journal
# ---------------------------------------------------------------------------

@_db_call
def add_decision(student_id: str, upload_id: int, decision_type: str, subject: str, choice: str,
                 reason: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Record one learner decision (append-only; a revision is a new row)."""
    if not reason or not reason.strip():
        raise ValueError("A decision needs a reason.")
    if not table_available(JOURNAL_TABLE):
        raise _feature_missing_error("add_decision()", JOURNAL_TABLE)
    row = {"student_id": student_id, "upload_id": int(upload_id), "decision_type": decision_type,
           "subject": subject or "", "choice": choice, "reason": reason.strip(), "outcome": "",
           "details": details or {}}
    return get_client().table(JOURNAL_TABLE).insert(row).execute().data[0]


@_db_call
def get_decisions(student_id: str, upload_id: int | None = None) -> list[dict[str, Any]]:
    """A learner's decisions, oldest first (one upload, or all). [] if the table is missing."""
    if not table_available(JOURNAL_TABLE):
        return []
    query = get_client().table(JOURNAL_TABLE).select("*").eq("student_id", student_id)
    if upload_id is not None:
        query = query.eq("upload_id", int(upload_id))
    try:
        return query.order("created_at").execute().data
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == JOURNAL_TABLE:
            log.warning("Table %s is missing; the Decision Journal is disabled until the pending "
                        "migrations are applied.", JOURNAL_TABLE)
            _unavailable_tables.add(JOURNAL_TABLE)
            return []
        raise


@_db_call
def update_decision_reason(student_id: str, decision_id: int, reason: str,
                           score: int | None = None) -> dict[str, Any] | None:
    """Replace a decision's reason, keeping every earlier wording (and its score) in details.reason_history."""
    if not reason or not reason.strip():
        raise ValueError("A decision needs a reason.")
    if not table_available(JOURNAL_TABLE):
        raise _feature_missing_error("update_decision_reason()", JOURNAL_TABLE)
    client = get_client()
    rows = (client.table(JOURNAL_TABLE).select("*").eq("id", decision_id).eq("student_id", student_id)
            .execute().data)
    if not rows:
        return None
    details = dict(rows[0].get("details") or {})
    history = list(details.get("reason_history") or [])
    history.append({"reason": rows[0]["reason"], "score": details.get("reason_score"), "replaced_at": _now()})
    details.update(reason_history=history, reason_score=score)
    res = (client.table(JOURNAL_TABLE)
           .update({"reason": reason.strip(), "details": details, "updated_at": _now()})
           .eq("id", decision_id).eq("student_id", student_id).execute())
    return res.data[0] if res.data else None


@_db_call
def set_decision_outcome(student_id: str, decision_id: int, outcome: str) -> dict[str, Any] | None:
    """Save the learner's note on what happened after a decision."""
    if not table_available(JOURNAL_TABLE):
        raise _feature_missing_error("set_decision_outcome()", JOURNAL_TABLE)
    res = (get_client().table(JOURNAL_TABLE)
           .update({"outcome": outcome.strip(), "updated_at": _now()})
           .eq("id", decision_id).eq("student_id", student_id).execute())
    return res.data[0] if res.data else None


# ---------------------------------------------------------------------------
# Portfolio projects (learner-written parts; the rest is generated)
# ---------------------------------------------------------------------------

@_db_call
def get_portfolio(student_id: str, upload_id: int) -> dict[str, Any] | None:
    """The learner's portfolio text for one dataset, or None (also when the table is missing)."""
    if not table_available(PORTFOLIO_TABLE):
        return None
    try:
        rows = (get_client().table(PORTFOLIO_TABLE).select("*").eq("student_id", student_id)
                .eq("upload_id", int(upload_id)).execute().data)
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == PORTFOLIO_TABLE:
            _unavailable_tables.add(PORTFOLIO_TABLE)
            return None
        raise
    return rows[0] if rows else None


@_db_call
def save_portfolio(student_id: str, upload_id: int, fields: dict[str, str]) -> dict[str, Any]:
    """Create or update the portfolio text for one dataset (unknown fields are rejected)."""
    unknown = set(fields) - set(PORTFOLIO_FIELDS)
    if unknown:
        raise ValueError(f"Unknown portfolio fields: {sorted(unknown)}")
    if not table_available(PORTFOLIO_TABLE):
        raise _feature_missing_error("save_portfolio()", PORTFOLIO_TABLE)
    row = {"student_id": student_id, "upload_id": int(upload_id), "updated_at": _now(),
           **{k: (v or "").strip() for k, v in fields.items()}}
    return (get_client().table(PORTFOLIO_TABLE).upsert(row, on_conflict="upload_id")
            .execute().data[0])

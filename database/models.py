"""Data access for ML Mentor AI. The only module that talks to Supabase.

Identity
--------
Every learner gets a sequential ``student_id`` of the form ``MLA-YYYY-NNNN``
(e.g. ``MLA-2026-0001``) during onboarding. The database allocates it
atomically (``allocate_student_id()`` column default in schema.sql), so two
learners onboarding at the same moment can never receive the same ID. It is the
key for every table, storage path and internal reference. ``student_name`` is
display-only and does not need to be unique.

Every function returns plain dicts/lists so pages and services never see the
SDK. Backend failures are raised as ``DatabaseError`` with a learner-friendly
message.

Tables: users_profile, progress, notebook_reviews, generated_datasets, uploaded_datasets
Buckets: notebooks, datasets, reports, workspace (all private)
"""
from __future__ import annotations

import re
from typing import Any

from database.core import (BUCKET_DATASETS, BUCKET_NOTEBOOKS, BUCKET_REPORTS, BUCKET_WORKSPACE,
                           BUCKETS, FEATURE_TABLES, INFRA_TABLES, JOURNAL_TABLE, PORTFOLIO_FIELDS,
                           PORTFOLIO_TABLE, PREDICTIONS_TABLE, EVENTS_TABLE, AI_USAGE_TABLE, REQUIRED_TABLES,
                           STUDENT_ID_RE, TABLES, UPLOAD_CONTENT_TYPES,
                           UPLOADS_TABLE, DatabaseError, _db_call, _now, is_valid_student_id, migration_label,
                           safe_filename,
                           set_unavailable_tables, storage_key, table_available)
from database.supabase_client import get_client
from database.ai_usage_store import record_usage, spend_since
from database.analytics_store import get_backfill_sources, get_events, record_events
from database.coach_store import (RUBRIC_LEVELS, add_prediction, get_predictions, save_self_assessment,
                                  set_prediction_result)
from database.workspace_store import (add_decision, get_decisions, get_portfolio, get_uploads,
                                      save_portfolio, save_upload, set_decision_outcome, set_upload_stage,
                                      update_decision_reason)

# Names other modules use as models.<name>; the definitions live in core.py and workspace_store.py.
__all__ = [
    "BUCKET_DATASETS", "BUCKET_NOTEBOOKS", "BUCKET_REPORTS", "BUCKET_WORKSPACE", "BUCKETS", "FEATURE_TABLES",
    "INFRA_TABLES", "JOURNAL_TABLE", "PORTFOLIO_FIELDS", "PORTFOLIO_TABLE", "REQUIRED_TABLES", "TABLES",
    "UPLOAD_CONTENT_TYPES", "UPLOADS_TABLE", "STUDENT_ID_RE", "DatabaseError", "is_valid_student_id",
    "migration_label", "safe_filename", "set_unavailable_tables", "storage_key", "table_available",
    "add_decision", "get_decisions", "get_portfolio", "get_uploads", "save_portfolio", "save_upload",
    "set_decision_outcome", "set_upload_stage", "update_decision_reason",
    "PREDICTIONS_TABLE", "RUBRIC_LEVELS", "add_prediction", "get_predictions", "save_self_assessment",
    "set_prediction_result",
    "EVENTS_TABLE", "get_backfill_sources", "get_events", "record_events",
    "AI_USAGE_TABLE", "record_usage", "spend_since",
    "LEVELS", "STATUSES", "PROFILE_FIELDS", "format_student_id", "normalize_student_id", "clean_display_name",
    "get_profile", "create_profile", "update_profile", "delete_profile", "upsert_progress", "get_progress",
    "save_review", "get_reviews", "save_dataset", "get_datasets", "download_file",
]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
STATUSES = ("in_progress", "completed")
_LOOSE_ID_RE = re.compile(r"^MLA-?(\d{4})-?(\d{1,7})$")
NAME_RE = re.compile(r"^[^\W\d_](?:[^\W\d_]|[ '\-.])*$", re.UNICODE)
PROFILE_FIELDS = ("student_name", "goal", "level", "learning_path", "recommended_path", "readiness")


# Student IDs, display names, storage keys
# ---------------------------------------------------------------------------

def format_student_id(year: int, number: int) -> str:
    """``format_student_id(2026, 1)`` → ``MLA-2026-0001`` (matches allocate_student_id())."""
    return f"MLA-{year:04d}-{number:04d}"


def normalize_student_id(raw: str) -> str:
    """Accept ``mla 2026 0001`` / ``MLA20260001`` / ``MLA-2026-1``; return ``MLA-2026-0001``."""
    compact = re.sub(r"\s+", "", (raw or "")).upper()
    m = _LOOSE_ID_RE.match(compact)
    if not m or int(m.group(2)) == 0:
        raise ValueError("Student IDs look like MLA-2026-0001. Please check and try again.")
    return format_student_id(int(m.group(1)), int(m.group(2)))


def clean_display_name(name: str) -> str:
    """Validate a display name. Raises ValueError with a friendly message."""
    name = " ".join((name or "").split())
    if len(name) < 2:
        raise ValueError("Please enter your name (at least 2 characters).")
    if len(name) > 60:
        raise ValueError("Please use a shorter name (60 characters max).")
    if not NAME_RE.match(name):
        raise ValueError("Names can contain letters, spaces, apostrophes, hyphens and dots.")
    if name.islower() or name.isupper():  # "amina otieno" / "AMINA OTIENO" → "Amina Otieno"
        name = name.title()
    return name


# Profiles
# ---------------------------------------------------------------------------

@_db_call
def get_profile(student_id: str) -> dict[str, Any] | None:
    """Fetch a learner by Student ID (loose formats accepted), or None."""
    sid = normalize_student_id(student_id)
    res = (get_client().table("users_profile").select("*")
           .eq("student_id", sid).limit(1).execute())
    return res.data[0] if res.data else None


@_db_call
def create_profile(student_name: str, goal: str, level: str = "Beginner",
                   learning_path: str | None = None, recommended_path: str | None = None,
                   readiness: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a learner. The database assigns the next student_id (MLA-YYYY-NNNN)."""
    name = clean_display_name(student_name)
    if not goal or not goal.strip():
        raise ValueError("Please choose a learning goal.")
    if level not in LEVELS:
        raise ValueError(f"Level must be one of {LEVELS}.")
    row = {"student_name": name, "goal": goal.strip(), "level": level,
           "learning_path": learning_path, "recommended_path": recommended_path,
           "readiness": readiness}
    # student_id is omitted on purpose: its column default allocates the next number.
    return get_client().table("users_profile").insert(row).execute().data[0]


@_db_call
def update_profile(student_id: str, /, **fields: Any) -> dict[str, Any] | None:
    """Update profile fields (name, goal, level, paths, readiness). student_id is immutable."""
    allowed = {k: v for k, v in fields.items() if k in PROFILE_FIELDS}
    if "level" in allowed and allowed["level"] not in LEVELS:
        raise ValueError(f"Unknown level: {allowed['level']}")
    if "student_name" in allowed:
        allowed["student_name"] = clean_display_name(allowed["student_name"])
    if not allowed:
        return get_profile(student_id)
    allowed["updated_at"] = _now()
    res = (get_client().table("users_profile").update(allowed)
           .eq("student_id", student_id).execute())
    return res.data[0] if res.data else None


@_db_call
def delete_profile(student_id: str) -> None:
    """Delete a learner, all their rows (cascade) and their stored files."""
    client = get_client()
    keys: dict[str, list[str]] = {b: [] for b in BUCKETS}
    for r in get_reviews(student_id):
        if r.get("notebook_path"):
            keys[BUCKET_NOTEBOOKS].append(r["notebook_path"])
        if r.get("report_path"):
            keys[BUCKET_REPORTS].append(r["report_path"])
    for d in get_datasets(student_id):
        if d.get("storage_path"):
            keys[BUCKET_DATASETS].append(d["storage_path"])
    for u in get_uploads(student_id):
        if u.get("storage_path"):
            keys[BUCKET_WORKSPACE].append(u["storage_path"])
    for bucket, paths in keys.items():
        if paths:
            client.storage.from_(bucket).remove(paths)
    client.table("users_profile").delete().eq("student_id", student_id).execute()


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

@_db_call
def upsert_progress(student_id: str, path: str, lesson: str, status: str,
                    score: int | None = None, reflection: str | None = None) -> dict[str, Any]:
    """Insert or update one (student, lesson) row. None fields are left unchanged."""
    if status not in STATUSES:
        raise ValueError(f"Invalid status: {status}")
    row: dict[str, Any] = {"student_id": student_id, "path": path, "lesson": lesson,
                           "status": status, "updated_at": _now()}
    if score is not None:
        row["score"] = max(0, min(100, int(score)))
    if reflection is not None:
        row["reflection"] = reflection
    res = (get_client().table("progress")
           .upsert(row, on_conflict="student_id,lesson").execute())
    return res.data[0]


@_db_call
def get_progress(student_id: str) -> list[dict[str, Any]]:
    """All lesson-progress rows for a learner, oldest update first."""
    res = (get_client().table("progress").select("*")
           .eq("student_id", student_id).order("updated_at").execute())
    return res.data


# ---------------------------------------------------------------------------
# Notebook reviews (+ Storage)
# ---------------------------------------------------------------------------

@_db_call
def save_review(student_id: str, filename: str, score: int, feedback: dict[str, Any],
                notebook_bytes: bytes | None = None, report_text: str | None = None) -> dict[str, Any]:
    """Upload the notebook and report to Storage, then record the review."""
    client = get_client()
    notebook_path = report_path = None
    if notebook_bytes is not None:
        notebook_path = storage_key(student_id, filename)
        client.storage.from_(BUCKET_NOTEBOOKS).upload(
            notebook_path, notebook_bytes,
            {"content-type": "application/x-ipynb+json", "upsert": "true"})
    if report_text is not None:
        stem = filename.rsplit(".", 1)[0]
        report_path = storage_key(student_id, f"{stem}_review.md")
        client.storage.from_(BUCKET_REPORTS).upload(
            report_path, report_text.encode("utf-8"),
            {"content-type": "text/markdown; charset=utf-8", "upsert": "true"})
    row = {"student_id": student_id, "filename": filename,
           "score": max(0, min(100, int(score))), "feedback": feedback,
           "notebook_path": notebook_path, "report_path": report_path}
    return client.table("notebook_reviews").insert(row).execute().data[0]


@_db_call
def get_reviews(student_id: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Notebook reviews for a learner, newest first (optionally limited)."""
    q = (get_client().table("notebook_reviews").select("*")
         .eq("student_id", student_id).order("created_at", desc=True))
    if limit:
        q = q.limit(limit)
    return q.execute().data


# ---------------------------------------------------------------------------
# Generated datasets (+ Storage)
# ---------------------------------------------------------------------------

@_db_call
def save_dataset(student_id: str, domain: str, difficulty: str, rows: int,
                 dataset_name: str, csv_bytes: bytes | None = None) -> dict[str, Any]:
    """Upload a generated CSV to the 'datasets' bucket and record it."""
    client = get_client()
    storage_path = None
    if csv_bytes is not None:
        storage_path = storage_key(student_id, dataset_name)
        client.storage.from_(BUCKET_DATASETS).upload(
            storage_path, csv_bytes, {"content-type": "text/csv; charset=utf-8", "upsert": "true"})
    row = {"student_id": student_id, "domain": domain, "difficulty": difficulty,
           "rows": int(rows), "dataset_name": dataset_name, "storage_path": storage_path}
    return client.table("generated_datasets").insert(row).execute().data[0]


@_db_call
def get_datasets(student_id: str) -> list[dict[str, Any]]:
    """Generated datasets for a learner, newest first."""
    res = (get_client().table("generated_datasets").select("*")
           .eq("student_id", student_id).order("created_at", desc=True).execute())
    return res.data


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

@_db_call
def download_file(bucket: str, path: str) -> bytes:
    """Download a stored object's bytes from one of the app's private buckets."""
    if bucket not in BUCKETS:
        raise ValueError(f"Unknown bucket: {bucket}")
    return get_client().storage.from_(bucket).download(path)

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

import functools
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from database.errors import SCHEMA_FIX, ErrorInfo, describe
from database.supabase_client import get_client, last_http_status, reset_last_http_status

LEVELS = ["Beginner", "Intermediate", "Advanced"]
STATUSES = ("in_progress", "completed")
BUCKET_NOTEBOOKS = "notebooks"
BUCKET_DATASETS = "datasets"
BUCKET_REPORTS = "reports"
BUCKET_WORKSPACE = "workspace"
BUCKETS = (BUCKET_NOTEBOOKS, BUCKET_DATASETS, BUCKET_REPORTS, BUCKET_WORKSPACE)
# Core tables: the app cannot run without them (checked at startup, components/schema_guard.py).
REQUIRED_TABLES = ("student_id_counters", "users_profile", "progress", "notebook_reviews",
                   "generated_datasets")
# Feature tables added in later releases: when missing, only that feature is disabled.
FEATURE_TABLES = {"uploaded_datasets": "Dataset Workspace"}
TABLES = REQUIRED_TABLES + tuple(FEATURE_TABLES)
UPLOADS_TABLE = "uploaded_datasets"
UPLOAD_CONTENT_TYPES = {"csv": "text/csv; charset=utf-8", "parquet": "application/octet-stream",
                        "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}

STUDENT_ID_RE = re.compile(r"^MLA-(\d{4})-(\d{4,})$")
_LOOSE_ID_RE = re.compile(r"^MLA-?(\d{4})-?(\d{1,7})$")
NAME_RE = re.compile(r"^[^\W\d_](?:[^\W\d_]|[ '\-.])*$", re.UNICODE)
PROFILE_FIELDS = ("student_name", "goal", "level", "learning_path", "recommended_path", "readiness")

T = TypeVar("T")
log = logging.getLogger("ml_mentor_ai.database")


class DatabaseError(RuntimeError):
    """A Supabase / storage call failed.

    ``str(exc)`` is a short, learner-safe sentence. ``operation`` names the
    models function that failed and ``info`` (database.errors.ErrorInfo) holds
    the exception type, error code, HTTP status, server message, likely cause
    and fix. The original exception is chained as ``__cause__``.
    """

    def __init__(self, message: str, operation: str = "", info: ErrorInfo | None = None) -> None:
        super().__init__(message)
        self.operation = operation
        self.info = info


def _db_call(fn: Callable[..., T]) -> Callable[..., T]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        """Run the wrapped call, converting backend errors to DatabaseError."""
        reset_last_http_status()
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError, DatabaseError):  # bad input / programming errors: surface as-is
            raise
        except Exception as exc:  # network, PostgREST, storage...
            info = describe(exc, last_http_status())
            log.error("Database operation %s() failed: %s | cause: %s", fn.__name__, info.summary(),
                      info.cause, exc_info=exc)
            raise DatabaseError(f"Database operation {fn.__name__}() failed. {info.cause}",
                                operation=f"{fn.__name__}()", info=info) from exc
    return wrapper


_unavailable_tables: set[str] = set()


def set_unavailable_tables(names: Any) -> None:
    """Record feature tables found missing in the live database (startup schema check)."""
    _unavailable_tables.clear()
    _unavailable_tables.update(n for n in names if n in FEATURE_TABLES)


def table_available(name: str) -> bool:
    """False when a feature table is known to be missing from the live database."""
    return name not in _unavailable_tables


def _feature_missing_error(operation: str, table: str) -> DatabaseError:
    feature = FEATURE_TABLES[table]
    info = ErrorInfo(exc_type="SchemaOutOfDate", message=f"Table public.{table} does not exist.",
                     code="PGRST205", status="404", reason="Not Found", category="missing_table",
                     cause=f"The {feature} needs table '{table}', which is not in the database yet.",
                     fix=SCHEMA_FIX, missing=table)
    return DatabaseError(f"The {feature} is not set up yet: table '{table}' is missing. "
                         "Re-run database/schema.sql in Supabase.", operation=operation, info=info)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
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


def is_valid_student_id(value: str) -> bool:
    """True for canonical IDs such as ``MLA-2026-0001``."""
    return bool(STUDENT_ID_RE.match(value or ""))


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


def safe_filename(filename: str) -> str:
    """Make a user-supplied file name safe for storage keys."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", filename or "file").strip("._")
    return cleaned[:120] or "file"


def storage_key(student_id: str, filename: str) -> str:
    """``MLA-2026-0001/20261209T101500123456Z_notebook.ipynb``."""
    if not is_valid_student_id(student_id):
        raise ValueError(f"Invalid student_id: {student_id!r}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{student_id}/{stamp}_{safe_filename(filename)}"


# ---------------------------------------------------------------------------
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

    Returns [] when the uploaded_datasets table is missing (schema.sql not
    re-run after upgrading), so Home and My Progress keep working.
    """
    if not table_available(UPLOADS_TABLE):
        return []
    try:
        res = (get_client().table(UPLOADS_TABLE).select("*")
               .eq("student_id", student_id).order("updated_at", desc=True).execute())
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == UPLOADS_TABLE:
            log.warning("Table %s is missing; the Dataset Workspace is disabled until schema.sql "
                        "is re-run.", UPLOADS_TABLE)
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
# Storage
# ---------------------------------------------------------------------------

@_db_call
def download_file(bucket: str, path: str) -> bytes:
    """Download a stored object's bytes from one of the app's private buckets."""
    if bucket not in BUCKETS:
        raise ValueError(f"Unknown bucket: {bucket}")
    return get_client().storage.from_(bucket).download(path)

"""Data-layer plumbing shared by models.py and workspace_store.py.

Table and bucket names, the DatabaseError raised by every data function, the
_db_call decorator that classifies failures (database/errors.py), the registry
of feature tables found missing at startup, and storage key helpers.
"""

from __future__ import annotations

import functools
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from database.errors import ErrorInfo, describe, setup_fix
from database.supabase_client import last_http_status, reset_last_http_status

BUCKET_NOTEBOOKS = "notebooks"
BUCKET_DATASETS = "datasets"
BUCKET_REPORTS = "reports"
BUCKET_WORKSPACE = "workspace"
BUCKETS = (BUCKET_NOTEBOOKS, BUCKET_DATASETS, BUCKET_REPORTS, BUCKET_WORKSPACE)

# Core tables: the app cannot run without them (checked at startup, components/schema_guard.py).
REQUIRED_TABLES = ("student_id_counters", "users_profile", "progress", "notebook_reviews",
                   "generated_datasets")
# Feature tables added in later migrations: when missing, only that feature is disabled.
FEATURE_TABLES = {"uploaded_datasets": "Dataset Workspace", "decision_journal": "Decision Journal",
                  "portfolio_projects": "Portfolio Builder", "stage_predictions": "Project Coach",
                  "project_events": "Project Analytics", "ai_usage": "AI cost tracking"}
TABLES = REQUIRED_TABLES + tuple(FEATURE_TABLES)
# Infrastructure tables the app never reads or writes directly (database/migrator.py does).
INFRA_TABLES = ("schema_migrations",)
UPLOADS_TABLE = "uploaded_datasets"
JOURNAL_TABLE = "decision_journal"
PORTFOLIO_TABLE = "portfolio_projects"
PREDICTIONS_TABLE = "stage_predictions"
EVENTS_TABLE = "project_events"
AI_USAGE_TABLE = "ai_usage"
PORTFOLIO_FIELDS = ("title", "problem_statement", "audience", "key_findings", "limitations", "next_steps",
                    "what_i_learned")
UPLOAD_CONTENT_TYPES = {"csv": "text/csv; charset=utf-8", "parquet": "application/octet-stream",
                        "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}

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
                     fix=setup_fix("table", table), missing=table)
    return DatabaseError(f"The {feature} is not set up yet: table '{table}' is missing{migration_label(table)}. "
                         "Apply pending migration(s) in System Diagnostics.", operation=operation, info=info)


def migration_label(table: str) -> str:
    """' (created by migration 005 project_coach)', or '' when unknown."""
    try:
        from database import migrator

        m = migrator.created_by("table", table)
    except Exception:
        return ""
    return f" (created by migration {m.label})" if m else ""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Identifiers and storage keys
# ---------------------------------------------------------------------------

STUDENT_ID_RE = re.compile(r"^MLA-(\d{4})-(\d{4,})$")


def is_valid_student_id(value: str) -> bool:
    """True for canonical IDs such as ``MLA-2026-0001``."""
    return bool(STUDENT_ID_RE.match(value or ""))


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

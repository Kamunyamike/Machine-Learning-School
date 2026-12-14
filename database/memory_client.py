"""In-memory stand-in for the Supabase client ("demo mode").

It implements the small subset of the supabase-py API that ``models.py`` uses:

    client.table(name).select("*").eq(col, v).ilike(col, v).order(col, desc=True).limit(n).execute()
    client.table(name).insert(row).execute()
    client.table(name).upsert(row, on_conflict="a,b").execute()
    client.table(name).update(fields).eq(col, v).execute()
    client.table(name).delete().eq(col, v).execute()
    client.storage.from_(bucket).upload(path, bytes, {"content-type": ..., "upsert": "true"})
    client.storage.from_(bucket).download(path) / .remove([paths]) / .list(prefix)

It is used when Supabase secrets are missing (local demo, first-run on Cloud)
and by the test suite. It mirrors the constraints in ``schema.sql`` that the
app relies on: the sequential student_id column default (allocate_student_id),
unique student_id, UNIQUE(student_id, lesson), the student_id format check,
foreign keys and ON DELETE CASCADE. Data lives only as long as the process.
"""

from __future__ import annotations

import copy
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


class MemoryAPIError(Exception):
    """Raised for constraint violations, like PostgREST's APIError."""


@dataclass
class Response:
    """Result of ``execute()``: ``.data`` is a list of row dicts, like supabase-py."""
    data: list[dict[str, Any]]


# table -> column tuples that must be unique
UNIQUE = {
    "users_profile": [("student_id",)],
    "progress": [("student_id", "lesson")],
    "portfolio_projects": [("upload_id",)],
    "project_events": [("project_key", "event")],
}
STUDENT_ID_RE = re.compile(r"^MLA-[0-9]{4}-[0-9]{4,}$")


def format_student_id(year: int, number: int) -> str:
    """Same format as allocate_student_id() in schema.sql: MLA-2026-0001."""
    return f"MLA-{year:04d}-{number:04d}"
# Timestamp columns that Postgres fills with DEFAULT now() (kept in step with
# schema.sql by database/schema_consistency.py).
CREATED_AT_TABLES = ("users_profile", "notebook_reviews", "generated_datasets", "uploaded_datasets",
                     "decision_journal", "portfolio_projects", "stage_predictions", "project_events", "ai_usage")
UPDATED_AT_TABLES = ("users_profile", "progress", "uploaded_datasets", "decision_journal",
                     "portfolio_projects", "stage_predictions")
CHILD_TABLES = ("progress", "notebook_reviews", "generated_datasets", "uploaded_datasets",
                "decision_journal", "portfolio_projects", "stage_predictions", "project_events")
DEFAULTS = {
    "users_profile": {"level": "Beginner", "learning_path": None,
                      "recommended_path": None, "readiness": None},
    "progress": {"status": "in_progress", "score": None, "reflection": None},
    "notebook_reviews": {"notebook_path": None, "report_path": None},
    "generated_datasets": {"storage_path": None},
    "uploaded_datasets": {"storage_path": None, "journey_stage": 0},
    "decision_journal": {"subject": "", "outcome": "", "details": {}},
    "portfolio_projects": {f: "" for f in ("title", "problem_statement", "audience", "key_findings",
                                           "limitations", "next_steps", "what_i_learned")}
                          | {"self_assessment": {}},
    "project_events": {"upload_id": None, "details": {}},
    "ai_usage": {"model": "", "operation": "", "prompt_tokens": 0, "completion_tokens": 0, "estimated_cost": 0,
                 "latency_ms": 0, "ok": True, "error_category": ""},
    "stage_predictions": {"subject": "", "predicted_choice": "", "expectation": "", "reason": "",
                          "mentor_choice": "", "actual": "", "matched": None, "details": {}},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Query:
    def __init__(self, db: "MemoryClient", table: str):
        self.db, self.table = db, table
        self.op = "select"
        self.payload: Any = None
        self.on_conflict: list[str] = []
        self.filters: list[tuple[str, str, Any]] = []
        self.order_by: tuple[str, bool] | None = None
        self.limit_n: int | None = None
        self.offset = 0
        self.ignore_duplicates = False

    # --- operations ---------------------------------------------------------
    def select(self, *_cols: str, **_kw: Any) -> "_Query":
        """Start a SELECT (column projection is ignored: whole rows are returned)."""
        self.op = "select"
        return self

    def insert(self, data: dict | list, **_kw: Any) -> "_Query":
        """Start an INSERT of one row or a list of rows."""
        self.op, self.payload = "insert", data
        return self

    def upsert(self, data: dict | list, on_conflict: str = "", ignore_duplicates: bool = False,
               **_kw: Any) -> "_Query":
        """Start an INSERT … ON CONFLICT (on_conflict columns) DO UPDATE (or DO NOTHING when ignoring duplicates)."""
        self.op, self.payload = "upsert", data
        self.on_conflict = [c.strip() for c in on_conflict.split(",") if c.strip()]
        self.ignore_duplicates = ignore_duplicates
        return self

    def update(self, data: dict, **_kw: Any) -> "_Query":
        """Start an UPDATE of the matching rows with ``data``."""
        self.op, self.payload = "update", data
        return self

    def delete(self, **_kw: Any) -> "_Query":
        """Start a DELETE of the matching rows (cascades from users_profile)."""
        self.op = "delete"
        return self

    # --- modifiers ----------------------------------------------------------
    def eq(self, col: str, value: Any) -> "_Query":
        """Filter: column equals value."""
        self.filters.append(("eq", col, value))
        return self

    def ilike(self, col: str, pattern: str) -> "_Query":
        """Filter: case-insensitive equality (patterns without wildcards)."""
        self.filters.append(("ilike", col, pattern))
        return self

    def order(self, col: str, desc: bool = False, **_kw: Any) -> "_Query":
        """Sort the result by ``col``."""
        self.order_by = (col, desc)
        return self

    def range(self, start: int, end: int, **_kw: Any) -> "_Query":
        """Return rows start..end inclusive (PostgREST paging)."""
        self.offset, self.limit_n = start, end - start + 1
        return self

    def limit(self, n: int, **_kw: Any) -> "_Query":
        """Return at most ``n`` rows."""
        self.limit_n = n
        return self

    # --- execution ----------------------------------------------------------
    def _match(self, row: dict) -> bool:
        for kind, col, value in self.filters:
            if kind == "eq" and row.get(col) != value:
                return False
            if kind == "ilike" and str(row.get(col, "")).lower() != str(value).lower():
                return False
        return True

    def execute(self) -> Response:
        """Run the query against the in-memory tables and return a Response."""
        with self.db.lock:
            rows = self.db.tables.setdefault(self.table, [])
            if self.op == "select":
                out = [r for r in rows if self._match(r)]
                if self.order_by:
                    col, desc = self.order_by
                    out.sort(key=lambda r: (r.get(col) is None, r.get(col)), reverse=desc)
                if self.limit_n is not None:
                    out = out[self.offset: self.offset + self.limit_n]
                return Response(copy.deepcopy(out))
            if self.op in ("insert", "upsert"):
                items = self.payload if isinstance(self.payload, list) else [self.payload]
                written = [self._write(rows, dict(i)) for i in items]
                return Response([copy.deepcopy(w) for w in written if w is not None])
            if self.op == "update":
                out = []
                for r in rows:
                    if self._match(r):
                        r.update(copy.deepcopy(self.payload))
                        out.append(copy.deepcopy(r))
                return Response(out)
            if self.op == "delete":
                gone = [r for r in rows if self._match(r)]
                self.db.tables[self.table] = [r for r in rows if not self._match(r)]
                if self.table == "users_profile":  # ON DELETE CASCADE
                    ids = {g["student_id"] for g in gone}
                    for child in CHILD_TABLES:
                        self.db.tables[child] = [
                            r for r in self.db.tables.get(child, []) if r["student_id"] not in ids]
                return Response(copy.deepcopy(gone))
        raise MemoryAPIError(f"Unsupported operation {self.op}")

    def _key(self, row: dict, cols: tuple[str, ...]) -> tuple:
        return tuple(row.get(c) for c in cols)

    def _write(self, rows: list[dict], item: dict) -> dict | None:
        # Column default (allocate_student_id), CHECK on the id format, FKs for child rows.
        if self.table == "users_profile" and "student_id" not in item:
            year = datetime.now(timezone.utc).year
            self.db.id_counters[year] = self.db.id_counters.get(year, 0) + 1
            item["student_id"] = format_student_id(year, self.db.id_counters[year])
        if self.table == "users_profile" and not STUDENT_ID_RE.match(str(item.get("student_id", ""))):
            raise MemoryAPIError('new row violates check constraint "users_profile_student_id_check"')
        if self.table in CHILD_TABLES:
            ids = {r["student_id"] for r in self.db.tables.get("users_profile", [])}
            if item.get("student_id") not in ids:
                raise MemoryAPIError(
                    f'insert or update on table "{self.table}" violates foreign key constraint')
        if self.op == "upsert" and self.on_conflict:
            cols = tuple(self.on_conflict)
            for r in rows:
                if self._key(r, cols) == self._key(item, cols):
                    if self.ignore_duplicates:  # ON CONFLICT DO NOTHING: nothing is returned
                        return None
                    r.update(item)  # PostgREST updates only the columns sent
                    return r
        for cols in UNIQUE.get(self.table, []):
            if any(self._key(r, cols) == self._key(item, cols) for r in rows):
                raise MemoryAPIError(
                    f"duplicate key value violates unique constraint on {self.table}{cols}")
        self.db.next_id[self.table] = self.db.next_id.get(self.table, 0) + 1
        row = {**DEFAULTS.get(self.table, {}), **item}
        row.setdefault("id", self.db.next_id[self.table])
        now = _now()
        if self.table in CREATED_AT_TABLES:
            row.setdefault("created_at", now)
        if self.table in UPDATED_AT_TABLES:
            row.setdefault("updated_at", now)
        rows.append(row)
        return row


class _Bucket:
    def __init__(self, db: "MemoryClient", bucket: str):
        self.db, self.bucket = db, bucket

    def upload(self, path: str, file: bytes, file_options: dict | None = None) -> dict:
        """Store bytes at ``path``; fails if it exists unless file_options upsert is 'true'."""
        objects = self.db.objects.setdefault(self.bucket, {})
        upsert = str((file_options or {}).get("upsert", "false")).lower() == "true"
        if path in objects and not upsert:
            raise MemoryAPIError("The resource already exists")
        objects[path] = bytes(file)
        return {"path": path, "full_path": f"{self.bucket}/{path}"}

    def download(self, path: str, *_a: Any, **_kw: Any) -> bytes:
        """Return the bytes stored at ``path``."""
        try:
            return self.db.objects[self.bucket][path]
        except KeyError as exc:
            raise MemoryAPIError(f"Object not found: {self.bucket}/{path}") from exc

    def remove(self, paths: list[str]) -> list[dict]:
        """Delete objects; returns the ones that existed."""
        objects = self.db.objects.setdefault(self.bucket, {})
        return [{"name": p} for p in paths if objects.pop(p, None) is not None]

    def list(self, path: str = "", *_a: Any, **_kw: Any) -> list[dict]:
        """List object names directly under ``path``."""
        prefix = path.rstrip("/") + "/" if path else ""
        return [{"name": k[len(prefix):]} for k in self.db.objects.get(self.bucket, {})
                if k.startswith(prefix) and "/" not in k[len(prefix):]]


class _Storage:
    def __init__(self, db: "MemoryClient"):
        self.db = db

    def from_(self, bucket: str) -> _Bucket:
        """Select a bucket, like ``client.storage.from_('datasets')``."""
        return _Bucket(self.db, bucket)


class MemoryClient:
    """Drop-in replacement for ``supabase.Client`` for demo mode and tests."""

    is_demo = True

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tables: dict[str, list[dict]] = {}
        self.next_id: dict[str, int] = {}
        self.id_counters: dict[int, int] = {}  # mirrors public.student_id_counters
        self.objects: dict[str, dict[str, bytes]] = {}
        self.storage = _Storage(self)

    def table(self, name: str) -> _Query:
        """Start a query on ``name``, like ``client.table('progress')``."""
        return _Query(self, name)

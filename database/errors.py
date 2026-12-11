"""Turn Supabase / network exceptions into precise, actionable diagnostics.

``describe(exc)`` returns an ``ErrorInfo`` with the exception type, the
PostgREST / Storage error code and status, the server's message, and a
likely cause with the fix. It never includes secret values.

Recognised failures (see DEPLOYMENT.md, "Troubleshooting the database"):

* missing table / function        -> a pending migration (the fix names it)
* 401 / invalid API key / JWT      -> wrong SUPABASE_KEY, or a key from another project
* 42501 / permission denied / RLS  -> publishable or anon key used instead of the secret key
* bucket not found                 -> storage bucket missing
* connection / DNS / timeout       -> wrong SUPABASE_URL, or the project is paused
* invalid path (PGRST125)          -> SUPABASE_URL includes a path such as /rest/v1
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from typing import Any

SCHEMA_FIX = ("Apply pending migration(s) in System Diagnostics. Open Settings, System Diagnostics, Migrations, "
              "copy the SQL shown there into the Supabase SQL Editor and run it. Migrations only add what is "
              "missing and keep all existing data.")


def setup_fix(kind: str | None = None, name: str | None = None) -> str:
    """The migration instruction for a missing table, function, column or bucket (naming its migration)."""
    if not kind or not name:
        return SCHEMA_FIX
    try:
        from database import migrator

        return migrator.setup_fix(kind, name)
    except Exception:  # migration files unreadable: still give the workflow
        return SCHEMA_FIX


KEY_FIX = ("Set SUPABASE_KEY to the project's secret key (Settings, API Keys, 'sb_secret_...') or the "
           "legacy service_role key, from the same project as SUPABASE_URL.")
URL_FIX = ("Set SUPABASE_URL to exactly https://<project-ref>.supabase.co (no path, no trailing "
           "/rest/v1) and check that the project is not paused in the Supabase dashboard.")


@dataclass(frozen=True)
class ErrorInfo:
    """A described failure. All fields are safe to display."""

    exc_type: str
    message: str
    code: str = ""
    status: str = ""
    reason: str = ""
    category: str = "unknown"
    cause: str = ""
    fix: str = ""
    missing: str = ""          # table, function or bucket name, when known

    def summary(self) -> str:
        """One line: type, code/status and message."""
        http = f"HTTP {self.status} {self.reason}".strip() if self.status else ""
        tag = " ".join(x for x in (self.code, http) if x and x != self.status)
        return f"{self.exc_type}{f' [{tag}]' if tag else ''}: {self.message}"

    def as_dict(self) -> dict[str, str]:
        """Plain dict (for logs and the diagnostics report)."""
        return asdict(self)


def _first(*values: Any) -> str:
    for v in values:
        if v not in (None, "", "None"):
            return str(v)
    return ""


def _unwrapped_body(details: str) -> dict[str, Any] | None:
    """The JSON error body that some postgrest versions leave unparsed in ``details`` (as b'{...}')."""
    text = details.strip()
    if text.startswith(("b'", 'b"')):
        try:
            text = ast.literal_eval(text).decode("utf-8", "replace")
        except (ValueError, SyntaxError):
            return None
    try:
        body = json.loads(text)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _raw_fields(exc: BaseException) -> tuple[str, str, str, str]:
    """(message, code, status, details) from postgrest, storage3, httpx or plain exceptions."""
    message = _first(getattr(exc, "message", None), str(exc), repr(exc))
    code = _first(getattr(exc, "code", None))
    status = _first(getattr(exc, "status", None), getattr(exc, "status_code", None))
    details = _first(getattr(exc, "details", None), getattr(exc, "hint", None))
    if message == "JSON could not be generated":  # postgrest <2.34 on some error responses
        body = _unwrapped_body(details)
        if body:
            if code.isdigit() and len(code) == 3 and not status:
                status = code
            message = _first(body.get("message"), body.get("msg"), body.get("error_description"),
                             body.get("error"), message)
            code = _first(body.get("code"), code if code != status else "")
            details = _first(body.get("details"), body.get("hint"))
    response = getattr(exc, "response", None)
    if response is not None and not status:
        status = _first(getattr(response, "status_code", None))
    if code.isdigit() and len(code) == 3 and not status:  # postgrest puts the HTTP status in code
        status = code
    return message.strip(), code, status, details


def _match(pattern: str, text: str) -> str:
    m = re.search(pattern, text, re.IGNORECASE)
    return m.group(1) if m else ""


def describe(exc: BaseException, http_status: tuple[str, str] | None = None) -> ErrorInfo:
    """Classify an exception from the data layer.

    ``http_status`` is (status, reason) recorded from the HTTP response, used
    when the exception itself does not carry it (postgrest JSON errors).
    """
    exc_type = type(exc).__name__
    message, code, status, details = _raw_fields(exc)
    reason = ""
    if http_status:
        status = status or http_status[0]
        reason = http_status[1] if status == http_status[0] else ""
    text = f"{message} {details} {code}".lower()
    base = {"exc_type": exc_type, "message": message[:500], "code": code, "status": status, "reason": reason}

    if code in ("PGRST205", "42P01") or "could not find the table" in text or "does not exist" in text and "relation" in text:
        table = _match(r"table '(?:public\.)?([\w]+)'", message) or _match(r'relation "(?:public\.)?(\w+)"', message)
        return ErrorInfo(**base, category="missing_table", missing=table,
                         cause=f"Table '{table or '?'}' does not exist in the database.",
                         fix=setup_fix("table", table))
    if code in ("PGRST202", "42883") or "could not find the function" in text:
        fn = _match(r"function (?:public\.)?(\w+)", message)
        return ErrorInfo(**base, category="missing_function", missing=fn,
                         cause=f"Database function '{fn or '?'}' is missing: a migration has not been applied.",
                         fix=setup_fix("function", fn))
    if "bucket not found" in text or (exc_type == "StorageApiError" and status == "404" and "bucket" in text):
        return ErrorInfo(**base, category="missing_bucket",
                         cause="A storage bucket is missing.", fix=SCHEMA_FIX + " Or create it under Storage, "
                         "New bucket, with Public off.")
    if "row-level security" in text or code == "42501" or "permission denied" in text:
        return ErrorInfo(**base, category="permission",
                         cause="The key has no permission. This happens with the publishable or anon key, "
                               "which Row Level Security blocks.", fix=KEY_FIX)
    if (status == "401" or code in ("401", "PGRST301", "PGRST302", "PGRST303") or "invalid api key" in text
            or "jwt" in text or "unauthorized" in text or "invalid compact jws" in text):
        return ErrorInfo(**base, category="auth",
                         cause="Supabase rejected SUPABASE_KEY: it is wrong, revoked, or from a different "
                               "project than SUPABASE_URL.", fix=KEY_FIX)
    if status == "403" or code == "403":
        return ErrorInfo(**base, category="permission",
                         cause="Supabase returned 403 Forbidden: wrong key type or an RLS policy blocked "
                               "the request.", fix=KEY_FIX)
    if code == "PGRST125" or "invalid path" in text:
        return ErrorInfo(**base, category="url", cause="SUPABASE_URL contains an extra path.", fix=URL_FIX)
    if exc_type in ("ConnectError", "ConnectTimeout", "ProxyError", "RemoteProtocolError") or any(
            s in text for s in ("name or service not known", "getaddrinfo", "nodename nor servname",
                                "failed to resolve", "connection refused", "no address associated")):
        return ErrorInfo(**base, category="connection",
                         cause="Could not connect to SUPABASE_URL: the address is wrong or the project is "
                               "paused.", fix=URL_FIX)
    if exc_type in ("ReadTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException") or "timed out" in text:
        return ErrorInfo(**base, category="timeout",
                         cause="Supabase did not answer in time. A paused or waking project is the usual "
                               "cause.", fix="Open the Supabase dashboard, resume the project, then retry.")
    if exc_type == "SupabaseException" or "invalid url" in text or "invalid supabase" in text:
        return ErrorInfo(**base, category="config", cause="The Supabase client could not be created from "
                         "the configured secrets.", fix=URL_FIX + " " + KEY_FIX)
    if status == "404" or code == "404":
        return ErrorInfo(**base, category="url", cause="Supabase returned 404 Not Found: usually a wrong "
                         "SUPABASE_URL or a missing table.", fix=URL_FIX + " " + SCHEMA_FIX)
    if code in ("23505", "23503", "23514", "22P02"):
        return ErrorInfo(**base, category="data", cause="The database rejected the data (constraint check).",
                         fix="This is an application bug; report it with the operation name.")
    return ErrorInfo(**base, category="unknown", cause="Unexpected error from the data layer.",
                     fix="Open Settings, System Diagnostics, and run the checks.")

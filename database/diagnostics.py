"""System diagnostics: verify secrets, Supabase connectivity, schema, storage and OpenAI.

Used by Settings > System Diagnostics (components/diagnostics_page.py). Every
check returns a ``Check``; nothing here prints or returns secret values.

Checks, in order:
 1. Supabase credentials   SUPABASE_URL / SUPABASE_KEY present, well-formed, right key type
 2. Supabase client        the SDK client can be created
 3. Connection test        rpc('health_check') runs SELECT 1 (schema.sql defines it)
 4. Write permission       an insert the CHECK constraint must reject: proves the key can
                           write past RLS, and writes nothing
 5. Tables                 each table in models.TABLES exists
 6. Storage buckets        each bucket in models.BUCKETS exists and can be listed
 7. OpenAI                 the key works and the configured model is available
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from database import models
from database import supabase_client as sc
from database.errors import KEY_FIX, SCHEMA_FIX, describe

PASS, FAIL, WARN, SKIP = "pass", "fail", "warn", "skip"
CREDENTIALS_MISSING = "Supabase credentials missing."


@dataclass
class Check:
    """One diagnostic result."""

    group: str
    name: str
    status: str
    detail: str
    fix: str = ""
    ms: int | None = None


@dataclass
class Report:
    """All checks plus an overall verdict."""

    checks: list[Check] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def ok(self) -> bool:
        """True when no check failed."""
        return not any(c.status == FAIL for c in self.checks)

    def group(self, name: str) -> list[Check]:
        """Checks in one group, in run order."""
        return [c for c in self.checks if c.group == name]

    def failures(self) -> list[Check]:
        """Failed checks."""
        return [c for c in self.checks if c.status == FAIL]

    def as_text(self) -> str:
        """Plain-text report to paste into a support request (contains no secrets)."""
        lines = [f"ML Mentor AI diagnostics, {self.generated_at}",
                 f"Overall: {'PASS' if self.ok else 'FAIL'}"]
        for c in self.checks:
            timing = f" ({c.ms} ms)" if c.ms is not None else ""
            lines.append(f"[{c.status.upper():4}] {c.group} / {c.name}: {c.detail}{timing}")
            if c.fix and c.status in (FAIL, WARN):
                lines.append(f"       fix: {c.fix}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return {"ok": self.ok, "generated_at": self.generated_at, "checks": [asdict(c) for c in self.checks]}


def _timed(fn: Callable[[], Any]) -> tuple[Any, int]:
    t0 = time.perf_counter()
    result = fn()
    return result, int((time.perf_counter() - t0) * 1000)


def _describe(exc: BaseException):
    return describe(exc, sc.last_http_status())


def _fail(group: str, name: str, exc: BaseException, ms: int | None = None) -> Check:
    info = _describe(exc)
    return Check(group, name, FAIL, f"{info.summary()}. {info.cause}", info.fix, ms)


# ---------------------------------------------------------------------------
# Supabase
# ---------------------------------------------------------------------------

def check_credentials() -> Check:
    """SUPABASE_URL / SUPABASE_KEY in st.secrets: present, well-formed, right key type."""
    s = sc.credential_status()
    if not s["url_set"] and not s["key_set"]:
        return Check("Supabase", "Credentials", FAIL,
                     f"{CREDENTIALS_MISSING} SUPABASE_URL and SUPABASE_KEY are not in st.secrets, so the "
                     "app is running in demo mode (in-memory, nothing is saved).",
                     "Add SUPABASE_URL and SUPABASE_KEY to .streamlit/secrets.toml locally, or to App "
                     "settings, Secrets on Streamlit Cloud, then reboot the app.")
    if s["problems"]:
        return Check("Supabase", "Credentials", FAIL, " ".join(s["problems"]), KEY_FIX)
    return Check("Supabase", "Credentials", PASS,
                 f"SUPABASE_URL host {s['url_host']}; SUPABASE_KEY type: {s['key_type']}.")


def check_connection(client: Any) -> Check:
    """SELECT 1 through rpc('health_check')."""
    sc.reset_last_http_status()
    try:
        res, ms = _timed(lambda: client.rpc("health_check").execute())
    except Exception as exc:
        info = _describe(exc)
        if info.category == "missing_function":
            return Check("Supabase", "Connection test (SELECT 1)", WARN,
                         "Connected: Supabase answered, but health_check() is missing, so the database "
                         "is running an older schema.sql.", SCHEMA_FIX)
        return _fail("Supabase", "Connection test (SELECT 1)", exc)
    value = res.data[0] if isinstance(res.data, list) and res.data else res.data
    if isinstance(value, dict):
        value = next(iter(value.values()), None)
    if value == 1:
        return Check("Supabase", "Connection test (SELECT 1)", PASS, "SELECT 1 returned 1.", ms=ms)
    return Check("Supabase", "Connection test (SELECT 1)", FAIL, f"SELECT 1 returned {value!r}.", SCHEMA_FIX, ms)


def check_write_permission(client: Any) -> Check:
    """Prove the key can write past RLS without writing anything.

    Inserts a profile with an invalid student_id. The secret key reaches the
    table and the CHECK constraint rejects the row (23514): pass. The anon or
    publishable key is stopped by RLS (42501): fail.
    """
    probe = {"student_id": "DIAGNOSTIC-CHECK", "student_name": "Diagnostics", "goal": "diagnostics"}
    sc.reset_last_http_status()
    try:
        _, ms = _timed(lambda: client.table("users_profile").insert(probe).execute())
    except Exception as exc:
        info = _describe(exc)
        if info.code == "23514":
            return Check("Supabase", "Write permission (RLS)", PASS,
                         "The key can write to tables; the test row was rejected by the student_id "
                         "check, so nothing was saved.")
        return _fail("Supabase", "Write permission (RLS)", exc)
    client.table("users_profile").delete().eq("student_id", probe["student_id"]).execute()
    return Check("Supabase", "Write permission (RLS)", WARN,
                 "The key can write, but users_profile accepted an invalid student_id: the CHECK "
                 "constraint is missing (older schema). The test row was deleted.", SCHEMA_FIX, ms)


def check_tables(client: Any) -> list[Check]:
    """Each required table exists and is readable."""
    out = []
    for table in models.TABLES:
        sc.reset_last_http_status()
        try:
            _, ms = _timed(lambda t=table: client.table(t).select("*").limit(1).execute())
            out.append(Check("Tables", table, PASS, "Exists.", ms=ms))
        except Exception as exc:
            info = _describe(exc)
            if info.category == "missing_table":
                effect = (f" The {models.FEATURE_TABLES[table]} is disabled until it exists; the rest of "
                          "the app works." if table in models.FEATURE_TABLES else
                          " The app cannot run without it.")
                out.append(Check("Tables", table, FAIL,
                                 f"Missing: table public.{table} does not exist.{effect}", SCHEMA_FIX))
            else:
                out.append(_fail("Tables", table, exc))
    return out


def _bucket_names(client: Any) -> set[str] | None:
    try:
        buckets = client.storage.list_buckets()
    except Exception:
        return None
    return {getattr(b, "name", None) or getattr(b, "id", None) or
            (b.get("name") if isinstance(b, dict) else str(b)) for b in buckets}


def check_buckets(client: Any) -> list[Check]:
    """Each required bucket exists and can be listed."""
    names = _bucket_names(client)
    out = []
    for bucket in models.BUCKETS:
        if names is not None and bucket not in names:
            out.append(Check("Storage", bucket, FAIL, f"Missing: bucket '{bucket}' does not exist.",
                             SCHEMA_FIX + " Or create it under Storage, New bucket, with Public off."))
            continue
        sc.reset_last_http_status()
        try:
            _, ms = _timed(lambda b=bucket: client.storage.from_(b).list("", {"limit": 1}))
            out.append(Check("Storage", bucket, PASS, "Exists and is accessible.", ms=ms))
        except Exception as exc:
            info = _describe(exc)
            if info.category == "missing_bucket" or (info.status == "404" and names is None):
                out.append(Check("Storage", bucket, FAIL, f"Missing: bucket '{bucket}' does not exist.",
                                 info.fix))
            else:
                out.append(_fail("Storage", bucket, exc))
    return out


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

def check_openai() -> Check:
    """The OpenAI key works and the configured model is available."""
    from services import openai_client

    key = openai_client.get_api_key()
    if not key:
        return Check("OpenAI", "API", FAIL, "OPENAI_API_KEY is missing from st.secrets; the AI features "
                     "run in offline mode.", "Add OPENAI_API_KEY to the app secrets.")
    model = openai_client.get_model()
    try:
        client = openai_client.get_client().with_options(timeout=15, max_retries=0)
        _, ms = _timed(lambda: client.models.retrieve(model))
    except Exception as exc:
        status = getattr(exc, "status_code", "")
        hint = {401: "The key is invalid or revoked: create a new one at platform.openai.com.",
                403: "The key's project cannot use this model, or the region is not supported.",
                404: f"Model '{model}' is not available to this key: set OPENAI_MODEL.",
                429: "Quota exceeded: add billing or raise the limit."}.get(status, "Check the key and network.")
        return Check("OpenAI", "API", FAIL, f"{type(exc).__name__}"
                     f"{f' [HTTP {status}]' if status else ''}: {str(exc)[:300]}", hint)
    return Check("OpenAI", "API", PASS, f"Connected; model {model} is available.", ms=ms)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def run_all(include_openai: bool = True) -> Report:
    """Run every check. Supabase checks are skipped when the credentials are unusable."""
    report = Report()
    cred = check_credentials()
    report.checks.append(cred)
    if cred.status == FAIL:
        for name in ("Supabase client", "Connection test (SELECT 1)", "Write permission (RLS)"):
            report.checks.append(Check("Supabase", name, SKIP, "Skipped: fix the credentials first."))
        report.checks += [Check("Tables", t, SKIP, "Skipped.") for t in models.TABLES]
        report.checks += [Check("Storage", b, SKIP, "Skipped.") for b in models.BUCKETS]
    else:
        try:
            client = sc.get_client()
            report.checks.append(Check("Supabase", "Supabase client", PASS, "Client created."))
        except Exception as exc:
            report.checks.append(_fail("Supabase", "Supabase client", exc))
            client = None
        if client is not None:
            conn = check_connection(client)
            report.checks.append(conn)
            reachable = conn.status != FAIL or describe_category(conn) not in ("connection", "timeout", "config", "auth")
            if reachable:
                report.checks.append(check_write_permission(client))
                report.checks += check_tables(client)
                report.checks += check_buckets(client)
            else:
                report.checks.append(Check("Supabase", "Write permission (RLS)", SKIP, "Skipped: not connected."))
                report.checks += [Check("Tables", t, SKIP, "Skipped: not connected.") for t in models.TABLES]
                report.checks += [Check("Storage", b, SKIP, "Skipped: not connected.") for b in models.BUCKETS]
    if include_openai:
        report.checks.append(check_openai())
    return report


def describe_category(check: Check) -> str:
    """Rough failure category of a connection check, from its detail text."""
    text = check.detail.lower()
    for category, needles in (("connection", ("could not connect",)), ("timeout", ("did not answer",)),
                              ("auth", ("rejected supabase_key",)), ("config", ("could not be created",))):
        if any(n in text for n in needles):
            return category
    return "other"

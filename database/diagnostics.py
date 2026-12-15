"""System diagnostics: verify secrets, Supabase connectivity, schema, storage and the AI gateway.

Used by Settings > System Diagnostics (components/diagnostics_page.py). Every
check returns a ``Check``; nothing here prints or returns secret values.

Checks, in order:
 1. Supabase credentials   SUPABASE_URL / SUPABASE_KEY present, well-formed, right key type
 2. Supabase client        the SDK client can be created
 3. Connection test        rpc('health_check') runs SELECT 1 (created by migration 002)
 4. Write permission       an insert the CHECK constraint must reject: proves the key can
                           write past RLS, and writes nothing
 5. Tables                 each table in models.TABLES exists
 6. Storage buckets        each bucket in models.BUCKETS exists and can be listed
 7. AI providers          gateway mode (configured and effective), each provider's health from
                           live traffic, the Offline Mentor, and the monthly budget. Nothing is
                           sent to a provider unless an administrator runs a live test.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from database import models
from database import supabase_client as sc
from database.errors import KEY_FIX, SCHEMA_FIX, describe, setup_fix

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
                         "Connected: Supabase answered, but health_check() is missing, so a migration has "
                         "not been applied.", setup_fix("function", "health_check"))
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
                 "constraint is missing (older schema). The test row was deleted.",
                 setup_fix("table", "users_profile"), ms)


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
                                 f"Missing: table public.{table} does not exist.{effect}",
                                 setup_fix("table", table)))
            else:
                out.append(_fail("Tables", table, exc))
    return out


def check_migrations(client: Any) -> Check:
    """Compare public.schema_migrations with database/migrations/ (pending ones fail, with their labels)."""
    from database import migrator

    latest = migrator.latest_version()
    sc.reset_last_http_status()
    try:
        applied = migrator.applied_versions(client)
    except Exception as exc:
        return _fail("Migrations", "Applied migrations", exc)
    todo = migrator.pending(applied)
    if applied is None:
        return Check("Migrations", "Applied migrations", FAIL,
                     "The schema_migrations table does not exist: this database predates migrations. "
                     f"Pending: {', '.join(m.label for m in todo)}.",
                     "Run the pending migrations shown below (they are idempotent and keep existing data).")
    if todo:
        return Check("Migrations", "Applied migrations", FAIL,
                     f"{len(applied)} of {latest} applied. Pending: {', '.join(m.label for m in todo)}.",
                     "Run the pending migrations shown below in the Supabase SQL Editor, in order.")
    return Check("Migrations", "Applied migrations", PASS, f"All {latest} migrations applied "
                 f"(latest: {migrator.discover()[-1].label}).")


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
                             setup_fix("bucket", bucket) + " Or create it under Storage, New bucket, with "
                             "Public off."))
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
# AI health check (every provider of the AI gateway)
# ---------------------------------------------------------------------------

AI_GROUP = "AI providers"


def _provider_check(p: Any, mode_chain: tuple[str, ...], mode: str, test: bool) -> Check:
    """One external provider: configured, used by the current mode, and (optionally) a live test."""
    from services.ai_gateway.health_monitor import monitor
    from services.ai_gateway.provider_base import GenerateRequest, ProviderError

    name = p.name
    if not p.enabled():
        return Check(AI_GROUP, name, SKIP, f"Not configured (set {', '.join(p.missing_config())}).")
    if p.key not in mode_chain and not test:
        if p.key == "openrouter" and mode == "FREE_ONLY":
            return Check(AI_GROUP, name, WARN, f"Configured with {p.model()}, which is not a free OpenRouter model, "
                         "so FREE_ONLY does not use it.", "Set OPENROUTER_MODEL to a model ID ending in :free, or "
                         "to openrouter/free.")
        return Check(AI_GROUP, name, SKIP, f"Configured ({p.model()}), not used in {mode}: no calls are made.")
    if test:
        request = GenerateRequest("diagnostics.test", [{"role": "user", "content": "Reply with OK."}],
                                  offline=lambda: "OK", max_tokens=5, temperature=0)
        started = time.perf_counter()
        try:
            completion = p.complete(request)
        except ProviderError as err:
            ms = (time.perf_counter() - started) * 1000
            monitor.record_failure(p.key, ms, err.info.category, err.info.summary(), err.info.retry_after_s)
            return Check(AI_GROUP, name, FAIL, f"{p.model()}: {err.info.title} ({err.info.exc_type}"
                         f"{', ' + err.info.code if err.info.code else ''}). The gateway skips it and fails over.",
                         err.info.recommendation, int(ms))
        ms = (time.perf_counter() - started) * 1000
        monitor.record_success(p.key, ms)
        return Check(AI_GROUP, name, PASS, f"{p.model()}: completion succeeded ({completion.usage.total} tokens).",
                     ms=int(ms))
    h = monitor.status(p.key, True, True)
    avg = f", average {h['avg_latency_ms']} ms" if h["avg_latency_ms"] is not None else ""
    if h["reachable"] is None:
        return Check(AI_GROUP, name, SKIP, f"Configured ({p.model()}); no requests yet{avg}. Use Test providers "
                     "in AI Configuration for a live check.")
    if h["state"] == "red":
        return Check(AI_GROUP, name, FAIL, f"{p.model()}: {h['last_error']}. Skipped for {h['cooldown_s']} s; "
                     "requests fail over to the next provider.", "See AI Configuration for the cause.")
    if h["state"] == "yellow":
        return Check(AI_GROUP, name, WARN, f"{p.model()}: last call failed ({h['last_category']}); retried in "
                     f"{h['cooldown_s']} s{avg}.")
    return Check(AI_GROUP, name, PASS, f"{p.model()}: answering{avg}.")


def check_ai(test_external: bool = False) -> list[Check]:
    """AI gateway health: mode, each provider, the Offline Mentor and the budget.

    Without ``test_external`` nothing is sent to any provider (diagnostics never spend money);
    provider status comes from live traffic. Administrators run live tests from AI Configuration.
    """
    from services.ai_gateway import GenerateRequest, gateway
    from services.ai_gateway import cost_tracker as ct
    from services.ai_gateway import provider_factory as pf

    state = gateway.mode()
    detail = f"Configured {state.configured} ({state.source}); effective {state.effective}."
    out = [Check(AI_GROUP, "Provider mode", WARN if state.reason else PASS,
                 detail + (f" Reason: {state.reason}." if state.reason else ""),
                 "Learners are served by the Offline Mentor meanwhile; nothing is interrupted." if state.reason else "")]
    chain = tuple(pf.keys(state.configured))  # paused providers still belong to the configured mode
    for key in pf.listed()[:-1]:
        out.append(_provider_check(pf.provider(key), chain, state.configured, test_external))
    started = time.perf_counter()
    reply = pf.provider("offline").complete(GenerateRequest("diagnostics.offline", [], offline=lambda: "")).text
    out.append(Check(AI_GROUP, "Offline Mentor", PASS if reply else FAIL,
                     "Always available: answers from the lesson, dataset profile, journal, roadmap, rubric and "
                     "reflection scores.", ms=int((time.perf_counter() - started) * 1000)))
    cost = ct.tracker.status()
    if cost["level"] == ct.NO_BUDGET:
        free = state.configured in (pf.OFFLINE_ONLY, pf.FREE_ONLY)
        out.append(Check(AI_GROUP, "Monthly budget", PASS if free else WARN,
                         f"No MONTHLY_AI_BUDGET set; estimated spend this month {cost['spent']:.4f} USD"
                         + (f" ({state.configured} calls no paid provider)." if free else "."),
                         "" if free else "Set MONTHLY_AI_BUDGET to cap external AI spending."))
    else:
        level = {ct.OK: PASS, ct.WARNING: WARN, ct.EXHAUSTED: FAIL}[cost["level"]]
        out.append(Check(AI_GROUP, "Monthly budget", level, f"{cost['spent']:.4f} of {cost['budget']:.2f} USD "
                         f"({cost['pct']:g}%) this month.",
                         {WARN: "Over 80% of the budget: raise MONTHLY_AI_BUDGET or expect OFFLINE_ONLY soon.",
                          FAIL: "Budget reached: running OFFLINE_ONLY until next month or a higher "
                                "MONTHLY_AI_BUDGET."}.get(level, "")))
    answer = gateway.last_answer
    out.append(Check(AI_GROUP, "Last answer", PASS if answer else SKIP, describe_last_answer(answer)))
    return out


def describe_last_answer(answer: dict[str, Any] | None) -> str:
    """Which provider answered the latest AI request on this server, and what failed before it."""
    if not answer:
        return "No AI request since the server started."
    when = answer["at"].strftime("%Y-%m-%d %H:%M:%S UTC")
    model = f" ({answer['model']})" if answer["model"] else ""
    text = f"{answer['provider']}{model} answered {answer['operation']} at {when}"
    text += f" in {answer['latency_ms']} ms" if not answer["offline"] else ""
    failed = "; ".join(f"{a['provider']}: {a['category']}" for a in answer["attempts"])
    if failed:
        return text + f", after {failed}."
    return text + (f" (no provider was tried: {answer['reason']})." if answer.get("reason") else ".")


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------

def run_all(include_ai: bool = True) -> Report:
    """Run every check. Supabase checks are skipped when the credentials are unusable."""
    report = Report()
    cred = check_credentials()
    report.checks.append(cred)
    if cred.status == FAIL:
        for name in ("Supabase client", "Connection test (SELECT 1)", "Write permission (RLS)"):
            report.checks.append(Check("Supabase", name, SKIP, "Skipped: fix the credentials first."))
        report.checks.append(Check("Migrations", "Applied migrations", SKIP, "Skipped: fix the credentials first."))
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
                report.checks.append(check_migrations(client))
                report.checks.append(check_write_permission(client))
                report.checks += check_tables(client)
                report.checks += check_buckets(client)
            else:
                report.checks.append(Check("Migrations", "Applied migrations", SKIP, "Skipped: not connected."))
                report.checks.append(Check("Supabase", "Write permission (RLS)", SKIP, "Skipped: not connected."))
                report.checks += [Check("Tables", t, SKIP, "Skipped: not connected.") for t in models.TABLES]
                report.checks += [Check("Storage", b, SKIP, "Skipped: not connected.") for b in models.BUCKETS]
    if include_ai:
        report.checks += check_ai()
    return report


def describe_category(check: Check) -> str:
    """Rough failure category of a connection check, from its detail text."""
    text = check.detail.lower()
    for category, needles in (("connection", ("could not connect",)), ("timeout", ("did not answer",)),
                              ("auth", ("rejected supabase_key",)), ("config", ("could not be created",))):
        if any(n in text for n in needles):
            return category
    return "other"

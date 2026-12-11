"""Settings > System Diagnostics: a green/red health check of every external dependency.

Reachable before onboarding too, because a broken database also breaks
onboarding. Shows no secret values.
"""

from __future__ import annotations

import streamlit as st

from components import schema_guard
from components.errors import LAST_ERROR_KEY, debug_mode
from components.ui import esc, page_header, section
from database import diagnostics as dx
from database import migrator
from database import models
from database import supabase_client as sc
from services import openai_client

REPORT_KEY = "diag_report"
RELEASE_KEY = "release_report"
LABELS = {dx.PASS: "Pass", dx.FAIL: "Fail", dx.WARN: "Warning", dx.SKIP: "Skipped"}


def _status_card(label: str, ok: bool | None, value: str, sub: str) -> str:
    cls = "pass" if ok else ("fail" if ok is False else "warn")
    return (f"<div class='mm-card'><div class='mm-label'>{esc(label)}</div>"
            f"<div class='mm-value mm-status-{cls}' style='font-size:1.25rem'>"
            f"<span class='mm-dot {cls}'></span>{esc(value)}</div>"
            f"<div class='mm-meta'>{esc(sub)}</div></div>")


def _rows(checks: list[dx.Check]) -> str:
    items = []
    for c in checks:
        timing = f", {c.ms} ms" if c.ms is not None else ""
        fix = (f"<div class='mm-meta' style='margin-top:.25rem'>Fix: {esc(c.fix)}</div>"
               if c.fix and c.status in (dx.FAIL, dx.WARN) else "")
        items.append(
            f"<li style='display:block'><div style='display:flex;justify-content:space-between;gap:1rem'>"
            f"<span><span class='mm-dot {c.status}'></span><strong>{esc(c.name)}</strong></span>"
            f"<span class='mm-meta mm-status-{c.status}'>{LABELS[c.status]}{timing}</span></div>"
            f"<div class='mm-meta' style='margin:.2rem 0 0 1.1rem'>{esc(c.detail)}</div>"
            f"<div style='margin-left:1.1rem'>{fix}</div></li>")
    return "<ul class='mm-list'>" + "".join(items) + "</ul>"


def _count_card(label: str, checks: list[dx.Check], ok_count: int) -> str:
    if checks and all(c.status == dx.SKIP for c in checks):
        return _status_card(label, None, "Not checked", "Fix the Supabase connection first")
    missing = [c.name for c in checks if c.status == dx.FAIL]
    return _status_card(label, ok_count == len(checks), f"{ok_count} of {len(checks)}",
                        f"Missing or failing: {', '.join(missing)}" if missing else "All present")


def _summary_cards(report: dx.Report) -> None:
    supa = [c for c in report.group("Supabase") if c.name in ("Credentials", "Connection test (SELECT 1)")]
    supa_ok = all(c.status == dx.PASS for c in supa) if supa else None
    supa_fail = any(c.status == dx.FAIL for c in supa)
    openai = report.group("OpenAI")
    ai_failed = next((c for c in openai if c.status == dx.FAIL), None)
    tables, buckets = report.group("Tables"), report.group("Storage")
    t_ok = sum(c.status == dx.PASS for c in tables)
    b_ok = sum(c.status == dx.PASS for c in buckets)
    cards = [
        _status_card("OpenAI status", None if not openai else ai_failed is None,
                     "Connected" if openai and ai_failed is None else "Failed",
                     f"{openai_client.get_model()}"
                     + (f", {ai_failed.name.lower()}: {ai_failed.detail.split(':')[0]}" if ai_failed else "")),
        _status_card("Supabase status", False if supa_fail else supa_ok,
                     "Connected" if supa_ok else ("Failed" if supa_fail else "Check warnings"),
                     sc.credential_status()["url_host"] or "no SUPABASE_URL"),
        _count_card("Database tables", tables, t_ok),
        _count_card("Storage buckets", buckets, b_ok),
    ]
    for col, card in zip(st.columns(len(cards)), cards):
        col.html(card)


def _pending_migrations(report: dx.Report) -> None:
    """When migrations are pending, show the exact SQL to paste into the Supabase SQL Editor."""
    check = next(iter(report.group("Migrations")), None)
    if check is None or check.status != dx.FAIL or "Pending" not in check.detail:
        return
    try:
        applied = migrator.applied_versions(sc.get_client()) or []
    except Exception:
        applied = []
    st.caption("Copy this SQL into Supabase, SQL Editor, New query, and click Run. Each migration runs in a "
               "transaction, is idempotent, and keeps existing learner data. Then run diagnostics again.")
    st.code(migrator.pending_sql(applied), language="sql")


def _ai_health(report: dx.Report) -> None:
    """AI health check: provider, model, API reachable, model reachable (+ completion test)."""
    checks = {c.name: c for c in report.group("OpenAI")}
    if not checks:
        return
    section("AI health check")

    def yes_no(name: str) -> tuple[bool | None, str, str]:
        c = checks.get(name)
        if c is None or c.status == dx.SKIP:
            return None, "Not checked", c.detail if c else ""
        return c.status == dx.PASS, "Yes" if c.status == dx.PASS else "No", c.detail.split(". ")[0]

    completion = checks.get("Completion test")
    comp_ok = None if completion is None or completion.status == dx.SKIP else completion.status == dx.PASS
    comp_value = ("Not checked" if comp_ok is None else "Working" if comp_ok
                  else completion.detail.split(":")[0])
    cards = [
        _status_card("Provider", checks["Provider and key"].status == dx.PASS, "OpenAI",
                     checks["Provider and key"].detail.split("; ")[-1]),
        _status_card("Model", True, openai_client.get_model(), "OPENAI_MODEL or default"),
        _status_card("API reachable", *yes_no("API reachable")),
        _status_card("Model reachable", *yes_no("Model reachable")),
        _status_card("Completions", comp_ok, comp_value, "1-token test request"),
    ]
    for col, card in zip(st.columns(len(cards)), cards):
        col.html(card)


def _release_verification() -> None:
    """Steps 1-5 of a release: migrations, database health, portfolio data, notebook export, ZIP export."""
    from services import release_check

    section("Release verification")
    st.caption("After deploying a new version, run this once. It confirms that every migration is applied, the "
               "database is healthy, the Portfolio Builder's tables are readable, and that this server can build, "
               "run and package a sample portfolio project. It writes nothing to the database.")
    if st.button("Run release verification"):
        with st.spinner("Building and running a sample project"):
            st.session_state[RELEASE_KEY] = release_check.run()
    checks = st.session_state.get(RELEASE_KEY)
    if checks:
        ok = not any(c.status == dx.FAIL for c in checks)
        skipped = any(c.status == dx.SKIP for c in checks)
        verdict = ("Release not verified: fix the failing steps." if not ok else
                   "Partly verified: the app checks pass, but the database steps were skipped. Run this on the "
                   "deployed app with Supabase connected." if skipped else "Release verified.")
        st.html(f"<div class='mm-status-{'fail' if not ok else 'warn' if skipped else 'pass'}' style='margin:.4rem 0'>"
                f"<strong>{verdict}</strong></div>")
        st.html(_rows(checks))


def diagnostics_page() -> None:
    """Run and show the system health checks."""
    page_header("System Diagnostics",
                "Checks secrets, the Supabase connection, schema, storage and OpenAI. "
                "No secret values are shown.", eyebrow="Settings")

    cred = sc.credential_status()
    st.html("<div class='mm-meta'>"
            f"Debug mode: <strong>{'on' if debug_mode() else 'off'}</strong> &nbsp;/&nbsp; "
            f"Data store: <strong>{'demo (in-memory)' if sc.is_demo_mode() else 'Supabase'}</strong>"
            f" &nbsp;/&nbsp; Key type: <strong>{esc(cred['key_type'] or 'none')}</strong> &nbsp;/&nbsp; "
            f"Expected tables: {', '.join(models.TABLES)} &nbsp;/&nbsp; "
            f"Expected buckets: {', '.join(models.BUCKETS)}</div>")

    run = st.button("Run diagnostics", type="primary")
    if run or REPORT_KEY not in st.session_state:
        with st.spinner("Running checks"):
            st.session_state[REPORT_KEY] = dx.run_all()
        schema_guard.clear_cache()  # let the startup check see a freshly fixed schema
    report: dx.Report = st.session_state[REPORT_KEY]

    failures = report.failures()
    verdict = ("All checks passed. Database connectivity is healthy." if report.ok else
               f"{len(failures)} check{'s' if len(failures) != 1 else ''} failed. "
               f"Start with: {failures[0].group} / {failures[0].name}.")
    st.html(f"<div class='mm-card mm-health {'' if report.ok else 'bad'}' style='margin:1rem 0'>"
            f"<div class='mm-label'>Overall health, {esc(report.generated_at)} UTC</div>"
            f"<h4 class='mm-status-{'pass' if report.ok else 'fail'}'>"
            f"<span class='mm-dot {'pass' if report.ok else 'fail'}'></span>{esc(verdict)}</h4></div>")
    _summary_cards(report)

    _release_verification()
    _ai_health(report)
    for group in ("Supabase", "Migrations", "Tables", "Storage", "OpenAI"):
        section(group if group != "OpenAI" else "AI provider checks")
        st.html(_rows(report.group(group)))
        if group == "Migrations":
            _pending_migrations(report)

    last_ai = st.session_state.get("last_ai_error")
    if last_ai:
        section("Last AI error in this session")
        st.markdown("\n".join(f"- **{k.replace('_', ' ').capitalize()}:** {v}" for k, v in last_ai.items()
                              if v not in (None, "", [], {})))

    last = st.session_state.get(LAST_ERROR_KEY)
    if last:
        section("Last database error in this session")
        st.markdown("\n".join(f"- **{k.replace('_', ' ').capitalize()}:** {v}"
                              for k, v in last.items() if v))

    section("Report")
    st.caption("Copy this into a support request. It contains no secret values.")
    st.code(report.as_text(), language=None)

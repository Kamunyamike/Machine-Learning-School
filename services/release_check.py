"""Release verification: confirm a deployment end to end from inside the running app.

Run from Settings, System Diagnostics, "Run release verification". It checks, in order:

1. Migrations     every migration in database/migrations/ is applied to the live database
2. Database health the full diagnostics (connection, write permission, tables, buckets) pass
3. Portfolio data  the Portfolio Builder, Project Coach and analytics tables and columns can be read
4. Notebook export a sample project notebook builds and runs end to end on this server,
                   with scikit-learn and matplotlib, producing figures and no errors
5. ZIP export      the sample project's repository zip passes every publish check
6. AI providers    when an external mode (FREE_ONLY, the default, or AUTO...) is set, at least one
                   external provider of that mode is configured; no request is sent to any provider

It only reads from the database (no test rows are written), and the sample project is
built in memory from a generated dataset, so it is safe to run on a live deployment.
"""

from __future__ import annotations

import importlib.util
import io
import zipfile
import time
from typing import Any

from database import diagnostics as dx
from database import models
from database import supabase_client as sc
from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import decision_journal as dj
from services import notebook_builder as nbb
from services import portfolio as pf
from services import portfolio_publish as pp

GROUP = "Release"
SAMPLE_REASON = ("The data shows this is the right choice, so I chose it over the alternative; I expect it to "
                 "help and will check the test score against the baseline.")


def sample_project(rows: int = 400) -> nbb.ProjectInput:
    """A small generated WASH project with a full Decision Journal (built in memory)."""
    ds = dg.generate_dataset("WASH", "Intermediate", rows, seed=11)
    data = dg.to_csv_bytes(ds)
    df = dp.read_dataset("wash_sample.csv", data)
    profile = dp.profile_dataset(df, "wash_sample.csv")
    decisions: list[dict[str, Any]] = []
    target = profile["target_candidates"][0]["column"]
    steps = [("target", "", target), ("duplicates", "", "Drop exact duplicates")]
    steps += [("missing_values", c, dj.options("missing_values", profile, c, [])[0])
              for c in dj.subjects("missing_values", profile, [])[:2]]
    for i, (t, s, c) in enumerate(steps + [("model", "", "Random Forest")]):
        if t == "model":
            steps_after = [("encoding", s2, "One-hot encoding") for s2 in dj.subjects("encoding", profile, decisions)[:2]]
            for j, (t2, s2, c2) in enumerate(steps_after):
                decisions.append(_entry(100 + j, t2, s2, c2, df, profile, decisions))
        decisions.append(_entry(i + 1, t, s, c, df, profile, decisions))
    return nbb.ProjectInput(profile, decisions, "wash_sample.csv", "csv", data,
                            {"student_name": "Release check"},
                            {"title": "Release check sample project",
                             "problem_statement": "A generated sample used to verify that the deployment can build, "
                                                  "run and package a portfolio project end to end."})


def _entry(i: int, t: str, s: str, c: str, df: Any, profile: dict[str, Any], prior: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": i, "upload_id": 0, "decision_type": t, "subject": s, "choice": c, "reason": SAMPLE_REASON,
            "outcome": "", "details": dj.make_details(t, s, c, df, profile, prior),
            "created_at": f"2026-01-01T00:{len(prior):02d}:00+00:00"}


def _read_probe(client: Any, table: str, columns: str) -> dx.Check:
    try:
        client.table(table).select(columns).limit(1).execute()
    except Exception as exc:
        return dx._fail(GROUP, f"Read {table} ({columns})", exc)
    return dx.Check(GROUP, f"Read {table}", dx.PASS, f"Columns {columns} are readable.")


def check_ai_providers() -> dx.Check:
    """6. AI providers: an external mode has at least one configured external provider (passive check)."""
    from services.ai_gateway import free_channels as fc
    from services.ai_gateway import provider_factory as gw

    name = "6. AI providers"
    mode, source = gw.configured_mode()
    if mode == gw.OFFLINE_ONLY:
        return dx.Check(GROUP, name, dx.PASS, f"OFFLINE_ONLY ({source}): the Offline Mentor answers every request; "
                        "no external AI calls are made.")
    chain = gw.chain(mode)
    ready = [p for p in chain if p.external and p.enabled()]
    order = " > ".join(f"{p.name} ({p.model()})" if p.external else p.name for p in chain
                       if not p.external or p.enabled())
    notes = []
    if mode == gw.FREE_ONLY and gw.provider("openrouter").enabled() and not gw.openrouter_is_free():
        notes.append("OpenRouter is configured with a paid model, so FREE_ONLY leaves it out")
    if fc.unknown_names():
        notes.append(f"AI_FREE_CHANNELS has unknown names ({', '.join(fc.unknown_names())}), which are ignored")
    note = (" Note: " + "; ".join(notes) + ".") if notes else ""
    if not ready:
        needed = ("OPENROUTER_API_KEY with OPENROUTER_MODEL (a :free model or openrouter/free), or NVIDIA_API_KEY"
                  if mode == gw.FREE_ONLY else "the key and model of a provider of this mode")
        return dx.Check(GROUP, name, dx.FAIL, f"{mode} ({source}) is enabled but no external provider of it is "
                        f"configured, so every learner gets the Offline Mentor only.{note}",
                        f"Set {needed} in the app secrets, or set AI_PROVIDER_MODE = \"OFFLINE_ONLY\" on purpose.")
    return dx.Check(GROUP, name, dx.WARN if notes else dx.PASS,
                    f"{mode} ({source}): {len(ready)} external provider(s) configured. Order: {order}.{note}",
                    "Fix the secrets named above." if notes else "")


def run(include_database: bool = True) -> list[dx.Check]:
    """All release checks, in order."""
    checks: list[dx.Check] = []
    demo = sc.is_demo_mode()
    if include_database and not demo:
        client = sc.get_client()
        m = dx.check_migrations(client)
        checks.append(dx.Check(GROUP, "1. Migrations applied", m.status, m.detail, m.fix))
        report = dx.run_all(include_ai=False)
        fails = report.failures()
        checks.append(dx.Check(GROUP, "2. Database health", dx.PASS if report.ok else dx.FAIL,
                               "All database checks pass." if report.ok else
                               "Failing: " + "; ".join(f"{c.group} / {c.name}" for c in fails[:4]),
                               "" if report.ok else "See the sections below for each failing check."))
        probes = [_read_probe(client, models.PORTFOLIO_TABLE, "id,upload_id,self_assessment"),
                  _read_probe(client, models.PREDICTIONS_TABLE, "id,challenge,matched"),
                  _read_probe(client, models.EVENTS_TABLE, "id,project_key,event")]
        bad = [p for p in probes if p.status != dx.PASS]
        checks.append(dx.Check(GROUP, "3. Portfolio Builder data", dx.FAIL if bad else dx.PASS,
                               "portfolio_projects (with self_assessment), stage_predictions and project_events "
                               "are readable."
                               if not bad else " ".join(p.detail for p in bad),
                               "Apply the pending migrations shown above." if bad else ""))
    else:
        reason = "Demo mode: no Supabase credentials, so the live database is not checked." if demo else "Skipped."
        for name in ("1. Migrations applied", "2. Database health", "3. Portfolio Builder data"):
            checks.append(dx.Check(GROUP, name, dx.SKIP, reason))
    missing = [m for m in ("sklearn", "matplotlib") if importlib.util.find_spec(m) is None]
    start = time.perf_counter()
    try:
        project = sample_project()
        built = nbb.build(project, execute=True)
        ms = int(1000 * (time.perf_counter() - start))
        run_ = built.run
        ok = bool(run_ and run_.complete and not run_.error and len(run_.figures) >= 4 and not missing)
        detail = (f"{run_.executed} code cells ran, {len(run_.figures)} figures"
                  + (f", stopped: {run_.error or run_.missing_module}" if not run_.complete else "")
                  + (f". Missing packages: {', '.join(missing)}" if missing else "") + ".")
        checks.append(dx.Check(GROUP, "4. Notebook export", dx.PASS if ok else dx.FAIL, detail,
                               "" if ok else "Check that requirements.txt (with scikit-learn and matplotlib) "
                                             "is next to app.py, then reboot the app.", ms))
        zip_bytes = pf.repository(project, built, predictions=[])
        results = pp.publish_check(zip_bytes)
        failed = [c for c in results if not c.ok]
        files = len(zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist())
        checks.append(dx.Check(GROUP, "5. Project ZIP export", dx.FAIL if failed else dx.PASS,
                               f"{files} files, {len(results) - len(failed)} of {len(results)} publish checks pass"
                               + (": " + "; ".join(f"{c.label} ({c.detail})" for c in failed) if failed else "."),
                               "" if not failed else "Report this output to the developers."))
    except Exception as exc:
        checks.append(dx.Check(GROUP, "4. Notebook export", dx.FAIL, f"{type(exc).__name__}: {exc}",
                               "Report this output to the developers."))
    checks.append(check_ai_providers())
    return checks

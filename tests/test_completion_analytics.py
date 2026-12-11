"""Project Completion Analytics: milestones, the funnel, recording once, backfill, and never breaking learners."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from database import models
from services import completion_analytics as ca
from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import decision_journal as dj

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
REASON = "The data shows this, so I chose it over the alternative; I expect it to help and will check it."


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, dict]:
    ds = dg.generate_dataset("WASH", "Intermediate", 500, seed=5)
    df = dp.read_dataset("wash.csv", dg.to_csv_bytes(ds))
    return df, dp.profile_dataset(df, "wash.csv")


def _ev(key: str, event: str, hours: float, student: str = "MLA-2026-0001", **details) -> dict:
    return {"student_id": student, "project_key": key, "event": event, "details": details,
            "created_at": (NOW - timedelta(days=2) + timedelta(hours=hours)).isoformat()}


def _project(key: str, upto: int, student: str = "MLA-2026-0001", source: str = "own", start_days: float = 2) -> list:
    out = [_ev(key, "dataset_uploaded", 0, student, source=source)]
    out += [_ev(key, e, i, student) for i, e in enumerate(ca.EVENTS[1:upto + 1], start=1)]
    for e in out:
        e["created_at"] = (datetime.fromisoformat(e["created_at"]) - timedelta(days=start_days - 2)).isoformat()
    return out


def test_milestones_follow_the_roadmap(data) -> None:
    df, p = data
    assert ca.milestones(p, [], [], None) == ["dataset_uploaded", "roadmap_generated"]
    D: list = []

    def add(t, s, c, outcome=""):
        D.append({"id": len(D) + 1, "upload_id": 1, "decision_type": t, "subject": s, "choice": c,
                  "reason": REASON, "outcome": outcome, "details": dj.make_details(t, s, c, df, p, D),
                  "created_at": f"2026-12-11T10:{len(D):02d}"})
    add("target", "", "child_diarrhoea_2wks")
    for s in dj.subjects("missing_values", p, D):
        add("missing_values", s, dj.options("missing_values", p, s, D)[0])
    add("duplicates", "", "Drop exact duplicates")
    assert "cleaning_completed" in ca.milestones(p, D, [], None)
    for s in dj.subjects("encoding", p, D):
        add("encoding", s, "One-hot encoding")
    add("scaling", "", "No scaling")
    add("model", "", "Random Forest", outcome="Accuracy 0.87, the same as the baseline.")
    reached = ca.milestones(p, D, [{"challenge": "eda_groups"}, {"challenge": "eda_driver"}], None)
    assert reached == ca.EVENTS[:-1]                      # all but the export, in funnel order


def test_funnel_counts_drop_off_and_timing() -> None:
    events = (_project("a", 6) + _project("b", 3) + _project("c", 3) + _project("d", 1) + _project("e", 1)
              + _project("f", 0, source="sample"))
    f = ca.funnel(events, days=30, now=NOW)
    assert f["started"] == 6 and f["completed"] == 1 and f["completion_rate"] == pytest.approx(16.7)
    reached = {s["key"]: s["reached"] for s in f["steps"]}
    assert reached == {"dataset_uploaded": 6, "roadmap_generated": 5, "cleaning_completed": 3, "eda_completed": 3,
                       "features_completed": 1, "model_trained": 1, "portfolio_exported": 1}
    stopped = {s["key"]: s["stopped_here"] for s in f["steps"]}
    assert stopped["dataset_uploaded"] == 1 and stopped["roadmap_generated"] == 2 and stopped["eda_completed"] == 2
    assert f["biggest_drop"]["from"] == "EDA completed" and f["biggest_drop"]["lost"] == 2
    assert f["steps"][-1]["median_hours"] == 6.0 and f["steps"][2]["conversion"] == 60.0
    assert "1 of 6 projects" in ca.headline(f) and "after 'EDA completed'" in ca.headline(f)
    assert ca.funnel(events, source_filter="sample", now=NOW)["started"] == 1
    assert ca.csv(f).splitlines()[1].startswith("Dataset uploaded,6,100.0")


def test_period_backfill_and_skips() -> None:
    old = _project("old", 6, start_days=60)
    backfilled = [dict(e, details={**e["details"], "backfilled": True}) for e in _project("bf", 2)]
    skipping = [_ev("s", "dataset_uploaded", 0), _ev("s", "portfolio_exported", 3)]
    events = old + backfilled + skipping
    assert ca.funnel(events, days=30, now=NOW)["started"] == 1               # old: outside; backfilled: excluded
    with_bf = ca.funnel(events, days=30, include_backfilled=True, now=NOW)
    assert with_bf["started"] == 2 and with_bf["steps"][2]["median_hours"] is None  # backfilled timings unknown
    assert ca.funnel(events, now=NOW)["skipped_steps"] == 5
    assert ca.funnel([], now=NOW)["started"] == 0 and ca.headline(ca.funnel([], now=NOW)).startswith("No projects")


@pytest.fixture
def learner(data) -> tuple[str, int]:
    _, p = data
    sid = models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]
    return sid, models.save_upload(sid, "wash.csv", "csv", p, b"a,b\n1,2\n")["id"]


def test_each_milestone_is_recorded_once(learner) -> None:
    sid, uid = learner
    key = ca.project_key(sid, "wash.csv", 10, 3)
    assert models.record_events(sid, key, ["dataset_uploaded", "roadmap_generated"], None, {"source": "own"}) == 2
    assert models.record_events(sid, key, ["roadmap_generated", "cleaning_completed"], uid) == 1
    rows = models.get_events()
    assert sorted(r["event"] for r in rows) == ["cleaning_completed", "dataset_uploaded", "roadmap_generated"]
    assert next(r for r in rows if r["event"] == "dataset_uploaded")["details"] == {"source": "own"}


def test_recording_never_raises(learner, monkeypatch) -> None:
    sid, _ = learner
    models.set_unavailable_tables(["project_events"])
    assert models.record_events(sid, "k", ["dataset_uploaded"]) == 0 and models.get_events() == []
    models.set_unavailable_tables([])
    from database import analytics_store

    def broken():
        raise ConnectionError("network down")
    monkeypatch.setattr(analytics_store, "get_client", broken)
    assert models.record_events(sid, "k", ["dataset_uploaded"]) == 0


def test_backfill_reconstructs_saved_projects(learner, data) -> None:
    df, p = data
    sid, uid = learner
    models.add_decision(sid, uid, "target", "", "child_diarrhoea_2wks", REASON,
                        dj.make_details("target", "", "child_diarrhoea_2wks", df, p, []))
    rows = ca.backfill(models.get_backfill_sources())
    assert len(rows) == 1 and rows[0]["events"][:2] == ["dataset_uploaded", "roadmap_generated"]
    assert rows[0]["details"]["backfilled"] is True
    for r in rows:
        models.record_events(r["student_id"], r["project_key"], r["events"], r["upload_id"], r["details"])
    f = ca.funnel(models.get_events(), include_backfilled=True)
    assert f["started"] == 1 and ca.funnel(models.get_events())["started"] == 0


def test_large_event_sets_are_paged(learner) -> None:
    sid, _ = learner
    for i in range(1205):
        models.record_events(sid, f"p{i}", ["dataset_uploaded"])
    assert len(models.get_events()) == 1205

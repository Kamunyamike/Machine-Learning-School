"""Project Completion Analytics: where do learners stop?

A project is one dataset of one learner. It moves through seven milestones; the share of
projects that reach the last one (portfolio exported) is the primary product KPI.

| Milestone                     | Recorded when                                                          |
|-------------------------------|------------------------------------------------------------------------|
| dataset_uploaded              | a dataset (own file or the sample) is opened in the Dataset Workspace   |
| roadmap_generated             | its project roadmap is shown                                           |
| cleaning_completed            | every column with missing values has a decision, and duplicates too    |
| eda_completed                 | both EDA predictions are made, or key findings are written             |
| features_completed            | every categorical column is encoded and scaling is decided             |
| model_trained                 | the notebook trained the model (portfolio build), or the learner       |
|                               | recorded the model's result with a number                              |
| portfolio_exported            | the repository zip or notebook is downloaded from the Portfolio Builder|

The middle milestones use the same rules as the project roadmap (services/project_roadmap.py),
so the funnel and what learners see always agree. Everything is computed locally.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from services import project_roadmap as pr

STEPS = [("dataset_uploaded", "Dataset uploaded"), ("roadmap_generated", "Roadmap generated"),
         ("cleaning_completed", "Cleaning completed"), ("eda_completed", "EDA completed"),
         ("features_completed", "Feature engineering completed"), ("model_trained", "Model trained"),
         ("portfolio_exported", "Portfolio exported")]
EVENTS = [k for k, _ in STEPS]
LABELS = dict(STEPS)
ROADMAP_STAGE = {"cleaning": "cleaning_completed", "eda": "eda_completed", "features": "features_completed",
                 "evaluation": "model_trained"}
SAMPLE_FILES = {"wash_household_survey.csv"}
MIN_FOR_DROP = 3


def project_key(student_id: str, filename: str, rows: int, columns: int) -> str:
    """One learner's project on one dataset (stable before and after the dataset is saved)."""
    return f"{student_id}:{filename}:{rows}x{columns}"


def source(filename: str, origin: str | None = None) -> str:
    """sample | dataset_lab | own."""
    if origin in ("sample", "dataset_lab", "own"):
        return origin
    return "sample" if filename in SAMPLE_FILES else "own"


def milestones(profile: dict[str, Any], decisions: list[dict[str, Any]], predictions: list[dict[str, Any]],
               portfolio: dict[str, Any] | None) -> list[str]:
    """Milestones a project has reached, from its journal, predictions and portfolio."""
    road = pr.roadmap(profile, decisions, predictions, portfolio)
    reached = ["dataset_uploaded", "roadmap_generated"]
    reached += [ROADMAP_STAGE[s.key] for s in road.stages if s.key in ROADMAP_STAGE and s.status == pr.DONE]
    return sorted(set(reached), key=EVENTS.index)


def _ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def projects(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Events grouped per project: first time per milestone, learner, source, backfilled flag."""
    out: dict[str, dict[str, Any]] = {}
    for e in events:
        if e.get("event") not in LABELS:
            continue
        p = out.setdefault(e["project_key"], {"student_id": e["student_id"], "times": {}, "source": "own",
                                              "backfilled": False})
        when = _ts(e.get("created_at") or "")
        if when and (e["event"] not in p["times"] or when < p["times"][e["event"]]):
            p["times"][e["event"]] = when
        details = e.get("details") or {}
        if e["event"] == "dataset_uploaded":
            p["source"] = details.get("source") or p["source"]
        if details.get("backfilled"):
            p["backfilled"] = True
    for p in out.values():
        if "dataset_uploaded" not in p["times"] and p["times"]:
            p["times"]["dataset_uploaded"] = min(p["times"].values())
        p["start"] = p["times"].get("dataset_uploaded")
        p["furthest"] = max(EVENTS.index(e) for e in p["times"])
        p["last"] = max(p["times"].values()) if p["times"] else None
    return out


def _hours(a: datetime, b: datetime) -> float:
    return max(0.0, (b - a).total_seconds() / 3600)


def funnel(events: list[dict[str, Any]], days: int | None = None, source_filter: str | None = None,
           include_backfilled: bool = False, now: datetime | None = None) -> dict[str, Any]:
    """The completion funnel for projects started in the last ``days`` days (all time when None)."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days) if days else None
    projs = [p for p in projects(events).values()
             if p["start"] and (cutoff is None or p["start"] >= cutoff)
             and (source_filter in (None, "all") or p["source"] == source_filter)
             and (include_backfilled or not p["backfilled"])]
    started = len(projs)
    steps = []
    previous = None
    for i, (key, label) in enumerate(STEPS):
        reached = [p for p in projs if key in p["times"]]
        times = [_hours(p["start"], p["times"][key]) for p in reached if not p["backfilled"] and i > 0]
        stopped = sum(1 for p in projs if p["furthest"] == i) if i < len(STEPS) - 1 else 0
        steps.append({"key": key, "label": label, "reached": len(reached),
                      "pct": round(100 * len(reached) / started, 1) if started else 0.0,
                      "conversion": (round(100 * len(reached) / previous, 1) if previous else None),
                      "stopped_here": stopped,
                      "median_hours": round(median(times), 1) if times else None})
        previous = len(reached)
    drops = [(steps[i - 1]["reached"] - s["reached"], i) for i, s in enumerate(steps) if i > 0
             and steps[i - 1]["reached"] >= MIN_FOR_DROP]
    biggest = max(drops) if drops and max(drops)[0] > 0 else None
    skipped = sum(1 for p in projs for i, key in enumerate(EVENTS[:-1])
                  if key not in p["times"] and any(k in p["times"] for k in EVENTS[i + 1:])) if projs else 0
    exported = steps[-1]["reached"]
    week = now - timedelta(days=7)
    return {
        "started": started,
        "learners": len({p["student_id"] for p in projs}),
        "completed": exported,
        "completion_rate": round(100 * exported / started, 1) if started else 0.0,
        "median_hours_to_export": steps[-1]["median_hours"],
        "active_7d": sum(1 for p in projs if p["last"] and p["last"] >= week),
        "steps": steps,
        "biggest_drop": ({"from": steps[biggest[1] - 1]["label"], "to": steps[biggest[1]]["label"],
                          "lost": biggest[0],
                          "share": round(100 * biggest[0] / steps[biggest[1] - 1]["reached"])} if biggest else None),
        "skipped_steps": skipped,
    }


def headline(f: dict[str, Any]) -> str:
    """One sentence for the product team."""
    if not f["started"]:
        return "No projects started in this period yet."
    text = (f"{f['completed']} of {f['started']} project{'s' if f['started'] != 1 else ''} "
            f"({f['completion_rate']:g}%) reached a portfolio export.")
    if f["biggest_drop"]:
        d = f["biggest_drop"]
        text += (f" The biggest drop is after '{d['from']}': {d['lost']} of those projects ({d['share']}%) "
                 f"do not reach '{d['to']}'.")
    return text


def backfill(sources: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Milestones reached before tracking began, derived from saved projects (marked backfilled)."""
    by_upload: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for kind in ("decisions", "predictions"):
        for row in sources.get(kind, []):
            by_upload.setdefault(row["upload_id"], {"decisions": [], "predictions": []})[kind].append(row)
    folios = {row["upload_id"]: row for row in sources.get("portfolios", [])}
    out = []
    for u in sources.get("uploads", []):
        work = by_upload.get(u["id"], {"decisions": [], "predictions": []})
        try:
            reached = milestones(u["profile"], work["decisions"], work["predictions"], folios.get(u["id"]))
        except (KeyError, TypeError, ValueError):  # an unreadable stored profile: count the upload only
            reached = ["dataset_uploaded"]
        out.append({"student_id": u["student_id"], "upload_id": u["id"], "events": reached,
                    "project_key": project_key(u["student_id"], u["filename"], u["rows"], u["columns"]),
                    "details": {"backfilled": True, "source": source(u["filename"])}})
    return out


def duration(hours: float | None) -> str:
    """'25 min' / '3.5 h' / '2.1 days' / 'n/a'."""
    if hours is None:
        return "n/a"
    if hours < 1:
        return f"{max(1, round(hours * 60))} min"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} days"


def csv(f: dict[str, Any]) -> str:
    """The funnel as CSV (aggregate counts only; no learner identifiers)."""
    lines = ["step,reached,percent_of_started,conversion_from_previous,stopped_here,median_hours_from_start"]
    for s in f["steps"]:
        lines.append(f"{s['label']},{s['reached']},{s['pct']},{'' if s['conversion'] is None else s['conversion']},"
                     f"{s['stopped_here']},{'' if s['median_hours'] is None else s['median_hours']}")
    return "\n".join(lines) + "\n"


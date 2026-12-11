"""Turns raw Supabase rows into the progress picture a learner sees:
completion percentages, level, skills, badges and milestones.

All functions are keyed by ``student_id`` (the V1 identity).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from database import models
from services import curriculum_manager as cm

LEVEL_ORDER = models.LEVELS  # ["Beginner", "Intermediate", "Advanced"]


# ---------------------------------------------------------------------------
# Badges & milestones
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Badge:
    """A skill badge and the rule that decides whether it is earned."""
    id: str
    name: str
    description: str
    rule: Callable[[dict[str, Any]], bool]


def _path_done(s: dict[str, Any], pid: str) -> bool:
    p = s["paths"].get(pid)
    return bool(p and p["total"] and p["completed"] == p["total"])


def _lesson_done(s: dict[str, Any], lesson_id: str) -> bool:
    return lesson_id in s["completed_ids"]


BADGES: list[Badge] = [
    Badge("first_step", "First Step", "Complete your first lesson",
          lambda s: s["lessons_completed"] >= 1),
    Badge("committed", "Committed Learner", "Complete 5 lessons",
          lambda s: s["lessons_completed"] >= 5),
    Badge("scholar", "Scholar", "Complete 15 lessons",
          lambda s: s["lessons_completed"] >= 15),
    Badge("data_janitor", "Data Janitor", "Finish both Data Cleaning lessons",
          lambda s: _lesson_done(s, "ml-02-01") and _lesson_done(s, "ml-02-02")),
    Badge("encoder", "Encoding Expert", "Finish the Encoding module",
          lambda s: all(_lesson_done(s, x) for x in ("ml-03-01", "ml-03-02", "ml-03-03"))),
    Badge("regulariser", "Regulariser", "Finish Ridge and Lasso",
          lambda s: _lesson_done(s, "ml-08-01") and _lesson_done(s, "ml-09-01")),
    Badge("data_explorer", "Data Explorer", "Generate 3 practice datasets",
          lambda s: s["datasets_generated"] >= 3),
    Badge("all_domains", "Domain Hopper", "Generate datasets in 4 different domains",
          lambda s: s["domains_used"] >= 4),
    Badge("own_data", "Own Data", "Explore your own dataset in the Dataset Workspace",
          lambda s: s.get("datasets_uploaded", 0) >= 1),
    Badge("full_journey", "Full Journey", "Reach step 8 of the Dataset Journey",
          lambda s: s.get("journey_steps_reached", 0) >= 8),
    Badge("decision_maker", "Decision Maker", "Record a reasoned decision in all six Decision Journal "
          "categories", lambda s: s.get("decision_types_covered", 0) >= 6),
    Badge("first_review", "Feedback Seeker", "Submit your first notebook for review",
          lambda s: s["notebooks_reviewed"] >= 1),
    Badge("high_scorer", "High Scorer", "Score 80+ on a notebook review",
          lambda s: s["best_review_score"] >= 80),
    Badge("pythonista", "Pythonista", "Complete Python Foundations",
          lambda s: _path_done(s, "python_foundations")),
    Badge("ml_engineer", "ML Practitioner", "Complete the Machine Learning path",
          lambda s: _path_done(s, "machine_learning")),
]

MILESTONES = [
    (1, "Completed your first lesson"),
    (5, "5 lessons completed"),
    (10, "10 lessons completed"),
    (20, "20 lessons completed"),
    (30, "30 lessons completed: the full curriculum"),
]


# ---------------------------------------------------------------------------
# Level
# ---------------------------------------------------------------------------

def compute_level(lessons_completed: int, best_review_score: int = 0) -> str:
    """Level earned from activity. Advanced needs both lessons and a strong review."""
    if lessons_completed >= 20 and best_review_score >= 75:
        return "Advanced"
    if lessons_completed >= 8:
        return "Intermediate"
    return "Beginner"


def _max_level(a: str, b: str) -> str:
    return a if LEVEL_ORDER.index(a) >= LEVEL_ORDER.index(b) else b


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def start_lesson(student_id: str, lesson_id: str) -> None:
    """Record that a learner opened a lesson (never downgrades a completed lesson)."""
    lesson = cm.get_lesson(lesson_id)
    if not lesson:
        raise ValueError(f"Unknown lesson: {lesson_id}")
    current = {r["lesson"]: r for r in models.get_progress(student_id)}
    if lesson_id not in current:
        models.upsert_progress(student_id, lesson["path_id"], lesson_id, "in_progress")


def complete_lesson(student_id: str, lesson_id: str, confidence: int,
                    reflection: str = "") -> str | None:
    """Mark a lesson complete. ``confidence`` is 1-5, stored as score 20-100.

    Returns the learner's new level if it went up, otherwise None.
    """
    lesson = cm.get_lesson(lesson_id)
    if not lesson:
        raise ValueError(f"Unknown lesson: {lesson_id}")
    confidence = max(1, min(5, int(confidence)))
    models.upsert_progress(student_id, lesson["path_id"], lesson_id, "completed",
                           score=confidence * 20, reflection=reflection.strip() or None)
    return refresh_level(student_id)


def reopen_lesson(student_id: str, lesson_id: str) -> None:
    """Mark a completed lesson as in progress again."""
    lesson = cm.get_lesson(lesson_id)
    if lesson:
        models.upsert_progress(student_id, lesson["path_id"], lesson_id, "in_progress")


def refresh_level(student_id: str, summary: dict[str, Any] | None = None) -> str | None:
    """Promote the learner if they have earned it. Levels never go down.

    Returns the new level when it changed, otherwise None.
    """
    profile = models.get_profile(student_id)
    if not profile:
        return None
    s = summary or get_summary(student_id)
    earned = compute_level(s["lessons_completed"], s["best_review_score"])
    new = _max_level(profile["level"], earned)
    if new != profile["level"]:
        models.update_profile(student_id, level=new)
        return new
    return None


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def get_summary(student_id: str) -> dict[str, Any]:
    """Everything the progress pages need: completion, skills, badges, milestones, history."""
    progress = models.get_progress(student_id)
    datasets = models.get_datasets(student_id)
    reviews = models.get_reviews(student_id)
    uploads = models.get_uploads(student_id)
    decisions = models.get_decisions(student_id)

    completed = [r for r in progress if r["status"] == "completed"]
    completed_ids = {r["lesson"] for r in completed}
    in_progress_ids = {r["lesson"] for r in progress if r["status"] == "in_progress"}

    overall = cm.overall_progress(completed_ids)
    paths = overall["paths"]
    skills: Counter[str] = Counter()
    for lid in completed_ids:
        lesson = cm.get_lesson(lid)
        if lesson:
            skills.update(lesson.get("skills", []))

    scores = [r["score"] for r in reviews]
    summary: dict[str, Any] = {
        "completed_ids": completed_ids,
        "in_progress_ids": in_progress_ids,
        "lessons_completed": len(completed_ids),
        "lessons_total": overall["total"],
        "overall_pct": overall["pct"],
        "paths": paths,
        "skills": dict(skills.most_common()),
        "datasets_generated": len(datasets),
        "domains_used": len({d["domain"] for d in datasets}),
        "notebooks_reviewed": len(reviews),
        "datasets_uploaded": len(uploads),
        "journey_steps_reached": max((u["journey_stage"] + 1 for u in uploads), default=0),
        "decisions_recorded": len(decisions),
        "decision_types_covered": len({d["decision_type"] for d in decisions}),
        "avg_review_score": round(sum(scores) / len(scores)) if scores else 0,
        "best_review_score": max(scores) if scores else 0,
        "avg_confidence": (round(sum(r["score"] or 0 for r in completed) / len(completed))
                           if completed else 0),
        "progress_rows": progress,
        "datasets": datasets,
        "reviews": reviews,
        "uploads": uploads,
        "decisions": decisions,
    }
    summary["badges"] = [
        {"id": b.id, "name": b.name, "description": b.description,
         "earned": bool(b.rule(summary))}
        for b in BADGES
    ]
    summary["milestones"] = [
        {"threshold": t, "label": label, "reached": summary["lessons_completed"] >= t}
        for t, label in MILESTONES
    ]
    return summary


def recommended_lesson(student_id: str, active_path: str | None,
                       summary: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Next lesson in the active path; falls back to the first unfinished path."""
    s = summary or get_summary(student_id)
    # Resume an in-progress lesson in the active path first.
    if active_path:
        for lesson in cm.path_lessons(active_path):
            if lesson["id"] in s["in_progress_ids"]:
                return lesson
        nxt = cm.next_lesson(active_path, s["completed_ids"])
        if nxt:
            return nxt
    for pid in cm.load_paths():
        nxt = cm.next_lesson(pid, s["completed_ids"])
        if nxt:
            return nxt
    return None

"""Curriculum engine: loads curriculum/machine_learning.json and answers
questions about lessons and progress.

File layout (one file, five learning paths)::

    {
      "title": "ML Mentor AI Curriculum", "version": 2,
      "paths": [
        {"id": "machine_learning", "title": "...", "level": "...", "estimated_hours": 40,
         "description": "...", "outcomes": ["..."],
         "modules": [
           {"id": "ml-02", "module": "Data Cleaning", "outcomes": ["..."],
            "lessons":   [{"id", "title", "objective", "explanation", "guided_example",
                           "practice_task", "reflection", "skills", "duration_min"}],
            "exercises": ["..."],
            "resources": [{"title": "...", "url": "..."}]}
         ]}
      ]
    }

Lessons follow I DO (explanation) → WE DO (guided_example) → YOU DO
(practice_task) → Reflection.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CURRICULUM_FILE = Path(__file__).resolve().parent.parent / "curriculum" / "machine_learning.json"

PATH_ORDER = [
    "python_foundations",
    "data_analysis",
    "machine_learning",
    "deep_learning",
    "ai_engineering",
]

# Onboarding goals → the path we recommend starting with.
GOALS: dict[str, str] = {
    "Learn Python from scratch": "python_foundations",
    "Analyse and visualise data": "data_analysis",
    "Build machine learning models": "machine_learning",
    "Prepare for a data science job": "machine_learning",
    "Understand deep learning": "deep_learning",
    "Build and deploy AI applications": "ai_engineering",
}


def path_for_goal(goal: str, level: str = "Beginner") -> str:
    """Recommended starting path for a goal.

    Beginners are routed to the prerequisite path first: Python before ML,
    ML before deep learning / AI engineering.
    """
    path = GOALS.get(goal, "machine_learning")
    if level == "Beginner":
        return {"machine_learning": "python_foundations",
                "deep_learning": "machine_learning",
                "ai_engineering": "machine_learning"}.get(path, path)
    return path


REQUIRED_LESSON_KEYS = {"id", "title", "objective", "explanation", "guided_example",
                        "practice_task", "reflection"}


REQUIRED_PATH_KEYS = {"id", "title", "description", "estimated_hours", "outcomes", "modules"}
REQUIRED_MODULE_KEYS = {"id", "module", "lessons", "exercises", "outcomes", "resources"}


@lru_cache(maxsize=1)
def load_paths(curriculum_file: str | None = None) -> dict[str, dict[str, Any]]:
    """Return {path_id: path_dict} in teaching order. Validates structure."""
    file = Path(curriculum_file) if curriculum_file else CURRICULUM_FILE
    document = json.loads(file.read_text(encoding="utf-8"))
    found: dict[str, dict[str, Any]] = {p["id"]: p for p in document["paths"]}
    _validate(found)
    ordered = {pid: found[pid] for pid in PATH_ORDER if pid in found}
    ordered.update({pid: p for pid, p in found.items() if pid not in ordered})
    return ordered


def _validate(paths: dict[str, dict[str, Any]]) -> None:
    seen: set[str] = set()
    for pid, path in paths.items():
        if missing := REQUIRED_PATH_KEYS - path.keys():
            raise ValueError(f"Path {pid} is missing {missing}")
        for module in path["modules"]:
            if missing := REQUIRED_MODULE_KEYS - module.keys():
                raise ValueError(f"Module {module.get('id')} in {pid} is missing {missing}")
            for lesson in module["lessons"]:
                missing = REQUIRED_LESSON_KEYS - lesson.keys()
                if missing:
                    raise ValueError(f"Lesson {lesson.get('id')} in {pid} is missing {missing}")
                if lesson["id"] in seen:
                    raise ValueError(f"Duplicate lesson id: {lesson['id']}")
                seen.add(lesson["id"])


def get_path(path_id: str) -> dict[str, Any] | None:
    """A path dict by id, or None."""
    return load_paths().get(path_id)


def path_lessons(path_id: str) -> list[dict[str, Any]]:
    """All lessons in a path, flattened and enriched with path/module context."""
    path = get_path(path_id)
    if not path:
        return []
    out = []
    for m_idx, module in enumerate(path["modules"], start=1):
        for lesson in module["lessons"]:
            out.append({
                **lesson,
                "path_id": path_id,
                "path_title": path["title"],
                "module_id": module["id"],
                "module_title": module["module"],
                "module_number": m_idx,
            })
    return out


def all_lessons() -> list[dict[str, Any]]:
    """Every lesson in the school, in teaching order, with path/module context."""
    return [lesson for pid in load_paths() for lesson in path_lessons(pid)]


def get_lesson(lesson_id: str) -> dict[str, Any] | None:
    """A lesson (with path/module context) by id, or None."""
    return next((l for l in all_lessons() if l["id"] == lesson_id), None)


def find_lesson_by_title(title: str) -> dict[str, Any] | None:
    """A lesson by exact title (case-insensitive), or None."""
    t = (title or "").strip().lower()
    return next((l for l in all_lessons() if l["title"].lower() == t), None)


def lesson_titles() -> list[str]:
    """All lesson titles, used by the notebook reviewer's next-lesson choice."""
    return [l["title"] for l in all_lessons()]


def total_lessons(path_id: str) -> int:
    """Number of lessons in a path."""
    return len(path_lessons(path_id))


def next_lesson(path_id: str, completed_ids: set[str]) -> dict[str, Any] | None:
    """First lesson in the path that the learner has not completed."""
    return next((l for l in path_lessons(path_id) if l["id"] not in completed_ids), None)


def upcoming_titles(lesson_id: str, n: int = 3) -> list[str]:
    """Titles of the next ``n`` lessons after ``lesson_id`` in its path."""
    lesson = get_lesson(lesson_id)
    if not lesson:
        return []
    lessons = path_lessons(lesson["path_id"])
    idx = next(i for i, l in enumerate(lessons) if l["id"] == lesson_id)
    return [l["title"] for l in lessons[idx + 1: idx + 1 + n]]


# ---------------------------------------------------------------------------
# Progress calculations (pure functions of the set of completed lesson ids)
# ---------------------------------------------------------------------------

def _pct(done: int, total: int) -> int:
    return round(100 * done / total) if total else 0


def module_progress(path_id: str, completed_ids: set[str]) -> list[dict[str, Any]]:
    """Per-module completion for one path, in teaching order."""
    path = get_path(path_id)
    if not path:
        return []
    out = []
    for number, module in enumerate(path["modules"], start=1):
        ids = [l["id"] for l in module["lessons"]]
        done = sum(i in completed_ids for i in ids)
        out.append({"module_id": module["id"], "module": module["module"], "number": number,
                    "completed": done, "total": len(ids), "pct": _pct(done, len(ids)),
                    "is_complete": done == len(ids)})
    return out


def path_progress(path_id: str, completed_ids: set[str]) -> dict[str, Any]:
    """Completion for one path: lessons, modules and percentage."""
    path = get_path(path_id)
    if not path:
        raise ValueError(f"Unknown path: {path_id}")
    modules = module_progress(path_id, completed_ids)
    done = sum(m["completed"] for m in modules)
    total = sum(m["total"] for m in modules)
    return {"path_id": path_id, "title": path["title"], "icon": path.get("icon", ""),
            "completed": done, "total": total, "pct": _pct(done, total),
            "modules_completed": sum(m["is_complete"] for m in modules),
            "modules_total": len(modules), "modules": modules}


def overall_progress(completed_ids: set[str]) -> dict[str, Any]:
    """Completion across the whole school, plus a per-path breakdown."""
    paths = {pid: path_progress(pid, completed_ids) for pid in load_paths()}
    done = sum(p["completed"] for p in paths.values())
    total = sum(p["total"] for p in paths.values())
    return {"completed": done, "total": total, "pct": _pct(done, total), "paths": paths}

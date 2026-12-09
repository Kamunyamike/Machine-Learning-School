"""Tests for curriculum loading, goal routing and progress tracking."""

from __future__ import annotations

import pytest

from database import models
from services import curriculum_manager as cm
from services import progress_tracker as pt

# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------

def test_curriculum_loads_all_paths():
    paths = cm.load_paths()
    assert list(paths) == cm.PATH_ORDER
    for path in paths.values():
        assert path["estimated_hours"] > 0 and path["description"]
        for module in path["modules"]:
            assert {"module", "lessons", "exercises", "resources"} <= module.keys()


def test_machine_learning_has_required_modules():
    modules = [m["module"] for m in cm.get_path("machine_learning")["modules"]]
    for required in ["Data Cleaning", "Encoding", "Scaling", "Train-Test Split",
                     "Linear Regression", "Overfitting", "Ridge Regression",
                     "Lasso Regression", "Logistic Regression", "Mini Project"]:
        assert required in modules


def test_lesson_ids_unique_and_complete():
    lessons = cm.all_lessons()
    ids = [l["id"] for l in lessons]
    assert len(ids) == len(set(ids))
    for lesson in lessons:
        assert cm.REQUIRED_LESSON_KEYS <= lesson.keys()


def test_every_goal_maps_to_a_real_path():
    for goal in cm.GOALS:
        for level in models.LEVELS:
            assert cm.get_path(cm.path_for_goal(goal, level)) is not None


@pytest.mark.parametrize("goal,level,expected", [
    ("Build machine learning models", "Beginner", "python_foundations"),
    ("Build machine learning models", "Intermediate", "machine_learning"),
    ("Understand deep learning", "Beginner", "machine_learning"),
    ("Understand deep learning", "Advanced", "deep_learning"),
    ("Analyse and visualise data", "Beginner", "data_analysis"),
])
def test_path_for_goal(goal, level, expected):
    assert cm.path_for_goal(goal, level) == expected


# ---------------------------------------------------------------------------
# Progress tracker
# ---------------------------------------------------------------------------

def test_complete_lesson_updates_summary_and_badges(learner):
    name = learner["student_id"]
    pt.complete_lesson(name, "ml-02-01", confidence=4, reflection="Median is robust")
    pt.complete_lesson(name, "ml-02-02", confidence=5)
    s = pt.get_summary(name)
    assert s["lessons_completed"] == 2
    assert s["paths"]["machine_learning"]["completed"] == 2
    assert s["skills"]["Data cleaning"] == 2
    earned = {b["id"] for b in s["badges"] if b["earned"]}
    assert {"first_step", "data_janitor"} <= earned and "high_scorer" not in earned
    row = next(r for r in s["progress_rows"] if r["lesson"] == "ml-02-01")
    assert row["score"] == 80 and row["reflection"] == "Median is robust"


def test_start_lesson_does_not_reset_completed(learner):
    name = learner["student_id"]
    pt.complete_lesson(name, "py-01-01", 3)
    pt.start_lesson(name, "py-01-01")
    assert pt.get_summary(name)["lessons_completed"] == 1


def test_unknown_lesson_raises(learner):
    with pytest.raises(ValueError):
        pt.complete_lesson(learner["student_id"], "does-not-exist", 3)


def test_level_up_and_never_down(learner):
    name = learner["student_id"]
    levels = [pt.complete_lesson(name, l["id"], 4) for l in cm.all_lessons()[:8]]
    assert levels[-1] == "Intermediate" and levels[:-1] == [None] * 7
    assert models.get_profile(name)["level"] == "Intermediate"
    pt.reopen_lesson(name, cm.all_lessons()[0]["id"])
    assert pt.refresh_level(name) is None
    assert models.get_profile(name)["level"] == "Intermediate"


def test_review_scores_feed_level_and_badges(learner):
    name = learner["student_id"]
    models.save_review(name, "a.ipynb", 85, {})
    models.save_dataset(name, "Healthcare", "Beginner", 100, "h.csv")
    s = pt.get_summary(name)
    assert s["best_review_score"] == 85 and s["datasets_generated"] == 1
    assert {"first_review", "high_scorer"} <= {b["id"] for b in s["badges"] if b["earned"]}


def test_compute_level_rules():
    assert pt.compute_level(0) == "Beginner"
    assert pt.compute_level(8) == "Intermediate"
    assert pt.compute_level(25, best_review_score=60) == "Intermediate"
    assert pt.compute_level(25, best_review_score=80) == "Advanced"


def test_recommended_lesson(learner):
    name = learner["student_id"]
    assert pt.recommended_lesson(name, "python_foundations")["id"] == "py-01-01"
    pt.start_lesson(name, "ml-03-02")
    assert pt.recommended_lesson(name, "machine_learning")["id"] == "ml-03-02"


# ---------------------------------------------------------------------------
# Curriculum file and progress calculations
# ---------------------------------------------------------------------------

def test_single_curriculum_file_has_outcomes_and_exercises():
    assert cm.CURRICULUM_FILE.name == "machine_learning.json"
    for path in cm.load_paths().values():
        assert len(path["outcomes"]) >= 3
        for module in path["modules"]:
            assert module["exercises"] and module["outcomes"] and module["lessons"]


def test_path_progress_counts_lessons_and_modules():
    data_cleaning = {"ml-02-01", "ml-02-02"}
    p = cm.path_progress("machine_learning", data_cleaning | {"py-01-01"})
    assert p["completed"] == 2 and p["total"] == 14 and p["pct"] == 14
    assert p["modules_completed"] == 1 and p["modules_total"] == 11
    cleaning = next(m for m in p["modules"] if m["module"] == "Data Cleaning")
    assert cleaning["is_complete"] and cleaning["pct"] == 100
    with pytest.raises(ValueError):
        cm.path_progress("astrology", set())


def test_overall_progress():
    every = {l["id"] for l in cm.all_lessons()}
    assert cm.overall_progress(set())["pct"] == 0
    full = cm.overall_progress(every)
    assert full["pct"] == 100 and full["completed"] == full["total"] == 30
    assert all(p["pct"] == 100 for p in full["paths"].values())


# ---------------------------------------------------------------------------
# Plotly charts
# ---------------------------------------------------------------------------

def test_charts_render_for_new_and_active_learners(learner):
    from services import progress_charts as charts

    sid = learner["student_id"]
    empty = pt.get_summary(sid)
    assert charts.activity_timeline(empty) is None
    assert charts.skills_developed(empty) is None and charts.review_scores(empty) is None
    assert len(charts.completion_by_path(empty).data[0].x) == 5
    for lesson in ("ml-01-01", "ml-02-01", "py-01-01"):
        pt.complete_lesson(sid, lesson, 4)
    models.save_review(sid, "a.ipynb", 72, {})
    models.save_dataset(sid, "WASH", "Beginner", 100, "w.csv")
    s = pt.get_summary(sid)
    assert list(charts.activity_timeline(s).data[0].y) == [3]
    assert "Data cleaning" in list(charts.skills_developed(s).data[0].y)
    assert list(charts.review_scores(s).data[0].y) == [72]
    assert list(charts.activity_mix(s).data[0].y) + list(charts.activity_mix(s).data[1].y) \
        + list(charts.activity_mix(s).data[2].y) == [3, 1, 1]
    mod = charts.module_completion(cm.path_progress("machine_learning", s["completed_ids"]))
    assert len(mod.data[0].y) == 11

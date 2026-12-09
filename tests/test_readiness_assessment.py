"""Tests for the onboarding Learning Readiness Assessment."""

from __future__ import annotations

import json

import pytest

from services import curriculum_manager as cm
from services import readiness_assessment as ra


def answers(python: int, statistics: int, ml: int) -> dict[str, str]:
    """Answer the first N questions of each skill correctly and the rest "I don't know yet"."""
    out = {}
    for skill, n in (("python", python), ("statistics", statistics), ("machine_learning", ml)):
        for i, q in enumerate(ra.QUESTIONS_BY_SKILL[skill]):
            out[q.id] = q.options[q.answer] if i < n else ra.DONT_KNOW
    return out


def test_question_bank_is_well_formed():
    assert len(ra.QUESTIONS) == 12
    assert {s: len(qs) for s, qs in ra.QUESTIONS_BY_SKILL.items()} == {
        "python": 4, "statistics": 4, "machine_learning": 4}
    assert len({q.id for q in ra.QUESTIONS}) == 12
    for q in ra.QUESTIONS:
        assert 0 <= q.answer < len(q.options) and len(set(q.options)) == len(q.options)
        assert ra.DONT_KNOW not in q.options


def test_python_questions_answers_are_correct():
    """The code questions' marked answers match what Python actually does."""
    out = {}
    exec("scores = [70, 85, 90]\nscores.append(60)\nr1 = len(scores)\n"
         "r2 = ' '.join(str(i) for i in range(3))\n"
         "def area(a, b=2):\n    return a * b\nr4 = area(3)\ncrops = {'maize': 1800}", {}, out)
    q = {x.id: x for x in ra.QUESTIONS}
    assert q["py1"].options[q["py1"].answer] == str(out["r1"])
    assert q["py2"].options[q["py2"].answer] == out["r2"]
    assert isinstance(out["crops"], dict) and q["py3"].options[q["py3"].answer].startswith("crops = {")
    assert q["py4"].options[q["py4"].answer] == str(out["r4"])


def test_scoring():
    s = ra.score(answers(4, 2, 0))
    assert s["skills"] == {"python": 100, "statistics": 50, "machine_learning": 0}
    assert s["overall"] == 50 and s["dont_know"] == 6
    wrong = {q.id: q.options[(q.answer + 1) % len(q.options)] for q in ra.QUESTIONS}
    assert ra.score(wrong)["overall"] == 0 and ra.score(wrong)["dont_know"] == 0


@pytest.mark.parametrize("scores,goal,expected", [
    ((1, 0, 0), "Build machine learning models", "python_foundations"),   # Python gap first
    ((4, 1, 2), "Build machine learning models", "data_analysis"),        # stats gap
    ((4, 3, 1), "Build machine learning models", "machine_learning"),     # ready for ML
    ((4, 4, 2), "Understand deep learning", "machine_learning"),          # ML gap before DL
    ((4, 4, 4), "Understand deep learning", "deep_learning"),
    ((3, 4, 4), "Build and deploy AI applications", "ai_engineering"),
    ((0, 0, 0), "Analyse and visualise data", "python_foundations"),
    ((4, 2, 1), "Learn Python from scratch", "data_analysis"),            # already knows Python
    ((1, 0, 0), "Learn Python from scratch", "python_foundations"),
])
def test_recommended_path(scores, goal, expected):
    result = ra.assess(answers(*scores), "Beginner", goal)
    assert result["recommended_path"] == expected
    assert cm.get_path(result["recommended_path"]) is not None
    assert result["reasons"] and all(isinstance(r, str) for r in result["reasons"])


def test_reasons_explain_the_gap():
    result = ra.assess(answers(4, 1, 2), "Intermediate", "Build machine learning models")
    text = " ".join(result["reasons"])
    assert "Statistics" in text and "25%" in text and "Data Analysis" in text
    assert result["gaps"] == ["Statistics"] and result["strengths"] == ["Python"]


@pytest.mark.parametrize("measured,self_reported,expected", [
    ("Advanced", "Beginner", "Intermediate"),    # never more than one step above self-report
    ("Beginner", "Advanced", "Intermediate"),    # nor more than one step below
    ("Intermediate", "Intermediate", "Intermediate"),
    ("Beginner", "Beginner", "Beginner"),
])
def test_placement_level(measured, self_reported, expected):
    assert ra.placement_level(measured, self_reported) == expected


def test_result_is_json_serialisable_and_complete():
    result = ra.assess(answers(2, 2, 2), "Beginner", "Prepare for a data science job")
    json.dumps(result)
    for key in ("skills", "overall", "experience", "goal", "measured_level", "level",
                "recommended_path", "goal_path", "reasons", "taken_at", "version", "correct"):
        assert key in result


def test_invalid_experience_rejected():
    with pytest.raises(ValueError):
        ra.assess(answers(1, 1, 1), "Expert", "Build machine learning models")

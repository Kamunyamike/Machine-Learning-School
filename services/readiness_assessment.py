"""Learning Readiness Assessment, taken during onboarding.

Five inputs:
    * Python             4 short multiple-choice questions (scored)
    * Statistics         4 questions (scored)
    * Machine Learning   4 questions (scored)
    * Experience level   self-reported (Beginner / Intermediate / Advanced)
    * Goal               chosen from curriculum_manager.GOALS

``assess()`` turns those into skill scores, a placement level and a
recommended learning path, with plain-language reasons the learner can see.
All of it is deterministic: no AI is involved, so results are explainable and
testable.

Every question has an "I don't know yet" option, counted as not correct, to
encourage honest answers over guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from services import curriculum_manager as cm

ASSESSMENT_VERSION = 1
DONT_KNOW = "I don't know yet"
SKILLS = {"python": "Python", "statistics": "Statistics", "machine_learning": "Machine Learning"}
LEVELS = ["Beginner", "Intermediate", "Advanced"]


@dataclass(frozen=True)
class Question:
    """One multiple-choice readiness question."""
    id: str
    skill: str          # key of SKILLS
    prompt: str
    options: tuple[str, ...]
    answer: int         # index into options
    code: str = ""      # optional code snippet shown above the options


QUESTIONS: list[Question] = [
    # --- Python ---------------------------------------------------------------
    Question("py1", "python", "What does this print?",
             ("3", "4", "5", "An error"), 1,
             code="scores = [70, 85, 90]\nscores.append(60)\nprint(len(scores))"),
    Question("py2", "python", "What does this loop print?",
             ("1 2 3", "0 1 2", "0 1 2 3", "Nothing"), 1,
             code="for i in range(3):\n    print(i, end=' ')"),
    Question("py3", "python", "Which line creates a dictionary?",
             ('crops = ["maize", 1800]', 'crops = {"maize": 1800}',
              'crops = ("maize", 1800)', 'crops = {"maize", 1800}'), 1),
    Question("py4", "python", "What does this return?",
             ("3", "5", "6", "An error: b is missing"), 2,
             code="def area(a, b=2):\n    return a * b\n\narea(3)"),
    # --- Statistics -----------------------------------------------------------
    Question("st1", "statistics",
             "Monthly incomes (KES '000) in a village: 20, 22, 25, 30, 500. "
             "Which value best describes a *typical* household?",
             ("The mean", "The median", "The maximum", "The range"), 1),
    Question("st2", "statistics", "What does the standard deviation measure?",
             ("The most common value", "How spread out values are around the mean",
              "The middle value", "The total of all values"), 1),
    Question("st3", "statistics",
             "Ice-cream sales and drowning incidents have a correlation of 0.9. What can we conclude?",
             ("Ice cream causes drowning", "They are strongly associated, but this alone does not prove causation",
              "There is no relationship", "Drowning causes ice-cream sales"), 1),
    Question("st4", "statistics", "A column called `county` (Nairobi, Kisumu, Nakuru…) is…",
             ("A continuous numeric variable", "A categorical (nominal) variable",
              "An ordinal variable", "A date variable"), 1),
    # --- Machine learning -----------------------------------------------------
    Question("ml1", "machine_learning", "Predicting a farm's maize yield in kg is a…",
             ("Classification problem", "Regression problem", "Clustering problem",
              "Not an ML problem"), 1),
    Question("ml2", "machine_learning", "Why do we keep a separate test set?",
             ("To make training faster", "To estimate how the model performs on data it has never seen",
              "To have more training data", "Because scikit-learn requires it"), 1),
    Question("ml3", "machine_learning",
             "A model scores 99% accuracy on training data but 60% on test data. This is most likely…",
             ("Underfitting", "Overfitting", "A perfect model", "Data leakage into the test set"), 1),
    Question("ml4", "machine_learning", "One-hot encoding is mainly used to…",
             ("Scale numbers to 0-1", "Turn categorical values into numeric columns",
              "Remove missing values", "Split data into train and test sets"), 1),
]

QUESTIONS_BY_SKILL: dict[str, list[Question]] = {
    s: [q for q in QUESTIONS if q.skill == s] for s in SKILLS
}

# Minimum skill scores (%) to start each path comfortably.
PATH_REQUIREMENTS: dict[str, dict[str, int]] = {
    "python_foundations": {},
    "data_analysis": {"python": 50},
    "machine_learning": {"python": 50, "statistics": 50},
    "deep_learning": {"python": 75, "statistics": 50, "machine_learning": 75},
    "ai_engineering": {"python": 75, "machine_learning": 50},
}
# Where to go when a path's requirement on a skill is not met.
REMEDIAL_PATH = {"python": "python_foundations", "statistics": "data_analysis",
                 "machine_learning": "machine_learning"}


def score(answers: dict[str, str | None]) -> dict[str, Any]:
    """Per-skill percentage scores and per-question correctness.

    ``answers`` maps question id → the option text chosen (or DONT_KNOW / None).
    """
    correct: dict[str, bool] = {}
    for q in QUESTIONS:
        chosen = answers.get(q.id)
        correct[q.id] = chosen is not None and chosen != DONT_KNOW and chosen == q.options[q.answer]
    skills = {}
    for skill, qs in QUESTIONS_BY_SKILL.items():
        skills[skill] = round(100 * sum(correct[q.id] for q in qs) / len(qs))
    overall = round(sum(skills.values()) / len(skills))
    return {"skills": skills, "overall": overall, "correct": correct,
            "dont_know": sum(answers.get(q.id) in (None, DONT_KNOW) for q in QUESTIONS)}


def measured_level(skills: dict[str, int]) -> str:
    """Placement level implied by the skill scores alone."""
    if skills["python"] >= 75 and skills["statistics"] >= 50 and skills["machine_learning"] >= 75:
        return "Advanced"
    if skills["python"] >= 50 and (skills["statistics"] >= 50 or skills["machine_learning"] >= 50):
        return "Intermediate"
    return "Beginner"


def placement_level(measured: str, self_reported: str) -> str:
    """Trust the evidence, but stay within one step of how the learner sees themselves."""
    m, s = LEVELS.index(measured), LEVELS.index(self_reported)
    return LEVELS[max(s - 1, min(m, s + 1))]


def recommend_path(skills: dict[str, int], goal: str) -> tuple[str, list[str]]:
    """Recommended path + reasons. Walks back from the goal's path to the first unmet prerequisite."""
    goal_path = cm.GOALS.get(goal, "machine_learning")
    reasons: list[str] = []
    target = goal_path
    for _ in range(4):  # at most a few hops back along the prerequisite chain
        unmet = [(skill, need) for skill, need in PATH_REQUIREMENTS[target].items()
                 if skills[skill] < need]
        if not unmet:
            break
        skill, need = unmet[0]
        nxt = REMEDIAL_PATH[skill]
        if nxt == target:
            break
        reasons.append(f"{cm.get_path(target)['title']} works best with {SKILLS[skill]} at "
                       f"{need}%+; you scored {skills[skill]}%, so we start with "
                       f"{cm.get_path(nxt)['title']}.")
        target = nxt
    if target == goal_path:
        reasons.insert(0, f"{cm.get_path(target)['title']} matches your goal "
                          f"(\"{goal}\") and you're ready for it.")
        if target == "python_foundations" and skills["python"] >= 75:
            target = "data_analysis"
            reasons = [f"You scored {skills['python']}% in Python, so you can skip the basics "
                       "and start with Data Analysis."]
    else:
        reasons.append(f"Once you're comfortable, continue toward "
                       f"{cm.get_path(goal_path)['title']} for your goal.")
    return target, reasons


def assess(answers: dict[str, str | None], experience: str, goal: str) -> dict[str, Any]:
    """Full assessment result (JSON-serialisable; stored in users_profile.readiness)."""
    if experience not in LEVELS:
        raise ValueError(f"experience must be one of {LEVELS}")
    s = score(answers)
    skills = s["skills"]
    measured = measured_level(skills)
    path, reasons = recommend_path(skills, goal)
    return {
        "version": ASSESSMENT_VERSION,
        "taken_at": datetime.now(timezone.utc).isoformat(),
        "goal": goal,
        "experience": experience,
        "skills": skills,
        "overall": s["overall"],
        "correct": s["correct"],
        "dont_know": s["dont_know"],
        "measured_level": measured,
        "level": placement_level(measured, experience),
        "goal_path": cm.GOALS.get(goal, "machine_learning"),
        "recommended_path": path,
        "reasons": reasons,
        "strengths": [SKILLS[k] for k, v in skills.items() if v >= 75],
        "gaps": [SKILLS[k] for k, v in skills.items() if v < 50],
    }

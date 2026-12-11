"""Project Rubric: score a portfolio project from evidence, and compare with the learner's self-assessment.

Six categories (weights sum to 100): Dataset Understanding 20, Data Cleaning 15, EDA 15,
Feature Engineering 15, Modeling 20, Communication 15. Each category is scored from
concrete evidence in the Decision Journal, the predictions, the portfolio text and the
reasoning scores, so every point can be traced to something the learner did. Wrong
predictions are never penalised: making a prediction is what counts.

evaluate() returns the score, the level per category, the criteria met and missed, and
the three changes that would raise the score most. compare_self() puts the learner's own
rating next to the evidence. Computed locally; no AI call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from services import decision_journal as dj
from services import reflection_scoring as rs

LEVELS = ("Beginning", "Developing", "Proficient", "Strong")
CATEGORIES = {"understanding": ("Dataset Understanding", 20), "cleaning": ("Data Cleaning", 15),
              "eda": ("EDA", 15), "features": ("Feature Engineering", 15), "modeling": ("Modeling", 20),
              "communication": ("Communication", 15)}
DESCRIPTORS = {
    "understanding": "You chose a sensible target, explained why, and stated the problem the project solves.",
    "cleaning": "Every data-quality issue has a deliberate, justified decision.",
    "eda": "You predicted what the data would show, checked it, and wrote findings with numbers.",
    "features": "Every categorical column is encoded appropriately and scaling fits the model.",
    "modeling": "The model suits the problem, is compared with a baseline, and its result is recorded.",
    "communication": "A reader understands what you did, what you found, its limits, and what you learned.",
}


@dataclass
class Criterion:
    """One piece of evidence and the points it earns."""

    label: str
    earned: float
    possible: float
    tip: str

    @property
    def met(self) -> bool:
        """True when at least 80% of the points are earned."""
        return self.earned >= 0.8 * self.possible


@dataclass
class Category:
    """A rubric category with its criteria."""

    key: str
    title: str
    weight: int
    criteria: list[Criterion] = field(default_factory=list)

    @property
    def score(self) -> int:
        """0-100 within the category."""
        possible = sum(c.possible for c in self.criteria)
        return round(100 * sum(c.earned for c in self.criteria) / possible) if possible else 100

    @property
    def level(self) -> str:
        """Beginning / Developing / Proficient / Strong."""
        return level_for(self.score)


def level_for(score: float) -> str:
    """Rubric level for a 0-100 score."""
    return LEVELS[0] if score < 40 else LEVELS[1] if score < 60 else LEVELS[2] if score < 80 else LEVELS[3]


def _words(text: str | None) -> int:
    return len((text or "").split())


def _frac(part: int, whole: int) -> float:
    return part / whole if whole else 1.0


def _avg_reason(ds: list[dict[str, Any]], profile: dict[str, Any]) -> float:
    if not ds:
        return 0.0
    return sum(rs.score_reason(d["reason"], d["decision_type"], d["choice"], profile, subject=d.get("subject") or "")
               ["score"] for d in ds) / len(ds) / 100


def _appropriate(ds: list[dict[str, Any]]) -> float:
    if not ds:
        return 0.0
    return sum(((d.get("details") or {}).get("assessment") or {}).get("verdict") == dj.APPROPRIATE
               for d in ds) / len(ds)


def evaluate(profile: dict[str, Any], decisions: list[dict[str, Any]], predictions: list[dict[str, Any]],
             portfolio: dict[str, Any] | None) -> dict[str, Any]:
    """Score the project against the rubric."""
    folio = portfolio or {}
    current = dj.latest(decisions)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for (t, _), d in current.items():
        by_type.setdefault(t, []).append(d)
    predicted = {p["challenge"] for p in predictions}
    target = dj.current_target(decisions)
    missing_cols = {c["name"] for c in profile["column_profiles"] if c["missing"] and c["name"] != target}
    cat_cols = set(dj.subjects("encoding", profile, decisions))
    has_numeric = any(c["kind"] in ("numeric", "numeric_text") and c["name"] != target
                      for c in profile["column_profiles"])
    tgt = by_type.get("target", [])
    cleaning = by_type.get("missing_values", []) + by_type.get("duplicates", [])
    encodings = by_type.get("encoding", [])
    model = (by_type.get("model") or [None])[0]
    findings = folio.get("key_findings") or ""
    note = (model or {}).get("outcome") or ""
    outcome = rs.score_outcome(note, profile) if note else None
    C = Criterion
    cats = [
        Category("understanding", *CATEGORIES["understanding"], [
            C("Target chosen", 3 if tgt else 0, 3, "Choose your target in the Decision Journal."),
            C("Target is appropriate", 2 * _appropriate(tgt), 2, "Check the target is an outcome, not an input."),
            C("Target choice is well argued", 3 * _avg_reason(tgt, profile), 3,
              "Explain why this column is the outcome that matters, with a fact from your data."),
            C("Problem statement written", 2 if _words(folio.get("problem_statement")) >= 15 else 0, 2,
              "Write two or three sentences on the question the project answers, and for whom."),
            C("Predicted before checking", 2 if "target" in predicted else 0, 2,
              "Answer the Dataset Understanding challenge before looking at the mentor's view."),
        ]),
        Category("cleaning", *CATEGORIES["cleaning"], [
            C("Missing values addressed", 4 * _frac(len(missing_cols & {d["subject"] for d in cleaning}),
                                                    len(missing_cols)), 4,
              "Record a decision for every column with missing values."),
            C("Duplicates handled", 2 if (by_type.get("duplicates") or not profile.get("duplicate_rows")) else 0, 2,
              "Decide what to do with the duplicate rows, and say why."),
            C("Cleaning choices are appropriate", 2 * _appropriate(cleaning), 2,
              "Revisit cleaning decisions the mentor marked as worth revisiting."),
            C("Cleaning choices are well argued", 2 * _avg_reason(cleaning, profile), 2,
              "Back each cleaning reason with the share of rows it affects."),
        ]),
        Category("eda", *CATEGORIES["eda"], [
            C("Predicted which group stands out", 2 if "eda_groups" in predicted else 0, 2,
              "Answer the 'Which group stands out?' challenge in EDA."),
            C("Predicted the strongest numeric feature", 2 if "eda_driver" in predicted else 0, 2,
              "Answer the 'Which numeric feature matters most?' challenge in EDA."),
            C("Key findings written", 2 if _words(findings) >= 15 else 0, 2,
              "Write your key findings in the Portfolio Builder."),
            C("Findings use numbers", 1 if re.search(r"\d", findings) else 0, 1,
              "Add the numbers behind each finding (a rate, a median, a share)."),
            C("Findings name the columns", 1 if any(c["name"] in findings or c["name"].replace("_", " ") in findings
                                                   for c in profile["column_profiles"]) else 0, 1,
              "Name the columns your findings are about."),
        ]),
        Category("features", *CATEGORIES["features"], [
            C("Categorical columns encoded", 4 * _frac(len(cat_cols & {d["subject"] for d in encodings}),
                                                       len(cat_cols)), 4,
              "Record an encoding decision for every categorical column."),
            C("Encodings are appropriate", 2 * _appropriate(encodings) if cat_cols else 2, 2,
              "Revisit encodings marked as risky: an order where none exists is a common mistake."),
            C("Scaling decided", 2 if (by_type.get("scaling") or not has_numeric) else 0, 2,
              "Decide whether to scale, given the model you chose."),
            C("Feature choices are well argued", 2 * _avg_reason(encodings + by_type.get("scaling", []), profile)
              if (encodings or by_type.get("scaling")) else 0, 2,
              "Explain each encoding with the number and kind of categories."),
        ]),
        Category("modeling", *CATEGORIES["modeling"], [
            C("Model chosen", 2 if model else 0, 2, "Record your model choice."),
            C("Model suits the problem", 2 * _appropriate([model] if model else []), 2,
              "Use a classifier for a category and a regressor for a number."),
            C("Model choice is well argued", 2 * _avg_reason([model] if model else [], profile), 2,
              "Say why this model, which alternative you considered, and what you expect."),
            C("Result recorded with a metric", 2 if re.search(r"\d", note) else 0, 2,
              "Run the notebook and record the model's score in the model decision's note."),
            C("Compared with the baseline", 2 if (outcome and (outcome["criteria"]["comparison"] >= 2
                                                              or "baseline" in note.lower())) else 0, 2,
              "Compare your model's score with the baseline in your note."),
            C("Predicted the result first", 1 if "evaluation" in predicted else 0, 1,
              "Answer the Evaluation challenge before building your project."),
        ]),
        Category("communication", *CATEGORIES["communication"], [
            C("Limitations stated", 2 if _words(folio.get("limitations")) >= 10 else 0, 2,
              "Write what could make your results wrong or hard to generalise."),
            C("Next steps stated", 2 if _words(folio.get("next_steps")) >= 10 else 0, 2,
              "Write what you would try next, and why."),
            C("Reflection written", 2 if _words(folio.get("what_i_learned")) >= 15 else 0, 2,
              "Write what you learned and what you would do differently."),
            C("Reasoning quality across decisions", 3 * _avg_reason(list(current.values()), profile), 3,
              "Strengthen reasons below 55 using the tips in the Decision Journal."),
            C("Notes on what happened", 2 * _frac(sum(bool(d.get("outcome")) for d in current.values()),
                                                 len(current)) if current else 0, 2,
              "Add a 'What happened after' note to each decision."),
        ]),
    ]
    total = round(sum(c.score * c.weight for c in cats) / 100)
    missed = sorted((((c.possible - c.earned) * cat.weight / sum(x.possible for x in cat.criteria), cat, c)
                     for cat in cats for c in cat.criteria if not c.met), key=lambda t: -t[0])
    improvements = [{"category": cat.title, "criterion": c.label, "tip": c.tip, "points": round(gain, 1)}
                    for gain, cat, c in missed[:3]]
    return {"score": total, "level": level_for(total), "categories": cats, "improvements": improvements}


def compare_self(result: dict[str, Any], ratings: dict[str, str]) -> list[dict[str, str]]:
    """The learner's own rating next to the evidence, with a short interpretation."""
    out = []
    for cat in result["categories"]:
        own = ratings.get(cat.key)
        if not own:
            continue
        gap = LEVELS.index(own) - LEVELS.index(cat.level)
        if gap == 0:
            note = "Your rating matches the evidence."
        elif gap > 0:
            missing = next((c for c in cat.criteria if not c.met), None)
            note = "You rated yourself higher than the evidence shows." + (
                f" Missing: {missing.label.lower()}. {missing.tip}" if missing else "")
        else:
            note = "The evidence is stronger than your rating: give yourself credit for this."
        out.append({"category": cat.title, "self": own, "evidence": cat.level, "score": str(cat.score), "note": note})
    return out


def markdown(result: dict[str, Any], ratings: dict[str, str] | None = None) -> str:
    """The rubric report as Markdown."""
    lines = [f"# Project rubric: {result['score']}/100 ({result['level']})", "",
             "| Category | Weight | Score | Level | Self-assessment |", "|---|---|---|---|---|"]
    for cat in result["categories"]:
        lines.append(f"| {cat.title} | {cat.weight}% | {cat.score} | {cat.level} | {(ratings or {}).get(cat.key, '')} |")
    for cat in result["categories"]:
        lines += ["", f"## {cat.title}", "", f"*{DESCRIPTORS[cat.key]}*", ""]
        lines += [f"- [{'x' if c.met else ' '}] {c.label} ({c.earned:.1f} of {c.possible:g})"
                  + ("" if c.met else f": {c.tip}") for c in cat.criteria]
    if result["improvements"]:
        lines += ["", "## Areas for improvement", ""]
        lines += [f"{i}. **{x['category']}, {x['criterion'].lower()}.** {x['tip']}"
                  for i, x in enumerate(result["improvements"], 1)]
    return "\n".join(lines) + "\n"

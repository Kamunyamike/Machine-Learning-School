"""Project Roadmap Engine: a clear learning journey from the moment a dataset is uploaded.

roadmap(profile, decisions, predictions, portfolio) returns, computed locally from the
dataset profile (no AI call):

* project title, target (the learner's choice, or the suggested one), problem type
* difficulty (Beginner / Intermediate / Advanced) with the reasons behind it
* estimated time, per stage and in total
* the seven-stage workflow (Dataset Understanding, Data Cleaning, EDA, Feature Engineering,
  Modeling, Evaluation, Portfolio Generation), each with tasks written for this dataset and a
  status (done / current / to do) from the Decision Journal, predictions and portfolio
* recommended models, chosen from the models the platform already teaches
* learning outcomes this dataset gives practice in
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from services import dataset_guidance as guide
from services import decision_journal as dj

STAGES = ("understanding", "cleaning", "eda", "features", "modeling", "evaluation", "portfolio")
STAGE_TITLES = {"understanding": "Dataset Understanding", "cleaning": "Data Cleaning", "eda": "EDA",
                "features": "Feature Engineering", "modeling": "Modeling", "evaluation": "Evaluation",
                "portfolio": "Portfolio Generation"}
DONE, CURRENT, UPCOMING = "done", "current", "upcoming"
UNIT_TOKENS = {"kes", "ksh", "usd", "eur", "pct", "percent", "cm", "kg", "km", "mm", "ml", "id", "num", "flag"}
CATEGORICAL = ("categorical", "boolean")
NUMERIC = ("numeric", "numeric_text")


@dataclass
class Stage:
    """One stage of the project workflow."""

    key: str
    title: str
    goal: str
    tasks: list[str]
    minutes: int
    status: str = UPCOMING


@dataclass
class Roadmap:
    """The project roadmap for one dataset."""

    title: str
    target: str | None
    target_is_suggestion: bool
    task: str
    difficulty: str
    difficulty_reasons: list[str]
    minutes: int
    stages: list[Stage]
    models: list[dict[str, str]]
    outcomes: list[str]
    current: str | None = None
    progress: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def time_label(self) -> str:
        """'About 3 hours' / 'About 2.5 hours' / 'About 45 minutes'."""
        if self.minutes < 60:
            return f"About {int(round(self.minutes / 15) * 15) or 15} minutes"
        hours = round(self.minutes / 30) / 2
        return f"About {hours:g} hour{'s' if hours != 1 else ''}"


def humanize(column: str) -> str:
    """'income_kes' -> 'income (KES)', 'child_diarrhoea_2wks' -> 'child diarrhoea (2 weeks)'."""
    tokens = [t for t in re.split(r"[_\s]+", column.strip()) if t]
    words, units = [], []
    for t in tokens:
        low = t.lower()
        if low in {"kes", "ksh", "usd", "eur"}:
            units.append(low.upper())
        elif re.fullmatch(r"\d+wks?", low):
            units.append(f"{re.sub(r'wks?', '', low)} weeks")
        elif re.fullmatch(r"\d+d(ays?)?", low):
            units.append(f"{re.sub(r'[a-z]+', '', low)} days")
        elif re.fullmatch(r"\d+(m|mo|mths?)", low):
            units.append(f"{re.sub(r'[a-z]+', '', low)} months")
        elif low in ("pct", "percent"):
            units.append("%")
        elif low not in UNIT_TOKENS:
            words.append(low)
    text = " ".join(words) or column
    return f"{text} ({', '.join(units)})" if units else text


def project_title(target: str | None, task: str, filename: str) -> str:
    """'Predict household income (KES)' style titles."""
    if not target:
        stem = filename.rsplit(".", 1)[0].replace("_", " ")
        return f"Explore {stem}"
    return f"Predict {humanize(target)}"


def _cols(profile: dict[str, Any], kinds: tuple[str, ...], exclude: str | None = None) -> list[dict[str, Any]]:
    return [c for c in profile["column_profiles"] if c["kind"] in kinds and c["name"] != exclude]


def eda_column(profile: dict[str, Any], target: str | None) -> str | None:
    """The categorical column best suited to a group comparison: few categories, little missing."""
    cats = [c for c in _cols(profile, CATEGORICAL, target) if 2 <= c["unique"] <= 12]
    if not cats:
        return None
    return min(cats, key=lambda c: (not 3 <= c["unique"] <= 8, c["missing_pct"], c["unique"]))["name"]


def outcome_phrase(target: str | None, task: str) -> str:
    """'the highest rate of `y`' / 'the highest average `y`'."""
    t = f"`{target}`" if target else "the target"
    return f"the highest average {t}" if task == "regression" else f"the highest rate of {t}"


def _imbalanced(profile: dict[str, Any], target: str | None) -> bool:
    col = next((c for c in profile["column_profiles"] if c["name"] == target), None)
    if not col or not col.get("top_values") or not profile.get("rows"):
        return False
    return col["top_values"][0][1] / profile["rows"] >= 0.75


def difficulty(profile: dict[str, Any], target: str | None, task: str) -> tuple[str, list[str]]:
    """Difficulty and the reasons for it, from the size and messiness of the data."""
    reasons: list[str] = []
    issues = guide.cleaning_suggestions(profile)
    high_card = [c["name"] for c in _cols(profile, CATEGORICAL, target) if c["unique"] > 15]
    checks = [
        (profile["rows"] > 5000, f"{profile['rows']:,} rows"),
        (profile["columns"] > 20, f"{profile['columns']} columns to understand"),
        (profile["missing_pct"] > 8, f"{profile['missing_pct']}% of values missing"),
        (len(issues) > 6, f"{len(issues)} cleaning issues to decide on"),
        (bool(high_card), f"categorical columns with many distinct labels ({', '.join(high_card[:2])})"),
        (task == "classification" and _imbalanced(profile, target), "an imbalanced target"),
        (bool(_cols(profile, ("text", "datetime"))), "text or date columns that need feature work"),
    ]
    reasons = [why for hit, why in checks if hit]
    level = "Beginner" if len(reasons) <= 1 else ("Intermediate" if len(reasons) <= 3 else "Advanced")
    if not reasons:
        reasons = ["a small, fairly clean dataset"]
    return level, reasons


def recommended_models(task: str, profile: dict[str, Any], target: str | None) -> list[dict[str, str]]:
    """Two models from the existing curriculum: an interpretable baseline and a non-linear model."""
    if task == "regression":
        first = {"name": "Linear Regression",
                 "why": "an interpretable baseline: each coefficient shows how a feature moves the prediction"}
    else:
        first = {"name": "Logistic Regression",
                 "why": "an interpretable baseline that gives probabilities and clear feature effects"}
    second = {"name": "Random Forest",
              "why": "captures non-linear effects and interactions without scaling, and ranks feature importance"}
    if len(_cols(profile, CATEGORICAL, target)) > len(_cols(profile, NUMERIC, target)):
        second["why"] += "; it handles many encoded categories well"
    return [first, second]


def learning_outcomes(profile: dict[str, Any], target: str | None, task: str) -> list[str]:
    """What this dataset gives practice in (most specific first, at most six)."""
    out: list[str] = []
    if any(c["missing"] for c in profile["column_profiles"]):
        out.append("Handling missing data")
    if profile.get("duplicate_rows"):
        out.append("Detecting and removing duplicates")
    if _cols(profile, CATEGORICAL, target):
        out.append("Feature encoding")
    if any(c.get("outliers") for c in profile["column_profiles"]):
        out.append("Outliers and robust scaling")
    if task == "classification" and _imbalanced(profile, target):
        out.append("Class imbalance and choosing the right metric")
    metric = ("Regression metrics (MAE, R2)" if task == "regression"
              else "Classification metrics (precision, recall, balanced accuracy)")
    return out[:3] + [metric, "Model interpretation", "Communicating results in a portfolio project"]


def _stages(profile: dict[str, Any], target: str | None, task: str) -> list[Stage]:
    issues = guide.cleaning_suggestions(profile)
    cats = _cols(profile, CATEGORICAL, target)
    nums = _cols(profile, NUMERIC, target)
    missing = sorted((c for c in profile["column_profiles"] if c["missing"]),
                     key=lambda c: c["missing_pct"], reverse=True)
    tgt = f"`{target}`" if target else "the target"
    clean_tasks = ([f"Decide how to handle missing values in {', '.join(c['name'] for c in missing[:3])}"
                    + (f" and {len(missing) - 3} more" if len(missing) > 3 else "")] if missing else [])
    if profile.get("duplicate_rows"):
        clean_tasks.append(f"Decide what to do with {profile['duplicate_rows']:,} duplicate rows")
    clean_tasks += [f"{i['column']}: {i['issue']}" for i in issues
                    if i["priority"] == "High" and i["column"] not in {c["name"] for c in missing}][:2]
    group = eda_column(profile, target)
    metric = "MAE and R2" if task == "regression" else "precision, recall and balanced accuracy"
    return [
        Stage("understanding", STAGE_TITLES["understanding"], "Know what each column means and what you will predict.",
              [f"Read the column guide for all {profile['columns']} columns",
               f"Choose the target and confirm it is {'a number' if task == 'regression' else 'a class'}",
               "Predict the problem type before you check it"],
              min(40, 15 + profile["columns"])),
        Stage("cleaning", STAGE_TITLES["cleaning"], "Make the data trustworthy without throwing information away.",
              clean_tasks or ["Confirm there is nothing to clean, and record why"],
              min(60, 10 + 8 * len(clean_tasks))),
        Stage("eda", STAGE_TITLES["eda"], f"Find which features are related to {tgt}.",
              ([f"Predict which {group} group has {outcome_phrase(target, task)}, then check"]
               if group else []) + ([f"Predict which numeric feature is most related to {tgt}"] if nums else [])
              + ["Write your key findings with numbers"], 30),
        Stage("features", STAGE_TITLES["features"], "Turn every column into numbers a model can use.",
              ([f"Choose an encoding for {len(cats)} categorical column{'s' if len(cats) != 1 else ''}"]
               if cats else []) + (["Decide whether to scale the numeric features"] if nums else []),
              min(45, 10 + 5 * len(cats))),
        Stage("modeling", STAGE_TITLES["modeling"], "Train a first model and know the baseline it must beat.",
              ["Predict the baseline score before you see it", "Choose and justify your first model"], 30),
        Stage("evaluation", STAGE_TITLES["evaluation"], "Judge the model honestly against the baseline.",
              ["Predict your model's score before it runs", f"Compare it with the baseline using {metric}",
               "Write what happened in the model decision's note"], 25),
        Stage("portfolio", STAGE_TITLES["portfolio"], "Publish a project an employer can read in five minutes.",
              ["Write the problem statement, findings and what you learned",
               "Rate your project against the rubric", "Build and download the GitHub-ready project"], 30),
    ]


def _status(stages: list[Stage], profile: dict[str, Any], decisions: list[dict[str, Any]],
            predictions: list[dict[str, Any]], portfolio: dict[str, Any] | None, target: str | None) -> None:
    current = dj.latest(decisions)
    made = {t for t, _ in current}
    predicted = {p["challenge"] for p in predictions}
    folio = portfolio or {}
    model = current.get(("model", ""))
    cats = {c["name"] for c in _cols(profile, CATEGORICAL, target)}
    missing = {c["name"] for c in profile["column_profiles"] if c["missing"] and c["name"] != target}
    done = {
        "understanding": "target" in made,
        "cleaning": (missing <= {s for t, s in current if t == "missing_values"}
                     and ("duplicates" in made or not profile.get("duplicate_rows"))),
        "eda": bool(folio.get("key_findings")) or {"eda_groups", "eda_driver"} & predicted == {"eda_groups", "eda_driver"},
        "features": cats <= {s for t, s in current if t == "encoding"} and ("scaling" in made or not _cols(profile, NUMERIC, target)),
        "modeling": "model" in made,
        "evaluation": bool(model and re.search(r"\d", model.get("outcome") or ""))
                      or any(p["challenge"] == "evaluation" and p.get("actual") for p in predictions),
        "portfolio": bool(folio.get("what_i_learned") and folio.get("problem_statement")),
    }
    first_open = next((s.key for s in stages if not done[s.key]), None)
    for s in stages:
        s.status = DONE if done[s.key] else (CURRENT if s.key == first_open else UPCOMING)


def roadmap(profile: dict[str, Any], decisions: list[dict[str, Any]] | None = None,
            predictions: list[dict[str, Any]] | None = None,
            portfolio: dict[str, Any] | None = None) -> Roadmap:
    """The project roadmap for a dataset, with progress from the learner's work so far."""
    decisions, predictions = decisions or [], predictions or []
    chosen = dj.current_target(decisions)
    cands = profile.get("target_candidates") or []
    target = chosen or (cands[0]["column"] if cands else None)
    task = dj.task_for(profile, target)
    level, reasons = difficulty(profile, target, task)
    stages = _stages(profile, target, task)
    _status(stages, profile, decisions, predictions, portfolio, target)
    title = (portfolio or {}).get("title") or project_title(target, task, profile.get("name", "dataset"))
    done = sum(s.status == DONE for s in stages)
    notes = [] if chosen or not target else [
        f"`{target}` is the suggested target. Confirm or change it in Dataset Understanding."]
    return Roadmap(title=title, target=target, target_is_suggestion=not chosen, task=task, difficulty=level,
                   difficulty_reasons=reasons, minutes=sum(s.minutes for s in stages), stages=stages,
                   models=recommended_models(task, profile, target), outcomes=learning_outcomes(profile, target, task),
                   current=next((s.key for s in stages if s.status == CURRENT), None),
                   progress=round(100 * done / len(stages)), notes=notes)


def markdown(r: Roadmap) -> str:
    """The roadmap as Markdown (for the project report)."""
    lines = [f"**Project:** {r.title}  ", f"**Target:** `{r.target or 'not chosen'}` ({r.task})  ",
             f"**Difficulty:** {r.difficulty} ({'; '.join(r.difficulty_reasons)})  ",
             f"**Estimated time:** {r.time_label}", "", "**Workflow**", ""]
    lines += [f"{i}. {s.title}{' (done)' if s.status == DONE else ''}" for i, s in enumerate(r.stages, 1)]
    lines += ["", "**Recommended models:** " + "; ".join(f"{m['name']} ({m['why']})" for m in r.models), "",
              "**Learning outcomes:** " + ", ".join(r.outcomes)]
    return "\n".join(lines)

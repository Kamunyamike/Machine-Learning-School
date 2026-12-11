"""AI Dataset Mentor: teach the current lesson using the learner's own dataset.

When a dataset is active, the AI Instructor's system prompt gains:
  * the dataset profile, every column and sample rows (dataset_profiler.to_prompt_context)
  * the learner's step in the 8-step Dataset Journey
  * a lesson-to-dataset bridge naming the learner's real columns that fit
    the current lesson (e.g. One-Hot Encoding -> "water_source (6 values)")
so that examples, questions and code use the learner's data, not generic toys.

Everything here is deterministic; it also powers the offline (no API key) mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from services import dataset_profiler as dp
from services import decision_journal as dj


@dataclass(frozen=True)
class JourneyStep:
    """One step of the guided dataset journey."""

    key: str
    title: str
    short: str
    goal: str
    question: str


JOURNEY: list[JourneyStep] = [
    JourneyStep("columns", "Understanding columns", "Columns",
                "Know what every column means, which one is the target and which are identifiers.",
                "Looking only at the column names, which column would you most like to predict, and why?"),
    JourneyStep("dtypes", "Data types", "Types",
                "Check each column's type; fix numbers stored as text and parse dates.",
                "Which columns do you expect to be numbers, and does pandas agree with you?"),
    JourneyStep("missing", "Missing values", "Missing",
                "Find missing values, understand why they are missing, and choose a strategy per column.",
                "If a value is missing, could the fact that it is missing itself tell us something?"),
    JourneyStep("distributions", "Distributions", "Distributions",
                "Describe the shape of numeric columns and the balance of categorical ones.",
                "Which numeric column do you think is most skewed, and how would you check?"),
    JourneyStep("outliers", "Outliers", "Outliers",
                "Detect extreme values and decide whether they are errors or genuine.",
                "Is every extreme value an error? How would you tell the difference here?"),
    JourneyStep("features", "Feature engineering", "Features",
                "Encode categories, scale numbers and create new informative features.",
                "Which new column could you create from the existing ones that might help a model?"),
    JourneyStep("model", "Model selection", "Model",
                "Frame the problem (classification or regression) and choose a sensible first model.",
                "Is this a classification or a regression problem, and what would a simple baseline be?"),
    JourneyStep("evaluation", "Model evaluation", "Evaluation",
                "Split the data properly, pick the right metrics and interpret the results.",
                "Which mistake would be more costly for this problem, and which metric captures it?"),
]
STEP_COUNT = len(JOURNEY)


def step(index: int) -> JourneyStep:
    """Journey step by 0-based index (clamped to the valid range)."""
    return JOURNEY[max(0, min(STEP_COUNT - 1, int(index)))]


# ---------------------------------------------------------------------------
# Lesson <-> dataset bridge
# ---------------------------------------------------------------------------

def _names(cols: list[dict[str, Any]], n: int = 4, detail: str = "") -> str:
    parts = []
    for c in cols[:n]:
        extra = ""
        if detail == "unique":
            extra = f" ({c['unique']} values)"
        elif detail == "missing":
            extra = f" ({c['missing_pct']}% missing)"
        elif detail == "outliers":
            extra = f" ({c.get('outliers', 0)} outliers)"
        parts.append(f"`{c['name']}`{extra}")
    return ", ".join(parts)


def lesson_bridge(profile: dict[str, Any], lesson: dict[str, Any] | None) -> str:
    """One or two sentences mapping the current lesson onto the learner's real columns."""
    if not lesson:
        return "No lesson selected: follow the Dataset Journey step."
    title = lesson["title"].lower()
    skills = " ".join(lesson.get("skills", [])).lower()
    cats = [c for c in dp.columns_of_kind(profile, "categorical", "boolean") if 2 <= c["unique"] <= 15]
    nums = dp.columns_of_kind(profile, "numeric")
    missing = sorted((c for c in profile["column_profiles"] if c["missing"]), key=lambda c: -c["missing_pct"])
    outliers = sorted((c for c in nums if c.get("outliers")), key=lambda c: -c.get("outliers", 0))
    target = profile["target_candidates"][0] if profile["target_candidates"] else None
    tgt = f"`{target['column']}` ({target['task']})" if target else "a target column the learner chooses"

    if "encoding" in title or "mapping" in title or "encoding" in skills:
        if cats:
            return (f"Apply this lesson to the learner's categorical columns: {_names(cats, detail='unique')}. "
                    "Ask which are nominal and which are ordinal before encoding.")
        return "The dataset has few low-cardinality categories; discuss why encoding may not be needed here."
    if "missing" in title:
        return (f"Columns with missing values: {_names(missing, detail='missing')}." if missing
                else "This dataset has no missing values; ask the learner how they would verify that.")
    if "outlier" in title or "duplicates" in title:
        dup = f"{profile['duplicate_rows']} duplicate rows. " if profile["duplicate_rows"] else ""
        return dup + (f"Numeric columns with outliers: {_names(outliers, detail='outliers')}."
                      if outliers else "No strong IQR outliers were found.")
    if "scal" in title or "normal" in title:
        return f"Compare the ranges of {_names(nums)} to motivate scaling."
    if any(k in title for k in ("split", "regression", "overfitting", "ridge", "lasso", "project",
                                "machine learning", "classification")):
        return (f"Use {tgt} as the target. Candidate features: {_names(nums + cats, n=6)}. "
                "Always split before fitting any transformer.")
    if any(k in skills for k in ("visual", "eda", "pandas")) or "group" in title or "chart" in title:
        if cats and nums:
            return f"Explore `{nums[0]['name']}` across groups of `{cats[0]['name']}`."
        return f"Explore the columns {_names(nums + cats)}."
    if any(k in skills for k in ("deep learning", "neural", "llm", "rag", "computer vision", "nlp")):
        return (f"This lesson is not tabular-first. Connect it to the dataset where it fits, e.g. a small "
                f"neural network predicting {tgt}.")
    return f"Use the learner's columns {_names(nums + cats)} for every example in this lesson."


# ---------------------------------------------------------------------------
# Prompt context & messages
# ---------------------------------------------------------------------------

def dataset_context(profile: dict[str, Any], stage: int, lesson: dict[str, Any] | None,
                    decisions: list[dict[str, Any]] | None = None) -> str:
    """The block added to the instructor's system prompt while a dataset is active
    (profile, journey step, lesson bridge, mentor rules and the learner's Decision Journal)."""
    s = step(stage)
    return (
        "\nLEARNER'S DATASET (this is now the teaching context)\n"
        f"{dp.to_prompt_context(profile)}\n\n"
        f"Load it in code with: {dp.load_code(profile['name'])}\n\n"
        f"DATASET JOURNEY: step {stage + 1} of {STEP_COUNT}: {s.title}. Goal: {s.goal}\n"
        f"Lesson-to-dataset bridge: {lesson_bridge(profile, lesson)}\n\n"
        "DATASET MENTOR RULES\n"
        "1. Teach with THIS dataset only. Every example, question and code snippet must use its real "
        "column names. Do not invent columns or switch to toy datasets.\n"
        "2. Work like a private instructor sitting beside the learner: refer to specific columns, values "
        "and counts from the profile.\n"
        "3. Combine the current lesson with the current journey step; when the learner completes the "
        "step, suggest moving to the next one.\n"
        "4. Code must be runnable on the learner's file after the load line above.\n"
        "5. Some details are only in the profile, not the full data; say 'in your data' only for facts "
        "shown in the profile, otherwise ask the learner to run the code and report back.\n"
        "6. When the learner makes a major choice, ask for their reason and suggest recording it in the "
        "Decision Journal.\n"
        + dj.journal_context(decisions or [], profile=profile)
    )


def welcome_message(profile: dict[str, Any], stage: int, lesson: dict[str, Any] | None,
                    learner: dict[str, Any] | None = None,
                    decisions: list[dict[str, Any]] | None = None) -> str:
    """First message when a dataset becomes the teaching context (recalls the latest decision)."""
    name = ((learner or {}).get("student_name") or "there").split()[0]
    s = step(stage)
    cols = [c["name"] for c in profile["column_profiles"]]
    shown = ", ".join(f"`{c}`" for c in cols[:8]) + (", ..." if len(cols) > 8 else "")
    lesson_line = f" We'll connect it to your current lesson, **{lesson['title']}**." if lesson else ""
    return (
        f"Hi {name}. Let's explore your dataset together.\n\n"
        f"**{profile['name']}** has {profile['rows']:,} rows and {profile['columns']} columns: {shown}.{lesson_line}\n\n"
        f"We'll work through eight steps, from understanding the columns to evaluating a model. "
        f"We're on step {stage + 1}: **{s.title}**.\n\n"
        + _journal_recall(decisions or [])
        + f"Before I explain anything: {s.question}"
    )


def _journal_recall(decisions: list[dict[str, Any]]) -> str:
    """A line recalling the learner's most recent decision, so the journey continues where it left off."""
    if not decisions:
        return ""
    current = list(dj.latest(decisions).values())
    return (f"Your Decision Journal has {len(current)} decision{'s' if len(current) != 1 else ''}. "
            f"{dj.recap_sentence(current[-1])}\n\n")


def _missing_table(profile: dict[str, Any]) -> str:
    rows = [c for c in profile["column_profiles"] if c["missing"]]
    if not rows:
        return "No missing values were found."
    return "\n".join(f"- `{c['name']}`: {c['missing']:,} missing ({c['missing_pct']}%)" for c in rows[:10])


def offline_reply(question: str, profile: dict[str, Any], stage: int,
                  lesson: dict[str, Any] | None, note: str | None = None) -> str:
    """Deterministic, dataset-specific guidance for each journey step (no API key needed).

    ``note`` replaces the default first line (used by the fallback mentor).
    """
    s = step(stage)
    load = dp.load_code(profile["name"])
    nums = dp.columns_of_kind(profile, "numeric")
    cats = dp.columns_of_kind(profile, "categorical", "boolean")
    target = profile["target_candidates"][0] if profile["target_candidates"] else None
    default_note = "_Offline mode: guidance generated from your dataset profile._\n\n"
    header = ((note if note is not None else default_note)
              + f"### Step {stage + 1} of {STEP_COUNT}: {s.title}\n{s.goal}\n\n")
    if s.key == "columns":
        body = "\n".join(f"- `{c['name']}`: {c['kind']}, {c['unique']} unique values"
                         for c in profile["column_profiles"][:12])
        code = f"{load}\nprint(df.shape)\ndf.head()"
    elif s.key == "dtypes":
        text_nums = dp.columns_of_kind(profile, "numeric_text")
        body = ("Numbers stored as text: " + ", ".join(f"`{c['name']}`" for c in text_nums)
                if text_nums else "pandas has inferred numeric columns correctly.")
        fix = (f"\ndf['{text_nums[0]['name']}'] = pd.to_numeric(df['{text_nums[0]['name']}']"
               ".astype(str).str.replace(',', ''), errors='coerce')") if text_nums else ""
        code = f"{load}\ndf.info(){fix}"
    elif s.key == "missing":
        body = _missing_table(profile)
        code = f"{load}\ndf.isna().mean().sort_values(ascending=False).head(10)"
    elif s.key == "distributions":
        skewed = sorted(nums, key=lambda c: -abs((c.get("stats") or {}).get("skew") or 0))[:3]
        body = "Most skewed numeric columns: " + (", ".join(
            f"`{c['name']}` (skew {c['stats']['skew']})" for c in skewed) or "none found")
        col = skewed[0]["name"] if skewed else (nums[0]["name"] if nums else df_col(profile))
        code = f"{load}\nimport plotly.express as px\npx.histogram(df, x='{col}').show()"
    elif s.key == "outliers":
        out = sorted((c for c in nums if c.get("outliers")), key=lambda c: -c["outliers"])[:4]
        body = "\n".join(f"- `{c['name']}`: {c['outliers']} values outside 1.5 x IQR" for c in out) \
            or "No IQR outliers were found."
        col = out[0]["name"] if out else (nums[0]["name"] if nums else df_col(profile))
        code = (f"{load}\nq1, q3 = df['{col}'].quantile([0.25, 0.75])\niqr = q3 - q1\n"
                f"df[(df['{col}'] < q1 - 1.5 * iqr) | (df['{col}'] > q3 + 1.5 * iqr)]")
    elif s.key == "features":
        low = [c for c in cats if 2 <= c["unique"] <= 15]
        body = lesson_bridge(profile, lesson)
        enc = ", ".join(repr(c["name"]) for c in low[:3])
        code = f"{load}\ndf_encoded = pd.get_dummies(df, columns=[{enc}], drop_first=True)" if low \
            else f"{load}\ndf.describe()"
    elif s.key == "model":
        body = (f"Likely target: `{target['column']}`, a **{target['task']}** problem."
                if target else "Choose your target column first.")
        model = "LogisticRegression" if target and target["task"] == "classification" else "LinearRegression"
        code = f"{load}\nfrom sklearn.linear_model import {model}\n# baseline model: {model}()"
    else:
        metric = ("classification_report" if target and target["task"] == "classification"
                  else "mean_absolute_error")
        body = f"Split before fitting anything, then report `{metric}` on the test set."
        strat = ", stratify=y" if target and target["task"] == "classification" else ""
        tcol = target["column"] if target else "TARGET"
        code = (f"{load}\nfrom sklearn.model_selection import train_test_split\n"
                f"X = df.drop(columns=['{tcol}'])\ny = df['{tcol}']\n"
                f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42{strat})")
    bridge = f"\n\n**Connecting to {lesson['title']}:** {lesson_bridge(profile, lesson)}" if lesson else ""
    return f"{header}{body}\n\n```python\n{code}\n```{bridge}\n\n**Your turn:** {s.question}"


def df_col(profile: dict[str, Any]) -> str:
    """Name of the first column, as a safe fallback for code examples."""
    return profile["column_profiles"][0]["name"]

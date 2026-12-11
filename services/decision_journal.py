"""Decision Journal: the learner's major choices on their own dataset.

Six decision types: target, missing values, duplicates, encoding, scaling,
model. Each entry stores (1) what the learner chose, (2) why, and (3) what
happened after: a measured outcome computed here on the learner's data, plus
the learner's own note. Every entry also gets a deterministic assessment
(appropriate / worth revisiting / may cause problems) with the reason.

The journal feeds the AI mentor (journal_context: "Earlier you decided..."),
the fallback mentor (recap), and the exports in decision_exports.py
(notebook documentation, project report, reflection prompts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from services import dataset_profiler as dp

APPROPRIATE, CONSIDER, RISKY = "appropriate", "consider", "risky"
VERDICT_LABEL = {APPROPRIATE: "Appropriate", CONSIDER: "Worth revisiting", RISKY: "May cause problems"}
ORDINAL_WORDS = {"low", "medium", "high", "none", "primary", "secondary", "tertiary", "poor", "fair",
                 "good", "excellent", "never", "sometimes", "often", "always", "small", "large",
                 "mild", "moderate", "severe", "basic", "limited", "safely managed", "unimproved"}
DISTANCE_MODELS = ("Logistic Regression", "Linear Regression", "k-Nearest Neighbours",
                   "Support Vector Machine", "Ridge Regression")
TREE_MODELS = ("Decision Tree", "Random Forest", "Gradient Boosting")


@dataclass(frozen=True)
class DecisionType:
    """One kind of decision and its wording."""

    key: str
    label: str
    question: str          # asked when recording it
    reflection: str        # asked in the reflection material


DECISION_TYPES: dict[str, DecisionType] = {d.key: d for d in [
    DecisionType("target", "Target selected", "Which column will your model predict?",
                 "Is this target something you could actually know at prediction time, and does it answer "
                 "the question you care about?"),
    DecisionType("missing_values", "Missing value strategy", "How will you handle missing values here?",
                 "What could the missing values mean, and how might your strategy bias the model?"),
    DecisionType("duplicates", "Duplicate strategy", "What will you do with duplicate rows?",
                 "Were the duplicates errors or real repeated events? How did you check?"),
    DecisionType("encoding", "Encoding choice", "How will you turn this column into numbers?",
                 "Does your encoding imply an order or a distance that does not exist in the data?"),
    DecisionType("scaling", "Scaling choice", "How will you scale the numeric features?",
                 "Which of your models are sensitive to feature scale, and why?"),
    DecisionType("model", "Model choice", "Which model will you start with?",
                 "What baseline did your model have to beat, and did it?"),
]}
ORDER = list(DECISION_TYPES)


# ---------------------------------------------------------------------------
# Options for each decision
# ---------------------------------------------------------------------------

def _col(profile: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next((c for c in profile["column_profiles"] if c["name"] == name), None)


def current_target(decisions: list[dict[str, Any]]) -> str | None:
    """The learner's latest target choice, if any."""
    latest_target = latest(decisions).get(("target", ""))
    return latest_target["choice"] if latest_target else None


def task_for(profile: dict[str, Any], target: str | None) -> str:
    """classification | regression for a target column."""
    c = _col(profile, target) if target else None
    if c is None:
        cand = profile.get("target_candidates") or []
        return cand[0]["task"] if cand else "classification"
    return "regression" if c["kind"] in ("numeric", "numeric_text") and c["unique"] > 15 else "classification"


def subjects(decision_type: str, profile: dict[str, Any], decisions: list[dict[str, Any]]) -> list[str]:
    """Columns a decision can be about ('' = the whole dataset)."""
    target = current_target(decisions)
    if decision_type == "missing_values":
        return [c["name"] for c in profile["column_profiles"] if c["missing"]]
    if decision_type == "encoding":
        return [c["name"] for c in profile["column_profiles"]
                if c["kind"] in ("categorical", "boolean") and c["name"] != target]
    return [""]


def options(decision_type: str, profile: dict[str, Any], subject: str,
            decisions: list[dict[str, Any]]) -> list[str]:
    """The choices offered for a decision."""
    if decision_type == "target":
        cands = [t["column"] for t in profile.get("target_candidates", [])]
        usable = [c["name"] for c in profile["column_profiles"]
                  if c["kind"] in ("numeric", "numeric_text", "categorical", "boolean")]
        return cands + [u for u in usable if u not in cands]
    if decision_type == "missing_values":
        c = _col(profile, subject) or {}
        if c.get("kind") in ("numeric", "numeric_text"):
            fills = ["Fill with the median", "Fill with the mean"]
        else:
            fills = ["Fill with the most frequent value", "Fill with 'Unknown'"]
        return fills + ["Add a missing indicator and fill", "Drop rows with missing values",
                        "Drop the column", "Leave as is"]
    if decision_type == "duplicates":
        return ["Drop exact duplicates", "Drop duplicates by ID column", "Keep duplicates"]
    if decision_type == "encoding":
        c = _col(profile, subject) or {}
        base = ["One-hot encoding", "Ordinal encoding", "Target encoding", "Frequency encoding",
                "Drop the column"]
        return (["Binary 0/1 mapping"] + base) if c.get("kind") == "boolean" else base
    if decision_type == "scaling":
        return ["StandardScaler", "MinMaxScaler", "RobustScaler", "Log transform skewed columns",
                "No scaling"]
    if task_for(profile, current_target(decisions)) == "regression":
        return ["Linear Regression", "Ridge Regression", "Decision Tree", "Random Forest",
                "Gradient Boosting", "k-Nearest Neighbours"]
    return ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting",
            "k-Nearest Neighbours", "Support Vector Machine"]


# ---------------------------------------------------------------------------
# What happened after: measured on the learner's data
# ---------------------------------------------------------------------------

def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")


def _id_column(profile: dict[str, Any]) -> str | None:
    return next((c["name"] for c in profile["column_profiles"] if c["kind"] == "identifier"), None)


def measure(decision_type: str, subject: str, choice: str, df: pd.DataFrame | None,
            profile: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    """Describe the measurable effect of a choice on the learner's data (or the profile)."""
    if decision_type == "target":
        col = choice
        if df is None or col not in df:
            return f"Target set to {col} ({task_for(profile, col)})."
        if task_for(profile, col) == "classification":
            shares = df[col].astype(str).value_counts(normalize=True).head(4)
            parts = ", ".join(f"{k} {v:.0%}" for k, v in shares.items())
            note = " Imbalanced: use a stratified split and look beyond accuracy." if shares.iloc[0] >= 0.7 else ""
            return f"Classification target with {df[col].nunique()} classes: {parts}.{note}"
        y = _numeric(df, col).dropna()
        return f"Regression target: median {y.median():.4g}, range {y.min():.4g} to {y.max():.4g}."
    if df is None:
        return "Measured when the file is available in this session."
    rows, cols = df.shape
    if decision_type == "duplicates":
        id_col = _id_column(profile)
        if choice == "Drop exact duplicates":
            after = len(df.drop_duplicates())
        elif choice == "Drop duplicates by ID column" and id_col:
            after = len(df.drop_duplicates(subset=[id_col]))
        else:
            return f"{int(df.duplicated().sum()):,} duplicate rows kept ({rows:,} rows)."
        return f"Rows: {rows:,} to {after:,} ({rows - after:,} removed, {(rows - after) / rows:.1%})."
    if decision_type == "missing_values" and subject in df:
        n_missing = int(df[subject].isna().sum())
        if choice == "Drop rows with missing values":
            return (f"Rows: {rows:,} to {rows - n_missing:,} ({n_missing:,} removed, "
                    f"{n_missing / rows:.1%} of the data).")
        if choice == "Drop the column":
            return f"Columns: {cols} to {cols - 1}; {subject} removed with its {n_missing:,} missing values."
        if choice == "Leave as is":
            return f"{n_missing:,} missing values remain; most scikit-learn models will raise an error on them."
        numeric_col = (_col(profile, subject) or {}).get("kind") in ("numeric", "numeric_text")
        if ("median" in choice or "mean" in choice) and not numeric_col:
            return f"{subject} is not numeric, so a {choice.split()[-1]} cannot be computed; {n_missing:,} values stay missing."
        if "median" in choice or "mean" in choice:
            stat = _numeric(df, subject).median() if "median" in choice else _numeric(df, subject).mean()
            value = f"{stat:.4g}"
        elif "most frequent" in choice:
            mode = df[subject].mode()
            value = str(mode.iloc[0]) if len(mode) else "n/a"
        else:
            value = "'Unknown'"
        extra = f" Added {subject}_missing (0/1)." if "indicator" in choice else ""
        return f"{n_missing:,} missing values filled with {value}.{extra}"
    if decision_type == "encoding" and subject in df:
        k = int(df[subject].nunique())
        effects = {"One-hot encoding": f"{subject} becomes {k - 1} indicator columns (drop_first).",
                   "Ordinal encoding": f"{subject} becomes one integer column with {k} levels.",
                   "Binary 0/1 mapping": f"{subject} becomes one 0/1 column.",
                   "Target encoding": f"{subject} becomes one numeric column (mean target per category).",
                   "Frequency encoding": f"{subject} becomes one column with each category's share.",
                   "Drop the column": f"{subject} removed; {cols - 1} columns remain."}
        return effects.get(choice, "")
    if decision_type == "scaling":
        target = current_target(decisions)
        nums = [c["name"] for c in profile["column_profiles"] if c["kind"] in ("numeric", "numeric_text")
                and c["name"] != target and c["name"] in df]
        if not nums:
            return "No numeric features to scale."
        spans = {n: float(_numeric(df, n).max() - _numeric(df, n).min()) for n in nums}
        lo, hi = min(spans, key=spans.get), max(spans, key=spans.get)
        if choice == "No scaling":
            return f"{len(nums)} numeric features keep their raw ranges, from {spans[lo]:.3g} ({lo}) to {spans[hi]:.3g} ({hi})."
        return (f"{len(nums)} numeric features scaled; before scaling, ranges went from {spans[lo]:.3g} "
                f"({lo}) to {spans[hi]:.3g} ({hi}). Fit the scaler on the training set only.")
    if decision_type == "model":
        target = current_target(decisions)
        if target and target in df and task_for(profile, target) == "classification":
            share = df[target].astype(str).value_counts(normalize=True).iloc[0]
            return (f"Baseline to beat: always predicting the most common class gives {share:.1%} accuracy. "
                    "Record your model's result under 'What happened after'.")
        if target and target in df:
            y = _numeric(df, target).dropna()
            mae = float((y - y.median()).abs().mean())
            return (f"Baseline to beat: predicting the median gives a mean absolute error of {mae:.4g}. "
                    "Record your model's result under 'What happened after'.")
        return "Choose a target first to see the baseline your model must beat."
    return ""


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------

def _is_ordinal(col: dict[str, Any]) -> bool:
    values = {str(v).strip().lower() for v, _ in col.get("top_values", [])}
    return len(values & ORDINAL_WORDS) >= 2


def assess(decision_type: str, subject: str, choice: str, profile: dict[str, Any],
           decisions: list[dict[str, Any]]) -> dict[str, str]:
    """{'verdict': appropriate|consider|risky, 'why': ...} for one choice, given the dataset."""
    c = _col(profile, subject) or {}

    def v(verdict: str, why: str) -> dict[str, str]:
        return {"verdict": verdict, "why": why}

    if decision_type == "target":
        t = _col(profile, choice) or {}
        if t.get("kind") == "identifier" or t.get("unique", 2) <= 1:
            return v(RISKY, f"{choice} is an identifier or constant, so there is nothing to learn.")
        cands = [x["column"] for x in profile.get("target_candidates", [])]
        if cands and choice == cands[0]:
            return v(APPROPRIATE, f"{choice} looks like the outcome this data was collected to explain.")
        return v(CONSIDER, f"{choice} is possible, but check it is an outcome, not an input or a column "
                           "that is only known after the fact (that would leak the answer).")
    if decision_type == "missing_values":
        pct, kind = c.get("missing_pct", 0), c.get("kind")
        skewed = abs((c.get("stats") or {}).get("skew") or 0) > 1 or bool(c.get("outliers"))
        if subject == current_target(decisions):
            return (v(APPROPRIATE, "rows without a label cannot be used for training.")
                    if choice == "Drop rows with missing values"
                    else v(RISKY, "filling the target invents labels; drop those rows instead."))
        if choice == "Drop rows with missing values":
            return (v(APPROPRIATE, f"only {pct}% of rows are affected.") if pct <= 5
                    else v(RISKY, f"{pct}% of rows would be lost; impute instead."))
        if choice == "Drop the column":
            return (v(APPROPRIATE, f"{pct}% missing is too sparse to impute reliably.") if pct >= 40
                    else v(CONSIDER, f"only {pct}% is missing, so imputing keeps useful information."))
        if choice == "Leave as is":
            return v(RISKY, "most models cannot handle missing values; you will need to impute later.")
        if choice in ("Fill with the median", "Fill with the mean") and kind not in ("numeric", "numeric_text"):
            return v(RISKY, f"{subject} is not numeric, so a {choice.split()[-1]} does not exist; use the most "
                            "frequent value or 'Unknown'.")
        if choice == "Fill with the mean" and skewed:
            return v(CONSIDER, f"{subject} is skewed or has outliers, so the median is more robust.")
        if choice in ("Fill with the median", "Fill with the mean"):
            return v(APPROPRIATE, f"{subject} is numeric; fit the {choice.split()[-1]} on the training set only.")
        if choice in ("Fill with 'Unknown'", "Fill with the most frequent value") and kind in ("categorical", "boolean"):
            note = " and keeps the fact that it was missing" if "Unknown" in choice else ""
            return v(APPROPRIATE, f"{subject} is categorical; this is a standard approach{note}.")
        if "indicator" in choice:
            return v(APPROPRIATE, "the indicator lets the model learn whether missingness itself matters.")
        return v(CONSIDER, "check the fill value matches the column type.")
    if decision_type == "duplicates":
        dup = profile.get("duplicate_rows", 0)
        if choice == "Keep duplicates":
            return (v(APPROPRIATE, "the profile found no duplicate rows.") if not dup else
                    v(CONSIDER, f"{dup} duplicates can appear in both train and test sets and inflate scores."))
        if choice == "Drop duplicates by ID column" and not _id_column(profile):
            return v(CONSIDER, "no identifier column was detected; drop exact duplicates instead.")
        return v(APPROPRIATE, "duplicates would otherwise leak between the training and test sets.")
    if decision_type == "encoding":
        k, kind = c.get("unique", 0), c.get("kind")
        if choice == "One-hot encoding":
            if kind == "boolean":
                return v(CONSIDER, f"{subject} has two values, so a single 0/1 column is simpler.")
            if k > 15:
                return v(CONSIDER, f"{subject} has {k} categories; one-hot would add {k - 1} sparse columns.")
            if _is_ordinal(c):
                return v(CONSIDER, f"{subject}'s categories have a natural order; ordinal encoding keeps it.")
            return v(APPROPRIATE, f"{subject} is nominal: its {k} categories have no natural order, and "
                                  "one-hot keeps them separate without implying a ranking.")
        if choice == "Ordinal encoding":
            return (v(APPROPRIATE, f"{subject}'s categories have a natural order.") if _is_ordinal(c) else
                    v(RISKY, f"{subject} looks nominal, so integers would invent an order and distances "
                             "between categories."))
        if choice == "Binary 0/1 mapping":
            return (v(APPROPRIATE, f"{subject} has exactly two values.") if kind == "boolean" else
                    v(RISKY, f"{subject} has more than two categories."))
        if choice == "Target encoding":
            return v(CONSIDER, "it is powerful for high-cardinality columns, but compute it on training folds "
                               "only or it leaks the target." if k > 15 else
                               f"with only {k} categories, one-hot is simpler and cannot leak the target.")
        if choice == "Frequency encoding":
            return v(CONSIDER, "it is useful when frequency matters, but different categories can share a value.")
        return v(CONSIDER, "dropping loses whatever signal the column carries; check its relationship "
                           "with the target first.")
    if decision_type == "scaling":
        model = latest(decisions).get(("model", ""))
        model_name = model["choice"] if model else ""
        has_outliers = any(x.get("outliers") for x in profile["column_profiles"])
        if choice == "No scaling":
            if model_name in DISTANCE_MODELS:
                return v(RISKY, f"{model_name} is sensitive to feature scale; scale the features.")
            if model_name in TREE_MODELS:
                return v(APPROPRIATE, f"{model_name} splits on thresholds, so scale does not matter.")
            return v(CONSIDER, "fine for tree models, but linear and distance-based models need scaling.")
        if model_name in TREE_MODELS:
            return v(CONSIDER, f"{model_name} does not need scaling; it is harmless but unnecessary.")
        if choice == "StandardScaler" and has_outliers:
            return v(CONSIDER, "outliers distort the mean and standard deviation; RobustScaler is safer here.")
        if choice == "MinMaxScaler" and has_outliers:
            return v(CONSIDER, "one extreme value sets the maximum and squeezes every other value into a "
                               "narrow range; RobustScaler is safer here.")
        if choice == "RobustScaler":
            return v(APPROPRIATE, "it uses the median and IQR, so outliers do not dominate.")
        if choice == "Log transform skewed columns":
            return v(APPROPRIATE, "it reduces right skew; add 1 first if a column contains zeros.")
        return v(APPROPRIATE, "it puts features on a comparable scale; fit it on the training set only.")
    task = task_for(profile, current_target(decisions))
    if task == "classification" and choice in ("Linear Regression", "Ridge Regression"):
        return v(RISKY, "the target is a class, so use a classifier such as Logistic Regression.")
    if task == "regression" and choice in ("Logistic Regression", "Support Vector Machine"):
        return v(RISKY, "the target is a number, so use a regression model.")
    if choice in ("Logistic Regression", "Linear Regression", "Decision Tree"):
        return v(APPROPRIATE, "it is a simple, interpretable first model that sets a clear baseline.")
    return v(APPROPRIATE, "it is a strong model; compare it with a simple baseline to see what it adds.")


# ---------------------------------------------------------------------------
# Reading the journal
# ---------------------------------------------------------------------------

def latest(decisions: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Latest decision per (type, subject); earlier ones count as revisions."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for d in sorted(decisions, key=lambda d: (d.get("created_at") or "", d.get("id") or 0)):
        out[(d["decision_type"], d.get("subject") or "")] = d
    return out


def revisions(decisions: list[dict[str, Any]], decision: dict[str, Any]) -> list[str]:
    """Earlier choices for the same (type, subject), oldest first."""
    key = (decision["decision_type"], decision.get("subject") or "")
    return [d["choice"] for d in decisions
            if (d["decision_type"], d.get("subject") or "") == key and d["id"] != decision["id"]
            and (d.get("created_at") or "") <= (decision.get("created_at") or "")]


_PHRASES: dict[str, Callable[[dict[str, Any]], str]] = {
    "target": lambda d: f"use `{d['choice']}` as the target",
    "missing_values": lambda d: f"handle missing values in `{d['subject']}` this way: {d['choice'].lower()}",
    "duplicates": lambda d: d["choice"][0].lower() + d["choice"][1:],
    "encoding": lambda d: f"use {d['choice']} on `{d['subject']}`",
    "scaling": lambda d: ("not scale the numeric features" if d["choice"] == "No scaling"
                          else f"scale the numeric features with {d['choice']}"),
    "model": lambda d: f"start with {d['choice']}",
}
_VERDICT_SENTENCE = {APPROPRIATE: "That choice was appropriate because {why}",
                     CONSIDER: "That choice is worth revisiting: {why}",
                     RISKY: "That choice may cause problems: {why}"}


def recap_sentence(decision: dict[str, Any]) -> str:
    """'Earlier you decided to use One-hot encoding on `water_source`. That choice was appropriate because...'"""
    a = (decision.get("details") or {}).get("assessment") or {}
    text = f"Earlier you decided to {_PHRASES[decision['decision_type']](decision)}."
    if a:
        why = a["why"].rstrip(".")
        text += " " + _VERDICT_SENTENCE[a["verdict"]].format(why=why) + "."
    return text


def journal_context(decisions: list[dict[str, Any]], max_items: int = 20,
                    profile: dict[str, Any] | None = None) -> str:
    """The journal block for the AI mentor's system prompt (with reasoning scores when a profile is given)."""
    from services import reflection_scoring as rs

    if not decisions:
        return ("\nDECISION JOURNAL: empty. When the learner makes a major choice (target, missing values, "
                "duplicates, encoding, scaling, model), ask them to record it with their reason in the "
                "Decision Journal on the Dataset Workspace.\n")
    lines = ["\nDECISION JOURNAL (the learner's own choices on this dataset, oldest first)"]
    for d in list(latest(decisions).values())[-max_items:]:
        details = d.get("details") or {}
        a = details.get("assessment") or {}
        prev = revisions(decisions, d)
        subject = f" on {d['subject']}" if d.get("subject") else ""
        score = rs.score_reason(d["reason"], d["decision_type"], d["choice"], profile, subject=d.get("subject") or "")
        lines.append(
            f"- {DECISION_TYPES[d['decision_type']].label}{subject}: {d['choice']}. "
            f"Why: {d['reason'].rstrip('.')}. Measured: {(details.get('measured') or 'n/a').rstrip('.')}. "
            f"Learner's note on what happened: {(d.get('outcome') or 'not recorded yet').rstrip('.')}. "
            f"Assessment: {VERDICT_LABEL.get(a.get('verdict'), 'n/a')} ({a.get('why', '').rstrip('.')})"
            + (f". Revised from: {', '.join(prev)}" if prev else "")
            + f". Reasoning score: {score['score']}/100 ({score['level']}; weakest: "
              f"{rs.REASON_CRITERIA[score['weakest']].lower()})")
    lines.append(
        "JOURNAL RULES: Refer back to these decisions by name when relevant, e.g. 'Earlier you decided to use "
        "One-Hot Encoding on water_source. That choice was appropriate because the variable is nominal.' "
        "Confirm appropriate choices with the reason. For choices worth revisiting or risky ones, ask a "
        "question that leads the learner to see the issue rather than correcting them outright. If a "
        "'what happened' note is missing, ask what they observed. When a reasoning score is below 55, coach "
        "its weakest part with one question (evidence: ask for a fact from their data; alternatives: ask what "
        "else they considered; consequence: ask what they expect to change and how they will check).\n")
    return "\n".join(lines)


def make_details(decision_type: str, subject: str, choice: str, df: pd.DataFrame | None,
                 profile: dict[str, Any], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """details jsonb for a new entry: measured outcome, assessment and the previous choice."""
    prev = latest(decisions).get((decision_type, subject or ""))
    return {"measured": measure(decision_type, subject, choice, df, profile, decisions),
            "assessment": assess(decision_type, subject, choice, profile, decisions),
            "previous_choice": prev["choice"] if prev else None,
            "dataset": profile["name"], "load": dp.load_code(profile["name"])}

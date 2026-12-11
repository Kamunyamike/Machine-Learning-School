"""Project Coach: predict first, then compare with the mentor and the data.

At each stage of the Dataset Workspace the learner answers a challenge BEFORE seeing any
recommendation: which option they would choose, what they expect to happen (a number or a
category) and why. compare() then puts their prediction next to the mentor's choice and the
actual result measured on their data. Learning happens through the comparison.

Everything is computed locally from the dataset and the Decision Journal rules
(services/decision_journal.py); no AI call is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from services import decision_journal as dj
from services import portfolio_analysis as pa
from services import project_roadmap as pr
from services import reflection_scoring as rs

STAGES = ("understanding", "cleaning", "eda", "features", "modeling", "evaluation")
STRENGTHS = ("Weak", "Moderate", "Strong")
TASKS = ("Classification (predict a category)", "Regression (predict a number)")
EVAL_OPTIONS = ("Clearly better than the baseline", "About the same as the baseline", "Worse than the baseline")
SPOT_ON, CLOSE, OFF = "spot on", "close", "off"


@dataclass(frozen=True)
class Challenge:
    """One predict-then-compare exercise."""

    key: str
    stage: str
    title: str
    decision_type: str | None      # recorded in the Decision Journal after comparing, when set
    has_subject: bool = False


CHALLENGES = [
    Challenge("target", "understanding", "What will you predict?", "target"),
    Challenge("duplicates", "cleaning", "Duplicate rows", "duplicates"),
    Challenge("missing_values", "cleaning", "Missing values", "missing_values", has_subject=True),
    Challenge("eda_groups", "eda", "Which group stands out?", None, has_subject=True),
    Challenge("eda_driver", "eda", "Which numeric feature matters most?", None),
    Challenge("encoding", "features", "Encoding a categorical column", "encoding", has_subject=True),
    Challenge("scaling", "features", "Feature scales", "scaling"),
    Challenge("model", "modeling", "Model and baseline", "model"),
    Challenge("evaluation", "evaluation", "Will your model beat the baseline?", None),
]
BY_KEY = {c.key: c for c in CHALLENGES}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def _col(profile: dict[str, Any], name: str) -> dict[str, Any]:
    return next((c for c in profile["column_profiles"] if c["name"] == name), {})


def _target(profile: dict[str, Any], decisions: list[dict[str, Any]]) -> tuple[str | None, str]:
    target = dj.current_target(decisions)
    return target, dj.task_for(profile, target)


def subjects(key: str, profile: dict[str, Any], decisions: list[dict[str, Any]]) -> list[str]:
    """Columns a challenge can be about (the most useful first); [''] when not column-specific."""
    target, _ = _target(profile, decisions)
    if key == "missing_values":
        cols = [c for c in profile["column_profiles"] if c["missing"] and c["name"] != target]
        return [c["name"] for c in sorted(cols, key=lambda c: -c["missing_pct"])]
    if key == "encoding":
        return dj.subjects("encoding", profile, decisions)
    if key == "eda_groups":
        first = pr.eda_column(profile, target)
        others = [c["name"] for c in profile["column_profiles"] if c["kind"] in ("categorical", "boolean")
                  and c["name"] not in (target, first) and 2 <= c["unique"] <= 12]
        return ([first] if first else []) + others
    return [""]


def _group_values(df: pd.DataFrame, subject: str, target: str, task: str) -> pd.Series:
    """Rate of the positive class (in %) or mean of the target, per group of ``subject``."""
    if task == "classification":
        y = df[target].astype(str)
        positive = y.value_counts().index[-1]
        values = (y == positive).astype(float) * 100
    else:
        values = _num(df[target])
    groups = df[subject].astype(str).str.strip()
    stats = values.groupby(groups.where(df[subject].notna())).agg(["mean", "count"])
    return stats[stats["count"] >= 5]["mean"].sort_values(ascending=False)


def _strengths(df: pd.DataFrame, profile: dict[str, Any], target: str, task: str) -> dict[str, float]:
    cols = [c["name"] for c in profile["column_profiles"]
            if c["kind"] in ("numeric", "numeric_text") and c["name"] != target and c["unique"] > 2]
    out = {}
    if task == "classification":
        y = df[target].astype(str)
        positive = y.value_counts().index[-1]
        for c in cols:
            x = _num(df[c])
            a, b, sd = x[y == positive].dropna(), x[y != positive].dropna(), x.std()
            if len(a) >= 5 and len(b) >= 5 and sd and not np.isnan(sd):
                out[c] = abs(float(a.median() - b.median()) / sd)
    else:
        y = _num(df[target])
        for c in cols:
            r = _num(df[c]).corr(y)
            if not np.isnan(r):
                out[c] = abs(float(r))
    return out


def _strength_label(value: float, task: str) -> str:
    weak, strong = (0.2, 0.5) if task == "classification" else (0.1, 0.3)
    return STRENGTHS[0] if value < weak else (STRENGTHS[1] if value < strong else STRENGTHS[2])


def _spans(df: pd.DataFrame, profile: dict[str, Any], target: str | None) -> dict[str, float]:
    return {c["name"]: float(_num(df[c["name"]]).max() - _num(df[c["name"]]).min())
            for c in profile["column_profiles"]
            if c["kind"] in ("numeric", "numeric_text") and c["name"] != target and c["name"] in df}


def spec(key: str, subject: str, profile: dict[str, Any], decisions: list[dict[str, Any]],
         df: pd.DataFrame | None) -> dict[str, Any]:
    """The question, options and expectation prompt for a challenge, or {'locked': reason}."""
    ch = BY_KEY[key]
    target, task = _target(profile, decisions)
    needs_target = key in ("eda_groups", "eda_driver", "model", "evaluation")
    if needs_target and not target:
        return {"locked": "Choose your target in Dataset Understanding first."}
    if key not in ("target", "evaluation") and df is None:
        return {"locked": "This needs the data file: open the dataset from this session's upload."}
    if ch.decision_type:
        options = dj.options(ch.decision_type, profile, subject, decisions)
        question = dj.DECISION_TYPES[ch.decision_type].question
    else:
        options, question = [], ""
    pct = task == "classification"
    if key == "target":
        return {"question": question, "options": options, "expect": "What kind of problem will it be?",
                "expect_kind": "choice", "expect_options": list(TASKS)}
    if key == "duplicates":
        return {"question": question, "options": options, "expect": "How many rows will your choice remove?",
                "expect_kind": "number", "unit": "rows"}
    if key == "missing_values":
        return {"question": question, "options": options,
                "expect": f"How many rows have a missing value in {subject}?", "expect_kind": "number",
                "unit": "rows"}
    if key == "eda_groups":
        groups = list(_group_values(df, subject, target, task).index)
        if len(groups) < 2:
            return {"locked": f"{subject} has too few groups with enough rows to compare."}
        phrase = pr.outcome_phrase(target, task)
        return {"question": f"Which {subject} group will have {phrase}?", "options": sorted(groups),
                "expect": f"What will that group's {'rate (%)' if pct else 'average'} be?",
                "expect_kind": "number", "unit": "%" if pct else ""}
    if key == "eda_driver":
        options = sorted(_strengths(df, profile, target, task))
        if not options:
            return {"locked": "There are no numeric features to compare with the target."}
        return {"question": f"Which numeric feature will be most related to `{target}`?", "options": options,
                "expect": "How strong will that relationship be?", "expect_kind": "choice",
                "expect_options": list(STRENGTHS)}
    if key == "encoding":
        return {"question": question, "options": options, "expect": f"How many columns will {subject} become?",
                "expect_kind": "number", "unit": "columns"}
    if key == "scaling":
        spans = _spans(df, profile, target)
        if not spans:
            return {"locked": "There are no numeric features to scale."}
        return {"question": question, "options": options, "expect": "Which feature has the largest range?",
                "expect_kind": "choice", "expect_options": sorted(spans)}
    if key == "model":
        return {"question": question, "options": options,
                "expect": ("What accuracy would always predicting the most common class give?" if pct
                           else "What mean absolute error would always predicting the median give?"),
                "expect_kind": "number", "unit": "%" if pct else ""}
    return {"question": "How will your model compare with the baseline?", "options": list(EVAL_OPTIONS),
            "expect": ("What accuracy will your model reach?" if pct else "What R2 will your model reach (0 to 1)?"),
            "expect_kind": "number", "unit": "%" if pct else "",
            "note": "Checked when you build your portfolio project, which runs your notebook."}


def _closeness(predicted: float, actual: float, unit: str) -> str:
    gap = abs(predicted - actual)
    if unit == "%":
        return SPOT_ON if gap <= 3 else (CLOSE if gap <= 10 else OFF)
    scale = max(abs(actual), 1.0 if unit in ("rows", "columns") else 1e-9)
    return SPOT_ON if gap / scale <= 0.1 else (CLOSE if gap / scale <= 0.3 else OFF)


def _fmt(v: float, unit: str) -> str:
    if unit == "%":
        return f"{v:.1f}%"
    if unit in ("rows", "columns"):
        return f"{v:,.0f} {unit if round(v) != 1 else unit[:-1]}"
    return pa.fmt_number(v)


def _mentor_choice(ch: Challenge, subject: str, options: list[str], profile: dict[str, Any],
                   decisions: list[dict[str, Any]]) -> tuple[str, str]:
    if ch.key == "target":
        cands = [t["column"] for t in profile.get("target_candidates", [])]
        best = cands[0] if cands else options[0]
        return best, dj.assess("target", "", best, profile, decisions)["why"]
    for option in options:
        a = dj.assess(ch.decision_type, subject, option, profile, decisions)
        if a["verdict"] == dj.APPROPRIATE:
            return option, a["why"]
    a = dj.assess(ch.decision_type, subject, options[0], profile, decisions)
    return options[0], a["why"]


def _actual(key: str, subject: str, choice: str, profile: dict[str, Any], decisions: list[dict[str, Any]],
            df: pd.DataFrame | None) -> tuple[Any, str]:
    """(actual value of the expectation for the learner's choice, one-line explanation)."""
    target, task = _target(profile, decisions)
    if key == "target":
        t = dj.task_for(profile, choice)
        return TASKS[0] if t == "classification" else TASKS[1], (
            f"{choice} has {_col(profile, choice).get('unique', '?')} distinct values, so it is a {t} problem.")
    if key == "duplicates":
        if choice == "Drop exact duplicates":
            n = int(df.duplicated().sum())
        elif choice == "Drop duplicates by ID column" and dj._id_column(profile):
            n = int(df.duplicated(subset=[dj._id_column(profile)]).sum())
        else:
            n = 0
        return float(n), dj.measure("duplicates", "", choice, df, profile, decisions)
    if key == "missing_values":
        n = int(df[subject].isna().sum())
        return float(n), f"{n:,} of {len(df):,} rows ({n / len(df):.1%}) are missing {subject}."
    if key == "eda_groups":
        values = _group_values(df, subject, target, task)
        unit = "%" if task == "classification" else ""
        overall = (df[target].astype(str) == df[target].astype(str).value_counts().index[-1]).mean() * 100 \
            if task == "classification" else float(_num(df[target]).mean())
        return float(values.get(choice, np.nan)), (
            f"{values.index[0]} is highest ({_fmt(values.iloc[0], unit)}) and {values.index[-1]} lowest "
            f"({_fmt(values.iloc[-1], unit)}), against {_fmt(overall, unit)} overall. {choice}: "
            f"{_fmt(values.get(choice, np.nan), unit)}.")
    if key == "eda_driver":
        strengths = _strengths(df, profile, target, task)
        best = max(strengths, key=strengths.get)
        measure = "effect size" if task == "classification" else "correlation (absolute)"
        return _strength_label(strengths.get(choice, 0.0), task), (
            f"{choice}: {measure} {strengths.get(choice, 0.0):.2f} ({_strength_label(strengths.get(choice, 0.0), task).lower()}). "
            f"Strongest: {best} ({strengths[best]:.2f}).")
    if key == "encoding":
        k = int(df[subject].nunique())
        n = {"One-hot encoding": k - 1, "Drop the column": 0}.get(choice, 1)
        return float(n), dj.measure("encoding", subject, choice, df, profile, decisions)
    if key == "scaling":
        spans = _spans(df, profile, target)
        best = max(spans, key=spans.get)
        return best, f"{best} spans {spans[best]:,.3g}; the smallest range is {min(spans.values()):,.3g}."
    if key == "model":
        if task == "classification":
            share = float(df[target].astype(str).value_counts(normalize=True).iloc[0]) * 100
            return share, f"Always predicting the most common class gives {share:.1f}% accuracy."
        y = _num(df[target]).dropna()
        mae = float((y - y.median()).abs().mean())
        return mae, f"Always predicting the median gives a mean absolute error of {mae:,.4g}."
    return None, "Checked when you build your portfolio project."


def compare(key: str, subject: str, choice: str, expectation: Any, reason: str, profile: dict[str, Any],
            decisions: list[dict[str, Any]], df: pd.DataFrame | None) -> dict[str, Any]:
    """Learner's prediction vs the mentor's choice and the actual result on the data."""
    ch = BY_KEY[key]
    s = spec(key, subject, profile, decisions, df)
    options = s.get("options", [])
    actual, actual_text = _actual(key, subject, choice, profile, decisions, df)
    if ch.decision_type:
        mentor, mentor_why = _mentor_choice(ch, subject, options, profile, decisions)
        yours = dj.assess(ch.decision_type, subject, choice, profile, decisions)
        your_verdict, your_why = yours["verdict"], yours["why"]
    elif key == "eda_groups":
        mentor = str(_group_values(df, subject, *_target(profile, decisions)).index[0])
        mentor_why, your_verdict, your_why = "this is what the data shows.", None, ""
    elif key == "eda_driver":
        target, task = _target(profile, decisions)
        strengths = _strengths(df, profile, target, task)
        mentor = max(strengths, key=strengths.get)
        mentor_why, your_verdict, your_why = "it has the largest difference between outcome groups.", None, ""
    else:
        mentor, mentor_why, your_verdict, your_why = "", "", None, ""
    unit = s.get("unit", "")
    if actual is None:
        closeness = None
    elif s.get("expect_kind") == "number":
        closeness = (_closeness(float(expectation), float(actual), unit)
                     if expectation is not None and not np.isnan(float(actual)) else None)
    else:
        closeness = SPOT_ON if str(expectation) == str(actual) else OFF
    matched = (choice == mentor) if mentor else None
    score = rs.score_reason(reason, ch.decision_type, choice, profile, options, subject)
    if matched and closeness in (SPOT_ON, CLOSE):
        takeaway = "Your choice matches the mentor's and your expectation matched the data. Well reasoned."
    elif matched:
        takeaway = ("You chose what the mentor would, but the data surprised you. Look at the actual result: "
                    "what did you miss when you made your estimate?")
    elif mentor:
        takeaway = (f"You chose {choice}; the mentor would choose {mentor}. Compare the two reasons below. "
                    "What would have to be true about your data for your choice to be the better one?")
    else:
        takeaway = "Prediction saved. You will see how it compares when your notebook runs."
    expected_text = (_fmt(float(expectation), unit) if s.get("expect_kind") == "number" and expectation is not None
                     else str(expectation or ""))
    actual_value = _fmt(float(actual), unit) if isinstance(actual, float) else (str(actual) if actual else "")
    return {"challenge": key, "stage": ch.stage, "subject": subject, "choice": choice, "mentor": mentor,
            "mentor_why": mentor_why, "your_verdict": your_verdict, "your_why": your_why,
            "expected": expected_text, "actual": actual_value, "actual_text": actual_text,
            "closeness": closeness, "matched": matched, "reason_score": score, "takeaway": takeaway}


def record_fields(result: dict[str, Any], reason: str) -> dict[str, Any]:
    """The stage_predictions row for a comparison result."""
    return {"stage": result["stage"], "challenge": result["challenge"], "subject": result["subject"],
            "predicted_choice": result["choice"], "expectation": result["expected"], "reason": reason,
            "mentor_choice": result["mentor"], "actual": result["actual"], "matched": result["matched"],
            "details": {"closeness": result["closeness"], "actual_text": result["actual_text"],
                        "mentor_why": result["mentor_why"], "your_verdict": result["your_verdict"],
                        "your_why": result["your_why"], "reason_score": result["reason_score"]["score"],
                        "takeaway": result["takeaway"]}}


def evaluation_result(prediction: dict[str, Any], metrics: dict[str, float], task: str) -> tuple[str, bool, dict]:
    """Check an evaluation prediction against the metrics of the executed notebook."""
    if task == "classification":
        model, base = metrics["accuracy"] * 100, metrics["baseline_accuracy"] * 100
        gap = model - base
        verdict = EVAL_OPTIONS[0] if gap > 2 else (EVAL_OPTIONS[1] if gap >= -2 else EVAL_OPTIONS[2])
        actual_text = (f"Accuracy {model:.1f}% against a baseline of {base:.1f}%; balanced accuracy "
                       f"{metrics.get('balanced_accuracy', 0) * 100:.1f}%.")
        value, unit = model, "%"
    else:
        model, base = metrics["mae"], metrics["baseline_mae"]
        verdict = EVAL_OPTIONS[0] if model < 0.95 * base else (EVAL_OPTIONS[1] if model <= 1.05 * base else EVAL_OPTIONS[2])
        actual_text = f"MAE {model:,.4g} against a baseline of {base:,.4g}; R2 {metrics.get('r2', 0):.2f}."
        value, unit = metrics.get("r2", 0.0), ""
    expected = prediction.get("expectation") or ""
    try:
        closeness = _closeness(float(expected.rstrip("%")), value, unit)
    except ValueError:
        closeness = None
    matched = prediction.get("predicted_choice") == verdict
    perfect = (metrics.get("accuracy", 0) >= 0.99 if task == "classification" else metrics.get("r2", 0) >= 0.99)
    if perfect:
        takeaway = ("A near-perfect score on real data is a warning sign, not a success: a column probably leaks the "
                    "answer (for example the outcome recorded twice). Check the findings for a leakage warning, drop "
                    "that column, and run the notebook again before you publish.")
    elif matched and closeness in (SPOT_ON, CLOSE):
        takeaway = "Your prediction matched what the notebook measured. You read this dataset well."
    elif verdict == EVAL_OPTIONS[1] and task == "classification":
        takeaway = ("The model is no better than always predicting the most common class. Look at balanced "
                    "accuracy and recall: with an imbalanced target, accuracy hides a model that misses the cases "
                    "that matter. What would you change next?")
    else:
        takeaway = ("The result differed from your prediction. What did you expect the model to pick up that it "
                    "did not, or the other way round?")
    details = {**(prediction.get("details") or {}), "closeness": closeness, "actual_text": actual_text,
               "mentor_why": "measured by running your notebook.", "takeaway": takeaway}
    return verdict, matched, details


def summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """How often the learner's predictions agreed with the mentor and with the data."""
    judged = [p for p in predictions if p.get("matched") is not None]
    close = [p for p in predictions if (p.get("details") or {}).get("closeness") in (SPOT_ON, CLOSE)]
    measured = [p for p in predictions if (p.get("details") or {}).get("closeness")]
    by_stage = {s: sum(1 for p in predictions if p["stage"] == s) for s in STAGES}
    return {"count": len(predictions),
            "agreement": round(100 * sum(bool(p["matched"]) for p in judged) / len(judged)) if judged else None,
            "accuracy": round(100 * len(close) / len(measured)) if measured else None,
            "by_stage": by_stage}


def latest(predictions: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Latest prediction per (challenge, subject)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for p in sorted(predictions, key=lambda p: (p.get("created_at") or "", p.get("id") or 0)):
        out[(p["challenge"], p.get("subject") or "")] = p
    return out

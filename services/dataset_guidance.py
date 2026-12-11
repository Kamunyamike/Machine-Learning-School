"""Local analysis engine: plain-language column explanations and a cleaning plan.

Deterministic, computed from the dataset profile (services/dataset_profiler.py)
only, so the Dataset Workspace and the fallback mentor keep teaching even
when the AI provider is unavailable.
"""

from __future__ import annotations

import re
from typing import Any

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
NON_NEGATIVE_HINTS = ("age", "size", "count", "days", "income", "price", "amount", "liters", "litres",
                      "minutes", "hours", "distance", "yield", "weight", "height", "visits", "kes",
                      "number", "score", "children", "members")


def _target_names(profile: dict[str, Any]) -> list[str]:
    return [t["column"] for t in profile.get("target_candidates", [])]


def column_explanation(col: dict[str, Any], profile: dict[str, Any]) -> str:
    """What a column is, what to watch for, and what to do with it in a model."""
    kind, name = col["kind"], col["name"]
    parts: list[str] = []
    if kind == "identifier":
        parts.append(f"Identifier ({col['unique']:,} distinct values). Use it to join tables or find "
                     "duplicates, but exclude it from model features: it carries no general pattern.")
    elif kind == "numeric":
        st = col.get("stats") or {}
        parts.append(f"Numeric: median {st.get('median')}, range {st.get('min')} to {st.get('max')}.")
        skew = st.get("skew") or 0
        if abs(skew) > 1:
            parts.append(f"{'Right' if skew > 0 else 'Left'}-skewed (skew {skew}): use the median rather "
                         "than the mean, and consider a log transform for linear models.")
        if col.get("outliers"):
            parts.append(f"{col['outliers']} values fall outside the 1.5 x IQR range.")
        if col["unique"] <= 10:
            parts.append("Few distinct values: it may be a count or a coded category.")
    elif kind == "numeric_text":
        parts.append("Numbers stored as text (for example with thousands separators). Convert with "
                     "pd.to_numeric after removing commas before any calculation.")
    elif kind == "categorical":
        top = col.get("top_values") or []
        common = f", most common '{top[0][0]}' ({top[0][1]:,})" if top else ""
        parts.append(f"Categorical with {col['unique']} categor{'y' if col['unique'] == 1 else 'ies'}{common}.")
        parts.append("Low cardinality: a good candidate for one-hot encoding." if col["unique"] <= 15 else
                     "High cardinality: group rare categories or use target encoding instead of one-hot.")
        if col.get("inconsistent_labels"):
            parts.append("Some labels differ only by case or spaces: standardise them first.")
    elif kind == "boolean":
        values = " / ".join(v for v, _ in (col.get("top_values") or [])[:2])
        parts.append(f"Two values ({values}). Map to 0/1 before modelling.")
    elif kind == "datetime":
        parts.append("Dates. Parse with pd.to_datetime, then derive features such as year, month or "
                     "day of week; never feed raw dates to a model.")
    else:
        parts.append("Free text. Needs text processing (for example TF-IDF) before modelling, or drop it "
                     "for a first model.")
    if col["missing"]:
        parts.append(f"{col['missing_pct']}% missing.")
    if col["unique"] <= 1:
        parts.append("Constant: it has a single value and can be dropped.")
    if name in _target_names(profile):
        task = next(t["task"] for t in profile["target_candidates"] if t["column"] == name)
        parts.append(f"Likely target ({task}).")
    return " ".join(parts)


def _code_name(name: str) -> str:
    return name.replace("'", "\\'")


def cleaning_suggestions(profile: dict[str, Any]) -> list[dict[str, str]]:
    """Prioritised cleaning actions, each with the column, issue, action and pandas code."""
    out: list[dict[str, str]] = []
    targets = _target_names(profile)
    rows = profile["rows"]

    def add(priority: str, column: str, issue: str, action: str, code: str) -> None:
        out.append({"priority": priority, "column": column, "issue": issue, "action": action, "code": code})

    if profile["duplicate_rows"]:
        ids = [c["name"] for c in profile["column_profiles"] if c["kind"] == "identifier"]
        subset = f"subset=['{_code_name(ids[0])}']" if ids else ""
        add("High", "(all rows)", f"{profile['duplicate_rows']:,} duplicate rows",
            "Inspect a few duplicates, then drop them so they don't leak between train and test sets.",
            f"df = df.drop_duplicates({subset})")
    for c in profile["column_profiles"]:
        n, q = c["name"], _code_name(c["name"])
        if c["kind"] == "numeric_text":
            add("High", n, "numbers stored as text", "Remove separators and convert to numbers.",
                f"df['{q}'] = pd.to_numeric(df['{q}'].astype(str).str.replace(',', ''), errors='coerce')")
        if c["kind"] == "datetime" and not c["dtype"].startswith("datetime"):
            add("Medium", n, "dates stored as text", "Parse to datetime.",
                f"df['{q}'] = pd.to_datetime(df['{q}'], errors='coerce')")
        if c.get("inconsistent_labels"):
            add("High", n, "inconsistent category labels", "Strip spaces and standardise the case.",
                f"df['{q}'] = df['{q}'].str.strip().str.title()")
        st = c.get("stats") or {}
        lname = n.lower()
        if (c["kind"] in ("numeric", "numeric_text") and st.get("min") is not None and st["min"] < 0
                and (st.get("median") or 0) > 0 and any(h in lname for h in NON_NEGATIVE_HINTS)):
            add("Medium", n, f"negative values (min {st['min']})", "This quantity cannot be negative: "
                "treat negatives as data-entry errors and set them to missing.",
                f"df.loc[df['{q}'] < 0, '{q}'] = np.nan")
        if c["missing"]:
            pct = c["missing_pct"]
            if n in targets:
                add("High", n, f"{pct}% missing in the target", "Drop these rows: a model cannot learn "
                    "from rows without a label.", f"df = df.dropna(subset=['{q}'])")
            elif pct >= 40:
                add("Medium", n, f"{pct}% missing", "Too sparse to impute reliably: consider dropping the "
                    "column, or keep a missing indicator.", f"df['{q}_missing'] = df['{q}'].isna().astype(int)")
            elif c["kind"] in ("numeric", "numeric_text"):
                skewed = abs((c.get("stats") or {}).get("skew") or 0) > 1
                stat = "median" if skewed or c.get("outliers") else "mean"
                add("Medium", n, f"{pct}% missing", f"Impute with the {stat} (fit it on the training set "
                    "only) and consider a missing indicator.",
                    f"df['{q}'] = df['{q}'].fillna(df['{q}'].{stat}())")
            elif c["kind"] in ("categorical", "boolean"):
                add("Medium", n, f"{pct}% missing", "Fill with an explicit 'Unknown' category, which "
                    "keeps the information that it was missing.", f"df['{q}'] = df['{q}'].fillna('Unknown')")
        if c.get("outliers") and c["outliers"] >= max(3, 0.01 * rows):
            add("Low", n, f"{c['outliers']} outliers (IQR rule)", "Check whether they are errors or real "
                "extremes; cap them (winsorise) rather than deleting rows.",
                f"low, high = df['{q}'].quantile([0.01, 0.99])\ndf['{q}'] = df['{q}'].clip(low, high)")
        if c["unique"] <= 1:
            add("Low", n, "constant column", "Drop it: it cannot help a model.",
                f"df = df.drop(columns=['{q}'])")
        if c["kind"] == "identifier":
            add("Low", n, "identifier", "Keep it for joins and de-duplication but exclude it from features.",
                f"features = df.drop(columns=['{q}'])")
    out.sort(key=lambda s: PRIORITY_ORDER[s["priority"]])
    return out


def columns_mentioned(question: str, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Column profiles whose names appear in the learner's question."""
    text = question.lower()
    return [c for c in profile["column_profiles"]
            if re.search(rf"(?<![\w]){re.escape(c['name'].lower())}(?![\w])", text)]

"""Analysis for the portfolio project: data dictionary, cleaning log, EDA findings.

Everything is computed from the learner's own data and Decision Journal, so
the portfolio states real facts ("Households using River have the highest
rate of diarrhoea: 31% against 14% overall"), not generic text.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from services import dataset_guidance as guide
from services import decision_journal as dj

CLEANING_TYPES = ("duplicates", "missing_values")
MAX_DRIVERS = 4
MIN_EFFECT = 0.2        # numeric drivers: standardised median gap or |correlation|
MIN_RATE_GAP = 0.03     # categorical groups: 3 percentage points (classification)
MIN_MEAN_GAP = 0.05     # categorical groups: 5% of the overall mean (regression)


def fmt_number(v: float) -> str:
    """Readable number: 1,470 / 13.1 / 0.042."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.3g}"


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


def data_dictionary(profile: dict[str, Any]) -> list[dict[str, str]]:
    """One row per column: name, kind, type, missing, unique, short description."""
    rows = []
    for c in profile["column_profiles"]:
        first = guide.column_explanation(c, profile).split(". ")[0].rstrip(".") + "."
        rows.append({"Column": c["name"], "Kind": c["kind"], "Type": c["dtype"],
                     "Missing": f"{c['missing_pct']}%", "Unique": f"{c['unique']:,}", "Description": first})
    return rows


def cleaning_log(profile: dict[str, Any], decisions: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Cleaning decisions taken (with their measured effect) and high/medium issues not yet addressed."""
    current = dj.latest(decisions)
    done = [d for (t, _), d in current.items() if t in CLEANING_TYPES]
    covered = {(d["decision_type"], d.get("subject") or "") for d in done}
    if dj.current_target(decisions):
        covered.add(("target", ""))
    open_items = []
    for s in guide.cleaning_suggestions(profile):
        if s["priority"] == "Low":
            continue
        kind = "duplicates" if s["column"] == "(all rows)" else "missing_values"
        is_missing = "missing" in s["issue"]
        if (kind == "duplicates" and ("duplicates", "") in covered) or \
                (is_missing and ("missing_values", s["column"]) in covered):
            continue
        open_items.append({"Column": s["column"], "Issue": s["issue"], "Suggested action": s["action"]})
    steps = [{"Step": dj.DECISION_TYPES[d["decision_type"]].label + (f" ({d['subject']})" if d.get("subject") else ""),
              "Choice": d["choice"], "Why": d["reason"], "Effect": (d.get("details") or {}).get("measured", "")}
             for d in sorted(done, key=lambda d: d.get("created_at") or "")]
    return {"steps": steps, "open": open_items}


def _positive_class(y: pd.Series) -> Any:
    counts = y.value_counts()
    return counts.index[-1] if len(counts) else None


def target_summary(df: pd.DataFrame, target: str, task: str) -> dict[str, Any]:
    """Class balance (classification) or distribution (regression) of the target."""
    if task == "classification":
        shares = df[target].astype(str).value_counts(normalize=True)
        return {"task": task, "shares": {k: round(float(v), 4) for k, v in shares.items()},
                "majority": float(shares.iloc[0]) if len(shares) else 0.0, "classes": int(len(shares))}
    y = _num(df[target]).dropna()
    return {"task": task, "median": float(y.median()), "mean": float(y.mean()), "min": float(y.min()),
            "max": float(y.max()), "skew": float(y.skew()) if len(y) > 2 else 0.0}


def numeric_drivers(df: pd.DataFrame, profile: dict[str, Any], target: str, task: str) -> list[dict[str, Any]]:
    """Numeric features most associated with the target (effect size or correlation)."""
    cols = [c["name"] for c in profile["column_profiles"]  # columns dropped during cleaning are skipped
            if c["kind"] in ("numeric", "numeric_text") and c["name"] != target and c["unique"] > 2 and c["name"] in df]
    out = []
    if task == "classification":
        y = df[target].astype(str)
        pos = _positive_class(y)
        for c in cols:
            x = _num(df[c])
            a, b = x[y == pos].dropna(), x[y != pos].dropna()
            if len(a) < 5 or len(b) < 5 or x.std() == 0 or np.isnan(x.std()):
                continue
            effect = (a.median() - b.median()) / (x.std() or 1)
            out.append({"column": c, "strength": abs(float(effect)), "positive": str(pos),
                        "median_pos": float(a.median()), "median_rest": float(b.median())})
    else:
        y = _num(df[target])
        for c in cols:
            r = _num(df[c]).corr(y)
            if not np.isnan(r):
                out.append({"column": c, "strength": abs(float(r)), "corr": float(r)})
    return sorted((d for d in out if d["strength"] >= MIN_EFFECT), key=lambda d: -d["strength"])[:MAX_DRIVERS]


def category_rates(df: pd.DataFrame, profile: dict[str, Any], target: str, task: str) -> list[dict[str, Any]]:
    """Categorical features whose groups differ most in the target (rate or mean per group)."""
    cols = [c["name"] for c in profile["column_profiles"]  # columns dropped during cleaning are skipped
            if c["kind"] in ("categorical", "boolean") and c["name"] != target and 2 <= c["unique"] <= 15
            and c["name"] in df]
    leaked = set(leaks(df, profile, target, task))  # a column that is the outcome itself is not a finding
    cols = [c for c in cols if c not in leaked]
    if task == "classification":
        y = df[target].astype(str)
        pos = _positive_class(y)
        values = (y == pos).astype(float)
        label = f"share with {target} = {pos}"
    else:
        values, pos, label = _num(df[target]), None, f"mean {target}"
    overall = float(values.mean())
    out = []
    for c in cols:
        grp = values.groupby(df[c].astype(str).str.strip()).agg(["mean", "count"])
        grp = grp[grp["count"] >= 10]
        if len(grp) < 2:
            continue
        top, low = grp["mean"].idxmax(), grp["mean"].idxmin()
        out.append({"column": c, "spread": float(grp["mean"].max() - grp["mean"].min()), "label": label,
                    "overall": overall, "top": str(top), "top_value": float(grp.loc[top, "mean"]),
                    "low": str(low), "low_value": float(grp.loc[low, "mean"]), "positive": pos,
                    "groups": {str(k): round(float(v), 4) for k, v in grp["mean"].items()}})
    scale = abs(overall) or 1.0
    keep = [d for d in out if d["spread"] >= (MIN_RATE_GAP if task == "classification" else MIN_MEAN_GAP * scale)]
    return sorted(keep, key=lambda d: -d["spread"] / scale)[:3]


def leaks(df: pd.DataFrame, profile: dict[str, Any], target: str, task: str) -> list[str]:
    """Columns that determine a classification target exactly (each of their values maps to one class).

    Such a column is usually the outcome recorded twice (titanic's `alive` next to `survived`) and makes
    any model look perfect, so it must be dropped before modeling.
    """
    if task != "classification" or target not in df:
        return []
    y = df[target].astype(str)
    out = []
    for c in profile["column_profiles"]:
        name = c["name"]
        if name == target or name not in df or c["kind"] not in ("categorical", "boolean", "numeric", "numeric_text"):
            continue
        x = df[name].astype(str).str.strip()
        known = df[name].notna()
        if known.mean() < 0.95 or x[known].nunique() < 2 or x[known].nunique() > max(20, y.nunique() * 3):
            continue
        purity = y[known].groupby(x[known]).nunique()
        if (purity == 1).all() and y[known].nunique() >= 2:
            out.append(name)
    return out


def _fmt(v: float, share: bool) -> str:
    return f"{v:.0%}" if share else fmt_number(v)


def observations(df: pd.DataFrame, profile: dict[str, Any], target: str, task: str) -> list[str]:
    """Plain-language EDA findings computed from the data."""
    obs = []
    ts = target_summary(df, target, task)
    if task == "classification":
        parts = ", ".join(f"{k} {v:.0%}" for k, v in list(ts["shares"].items())[:3])
        note = " The classes are imbalanced, so accuracy alone would be misleading." if ts["majority"] >= 0.7 else ""
        obs.append(f"The target `{target}` has {ts['classes']} classes ({parts}).{note}")
    else:
        shape = " It is right-skewed." if ts["skew"] > 1 else ""
        obs.append(f"The target `{target}` has a median of {fmt_number(ts['median'])} (range "
                   f"{fmt_number(ts['min'])} to {fmt_number(ts['max'])}).{shape}")
    leaked = leaks(df, profile, target, task)
    for name in leaked:
        obs.append(f"Warning: `{name}` determines `{target}` exactly, so it is probably the outcome recorded twice. "
                   f"It leaks the answer: drop it before modeling (record 'Drop the column' as its encoding "
                   "decision), or any model will look perfect.")
    for c in category_rates(df, profile, target, task):
        share = task == "classification"
        obs.append(f"By `{c['column']}`, the {c['label']} is highest for {c['top']} "
                   f"({_fmt(c['top_value'], share)}) and lowest for {c['low']} ({_fmt(c['low_value'], share)}), "
                   f"against {_fmt(c['overall'], share)} overall.")
    for d in numeric_drivers(df, profile, target, task)[:2]:
        if task == "classification":
            direction = "higher" if d["median_pos"] > d["median_rest"] else "lower"
            obs.append(f"`{d['column']}` is {direction} when `{target}` = {d['positive']} (median "
                       f"{fmt_number(d['median_pos'])} against {fmt_number(d['median_rest'])}).")
        else:
            direction = "rises" if d["corr"] > 0 else "falls"
            obs.append(f"`{target}` {direction} with `{d['column']}` (correlation {d['corr']:+.2f}).")
    return obs


def model_results(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """The model decision with its baseline and the learner's recorded result, if any."""
    current = dj.latest(decisions)
    model = current.get(("model", ""))
    scaling = current.get(("scaling", ""))
    encodings = [d for (t, _), d in current.items() if t == "encoding"]
    return {"model": model, "scaling": scaling, "encodings": encodings,
            "baseline": (model.get("details") or {}).get("measured", "") if model else "",
            "result": model.get("outcome", "") if model else ""}

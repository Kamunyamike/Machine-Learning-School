"""Reflection scoring: how well does a learner explain their decisions?

A transparent, deterministic rubric (works offline, same answer every time)
applied to the two kinds of learner writing in the Decision Journal:

* the REASON for a decision, on four criteria (0-3 each):
    evidence      facts from their own data: column names, values, numbers
    reasoning     a causal explanation using the right concept for the decision
    alternatives  another option considered, or a trade-off acknowledged
    consequence   the expected effect, or how they will check it
* the NOTE on what happened after, on four criteria:
    observation    what they measured or saw (numbers, metrics)
    interpretation what it means
    comparison     against before, a baseline or another option
    next_step      what they will do or change next

Score = sum / 12 x 100, with a level and one coaching prompt aimed at the
weakest criterion, phrased with the learner's own columns.
"""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

LEVELS = [(80, "Strong"), (55, "Proficient"), (30, "Developing"), (0, "Emerging")]
REASON_CRITERIA = {"evidence": "Evidence from your data", "reasoning": "Reasoning",
                   "alternatives": "Alternatives considered", "consequence": "Expected consequence"}
OUTCOME_CRITERIA = {"observation": "Observation", "interpretation": "Interpretation",
                    "comparison": "Comparison", "next_step": "Next step"}
CONNECTORS = ("because", "since", "so that", "therefore", "which means", "this means", "as a result",
              "due to", "given that", "otherwise", " so ", "hence", "that way")
ALTERNATIVE_MARKERS = ("instead", "rather than", "alternative", "however", "but ", "although", "trade-off",
                       "tradeoff", "versus", " vs", "compared", "considered", "downside", "risk", "whereas",
                       "could have", "not choose", "didn't choose", "did not choose", "reject", "chose not",
                       "not use", "ruled out")
CONSEQUENCE_MARKERS = ("will ", "would ", "expect", "so that", "prevent", "avoid", "keeps", "keep ", "check",
                       "compare", "validate", "measure", "test set", "evaluate", "help the model",
                       "should ", "result in", "leads to", "lead to")
INTERPRET_MARKERS = ("because", "means", "suggest", "indicat", "shows", "show that", "probably", "likely",
                     "explain", "so the", "due to", "which")
COMPARE_MARKERS = ("than", "before", "after", "baseline", "compared", " vs", "versus", "from ", "improv",
                   "drop", "increase", "decrease", "higher", "lower", "better", "worse")
NEXT_MARKERS = ("next", "will try", "i will", "i'll", "should try", "would change", "plan to", "want to",
                "going to", "try ", "instead")
CONCEPTS: dict[str, tuple[str, ...]] = {
    "target": ("outcome", "predict", "label", "leak", "known", "imbalance", "classif", "regress", "class",
               "question", "decision"),
    "missing_values": ("missing", "imput", "median", "mean", "mode", "skew", "outlier", "bias", "indicator",
                       "at random", "lose", "information", "distribution", "sparse"),
    "duplicates": ("duplicate", "leak", "train", "test", "inflat", "unique", "identifier", " id", "repeat",
                   "overcount", "double"),
    "encoding": ("nominal", "ordinal", "order", "rank", "categor", "one-hot", "dummy", "cardinality",
                 "sparse", "distance", "leak", "binary"),
    "scaling": ("scale", "range", "unit", "distance", "gradient", "outlier", "standard", "normal", "tree",
                "variance", "magnitude", "dominat"),
    "model": ("baseline", "interpret", "linear", "tree", "overfit", "non-linear", "nonlinear", "complex",
              "ensemble", "variance", "bias", "accuracy", "recall", "precision", "imbalance", "simple"),
}
NUMBER = re.compile(r"(?<![a-z_])\d+(?:[.,]\d+)?\s*%?")


def level(score: int) -> str:
    """Emerging (0-29) / Developing (30-54) / Proficient (55-79) / Strong (80+)."""
    return next(name for floor, name in LEVELS if score >= floor)


def _has(text: str, markers: tuple[str, ...]) -> int:
    return sum(1 for m in markers if m in text)


def _data_terms(profile: dict[str, Any] | None) -> tuple[set[str], set[str]]:
    if not profile:
        return set(), set()
    cols = {c["name"].lower() for c in profile.get("column_profiles", [])}
    values = {str(v).strip().lower() for c in profile.get("column_profiles", [])
              for v, _ in c.get("top_values", [])[:4] if len(str(v).strip()) > 2}
    return cols, values


def _evidence(text: str, profile: dict[str, Any] | None) -> int:
    cols, values = _data_terms(profile)
    names = sum(1 for c in cols if re.search(rf"(?<![\w]){re.escape(c)}(?![\w])", text))
    vals = sum(1 for v in values if re.search(rf"(?<![\w]){re.escape(v)}(?![\w])", text))
    numbers = len(NUMBER.findall(text))
    specific = names + vals
    if specific and numbers:
        return 3
    if specific or numbers:
        return 2
    return 1 if _has(text, ("rows", "column", "values", "data", "categories")) else 0


def _alternatives(text: str, decision_type: str | None, choice: str | None, options: list[str]) -> int:
    named = [o for o in options if o.lower() != (choice or "").lower()
             and o.split()[0].lower() in text and len(o.split()[0]) > 3]
    markers = _has(text, ALTERNATIVE_MARKERS)
    if named and markers:
        return 3
    if named or markers >= 2:
        return 2
    return 1 if markers else 0


def score_reason(text: str, decision_type: str | None = None, choice: str | None = None,
                 profile: dict[str, Any] | None = None, options: list[str] | None = None,
                 subject: str = "") -> dict[str, Any]:
    """Score the reason given for a decision. Returns score, level, criteria, feedback and a prompt."""
    t = f" {(text or '').lower()} "
    concepts = _has(t, CONCEPTS.get(decision_type or "", ())) if decision_type else 0
    connectors = _has(t, CONNECTORS)
    reasoning = min(3, (1 if connectors else 0) + min(2, concepts))
    criteria = {
        "evidence": _evidence(t, profile),
        "reasoning": reasoning,
        "alternatives": _alternatives(t, decision_type, choice, options or []),
        "consequence": min(3, _has(t, CONSEQUENCE_MARKERS)),
    }
    return _result(criteria, REASON_CRITERIA, len(t.split()),
                   _reason_prompt(criteria, decision_type, choice, profile, options or [], subject))


def score_outcome(text: str, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score the learner's note on what happened after a decision."""
    t = f" {(text or '').lower()} "
    numbers = len(NUMBER.findall(t))
    criteria = {
        "observation": min(3, numbers + (1 if _evidence(t, profile) >= 2 else 0)),
        "interpretation": min(3, _has(t, INTERPRET_MARKERS)),
        "comparison": min(3, _has(t, COMPARE_MARKERS)),
        "next_step": min(3, _has(t, NEXT_MARKERS) * 2),
    }
    prompts = {"observation": "Add what you actually saw, with a number: a row count, a metric or a share.",
               "interpretation": "Say what the result means: why do you think it came out this way?",
               "comparison": "Compare it with something: before vs after, or your model vs the baseline.",
               "next_step": "Finish with what you will try or change next, based on this result."}
    weakest = min(criteria, key=criteria.get)
    return _result(criteria, OUTCOME_CRITERIA, len(t.split()), prompts[weakest])


def _result(criteria: dict[str, int], labels: dict[str, str], words: int, prompt: str) -> dict[str, Any]:
    score = round(100 * sum(criteria.values()) / (3 * len(criteria)))
    if words < 6:
        score = min(score, 25)
    elif words < 12:
        score = min(score, 60)
    weakest = min(criteria, key=criteria.get)
    return {"score": score, "level": level(score), "criteria": criteria,
            "labels": labels, "weakest": weakest, "prompt": prompt}


def _reason_prompt(criteria: dict[str, int], decision_type: str | None, choice: str | None,
                   profile: dict[str, Any] | None, options: list[str], subject: str = "") -> str:
    weakest = min(criteria, key=criteria.get)
    if weakest == "evidence":
        fact = _example_fact(profile, decision_type, subject)
        return f"Add a fact from your data to back it up{f', for example: {fact}' if fact else ''}."
    if weakest == "alternatives":
        other = next((o for o in options if o != choice), None)
        return (f"Name an alternative you considered{f' (such as {other})' if other else ''} and why you "
                "did not choose it.")
    if weakest == "consequence":
        return "Say what you expect this choice to change in the model, and how you will check it."
    hint = {"target": "whether it is known at prediction time", "missing_values": "why the values are missing "
            "and how the fill could bias the model", "duplicates": "leakage between train and test sets",
            "encoding": "nominal vs ordinal categories", "scaling": "which models are sensitive to scale",
            "model": "how it compares with a simple baseline"}.get(decision_type or "", "why it fits your data")
    return f"Explain the reason with 'because', using the idea of {hint}."


def _example_fact(profile: dict[str, Any] | None, decision_type: str | None, subject: str = "") -> str:
    if not profile:
        return ""
    cols = profile.get("column_profiles", [])
    own = next((c for c in cols if c["name"] == subject), None)
    if own is not None:
        if decision_type == "missing_values":
            return f"`{own['name']}` is {own['missing_pct']}% missing"
        if own.get("stats"):
            return f"`{own['name']}` ranges from {own['stats']['min']} to {own['stats']['max']}"
        return f"`{own['name']}` has {own['unique']} categories"
    if decision_type == "missing_values":
        c = next((c for c in cols if c["missing"]), None)
        return f"`{c['name']}` is {c['missing_pct']}% missing" if c else ""
    if decision_type == "encoding":
        c = next((c for c in cols if c["kind"] == "categorical"), None)
        return f"`{c['name']}` has {c['unique']} categories" if c else ""
    if decision_type == "duplicates":
        return f"{profile.get('duplicate_rows', 0):,} duplicate rows"
    if decision_type == "target" and profile.get("target_candidates"):
        return f"`{profile['target_candidates'][0]['column']}` is the outcome column"
    c = next((c for c in cols if c.get("stats")), None)
    return f"`{c['name']}` ranges from {c['stats']['min']} to {c['stats']['max']}" if c else ""


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

def score_decision(decision: dict[str, Any], profile: dict[str, Any] | None,
                   options: list[str] | None = None) -> dict[str, Any]:
    """Scores for one journal entry: {'reason': {...}, 'outcome': {...} or None}."""
    return {"reason": score_reason(decision.get("reason", ""), decision["decision_type"], decision["choice"],
                                   profile, options, decision.get("subject") or ""),
            "outcome": score_outcome(decision["outcome"], profile) if decision.get("outcome") else None}


def summary(decisions: list[dict[str, Any]], profiles: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Averages, per-criterion means, the weakest area and a chronological trend across decisions."""
    if not decisions:
        return {"count": 0}
    scored = []
    for d in sorted(decisions, key=lambda d: d.get("created_at") or ""):
        s = score_decision(d, profiles.get(d.get("upload_id")))
        scored.append((d, s))
    reasons = [s["reason"] for _, s in scored]
    outcomes = [s["outcome"] for _, s in scored if s["outcome"]]
    by_criterion = {k: round(mean(r["criteria"][k] for r in reasons), 2) for k in REASON_CRITERIA}
    weakest = min(by_criterion, key=by_criterion.get)
    return {
        "count": len(scored),
        "reason_avg": round(mean(r["score"] for r in reasons)),
        "outcome_avg": round(mean(o["score"] for o in outcomes)) if outcomes else None,
        "outcomes_written": len(outcomes),
        "by_criterion": by_criterion,
        "weakest": weakest,
        "weakest_label": REASON_CRITERIA[weakest],
        "trend": [{"when": d.get("created_at") or "", "score": s["reason"]["score"], "type": d["decision_type"]}
                  for d, s in scored],
    }

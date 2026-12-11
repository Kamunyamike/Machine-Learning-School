"""Reasoning analytics: is the learner's reasoning improving, where is it weakest, what do they revise?

Computed locally from the Decision Journal, the reflection scores and the stage predictions
across all of a learner's datasets; no AI call.

growth() answers the dashboard's questions:
* Is reasoning improving?   trend of reason scores (first third vs last third, rolling average)
                            and the gain from rewritten reasons
* Which category is weakest? mean per rubric criterion for reasons and for outcome notes
* What is revised most?     choice revisions and reason rewrites per decision type
* How good is the journal?  a 0-100 journal quality score with its components
* How good are predictions? agreement with the mentor and accuracy against the data
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from services import decision_journal as dj
from services import project_coach as pc
from services import reflection_scoring as rs

MIN_FOR_TREND = 4
IMPROVING, STEADY, DECLINING, TOO_FEW = "Improving", "Steady", "Declining", "Not enough decisions yet"


def _scored(decisions: list[dict[str, Any]], profiles: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for d in sorted(decisions, key=lambda d: (d.get("created_at") or "", d.get("id") or 0)):
        profile = profiles.get(d.get("upload_id"))
        reason = rs.score_reason(d["reason"], d["decision_type"], d["choice"], profile, subject=d.get("subject") or "")
        outcome = rs.score_outcome(d["outcome"], profile) if d.get("outcome") else None
        rows.append({"decision": d, "reason": reason, "outcome": outcome})
    return rows


def _trend(scores: list[int]) -> dict[str, Any]:
    if len(scores) < MIN_FOR_TREND:
        return {"verdict": TOO_FEW, "change": None, "early": None, "recent": None}
    third = max(1, len(scores) // 3)
    early, recent = mean(scores[:third]), mean(scores[-third:])
    change = round(recent - early)
    verdict = IMPROVING if change >= 5 else (DECLINING if change <= -5 else STEADY)
    return {"verdict": verdict, "change": change, "early": round(early), "recent": round(recent)}


def _rolling(scores: list[int], window: int = 3) -> list[float]:
    return [round(mean(scores[max(0, i - window + 1):i + 1]), 1) for i in range(len(scores))]


def revisions(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per decision type: how often the choice was changed and the reason rewritten (most revised first)."""
    last: dict[tuple[Any, str, str], str] = {}
    changed: dict[str, int] = {}
    for d in sorted(decisions, key=lambda d: (d.get("created_at") or "", d.get("id") or 0)):
        key = (d.get("upload_id"), d["decision_type"], d.get("subject") or "")
        if key in last and last[key] != d["choice"]:
            changed[d["decision_type"]] = changed.get(d["decision_type"], 0) + 1
        last[key] = d["choice"]
    out = []
    for t in dj.ORDER:
        changes = changed.get(t, 0)
        rewrites = sum(len((d.get("details") or {}).get("reason_history") or []) for d in decisions
                       if d["decision_type"] == t)
        recorded = sum(1 for d in decisions if d["decision_type"] == t)
        if recorded:
            out.append({"type": t, "label": dj.DECISION_TYPES[t].label, "choice_changes": changes,
                        "reason_rewrites": rewrites, "total": changes + rewrites, "recorded": recorded})
    return sorted(out, key=lambda r: (-r["total"], dj.ORDER.index(r["type"])))


def rewrite_gains(decisions: list[dict[str, Any]], profiles: dict[int, dict[str, Any]]) -> list[int]:
    """Score gained each time a reason was rewritten (current score minus the first recorded score)."""
    gains = []
    for d in decisions:
        history = (d.get("details") or {}).get("reason_history") or []
        first = next((h.get("score") for h in history if h.get("score") is not None), None)
        if first is None:
            continue
        now = rs.score_reason(d["reason"], d["decision_type"], d["choice"], profiles.get(d.get("upload_id")),
                              subject=d.get("subject") or "")["score"]
        gains.append(now - int(first))
    return gains


def journal_quality(rows: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """0-100: reasoning 40, notes written 20, note quality 20, decision-type coverage 20."""
    if not rows:
        return {"score": 0, "components": {}}
    current = list(dj.latest(decisions).values())
    reason = mean(r["reason"]["score"] for r in rows)
    notes = [r["outcome"]["score"] for r in rows if r["outcome"]]
    written = sum(bool(d.get("outcome")) for d in current) / len(current) if current else 0
    coverage = len({d["decision_type"] for d in decisions}) / len(dj.ORDER)
    components = {"Reasoning": round(reason), "Notes written": round(100 * written),
                  "Note quality": round(mean(notes)) if notes else 0, "Decision coverage": round(100 * coverage)}
    score = round(0.4 * components["Reasoning"] + 0.2 * components["Notes written"]
                  + 0.2 * components["Note quality"] + 0.2 * components["Decision coverage"])
    return {"score": score, "components": components}


def growth(decisions: list[dict[str, Any]], profiles: dict[int, dict[str, Any]],
           predictions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Everything the Reasoning Growth Dashboard shows."""
    rows = _scored(decisions, profiles)
    scores = [r["reason"]["score"] for r in rows]
    reason_criteria = {k: round(mean(r["reason"]["criteria"][k] for r in rows), 2) for k in rs.REASON_CRITERIA} if rows else {}
    notes = [r["outcome"] for r in rows if r["outcome"]]
    note_criteria = {k: round(mean(n["criteria"][k] for n in notes), 2) for k in rs.OUTCOME_CRITERIA} if notes else {}
    weakest = min(reason_criteria, key=reason_criteria.get) if reason_criteria else None
    weakest_note = min(note_criteria, key=note_criteria.get) if note_criteria else None
    gains = rewrite_gains(decisions, profiles)
    revised = revisions(decisions)
    return {
        "count": len(rows),
        "trend": _trend(scores),
        "series": [{"n": i + 1, "score": s, "rolling": r, "type": dj.DECISION_TYPES[row["decision"]["decision_type"]].label,
                    "when": row["decision"].get("created_at") or ""}
                   for i, (s, r, row) in enumerate(zip(scores, _rolling(scores), rows))],
        "average": round(mean(scores)) if scores else None,
        "reason_criteria": reason_criteria,
        "weakest": weakest,
        "weakest_label": rs.REASON_CRITERIA[weakest] if weakest else None,
        "weakest_prompt": WEAKEST_ADVICE.get(weakest or "", ""),
        "note_criteria": note_criteria,
        "weakest_note_label": rs.OUTCOME_CRITERIA[weakest_note] if weakest_note else None,
        "revisions": revised,
        "most_revised": revised[0] if revised and revised[0]["total"] else None,
        "rewrite_gain": round(mean(gains)) if gains else None,
        "rewrites": len(gains),
        "journal": journal_quality(rows, decisions),
        "predictions": pc.summary(predictions or []),
    }


WEAKEST_ADVICE = {
    "evidence": "Start each reason with a fact from your data: a share, a count or a range.",
    "reasoning": "Link the fact to the choice with 'so' or 'because', using the concept behind it "
                 "(order, skew, leakage, scale).",
    "alternatives": "Name the option you rejected and why: 'I chose X over Y because...'.",
    "consequence": "Say what you expect to change and how you will check it: 'I expect..., and will compare...'.",
}


def answers(g: dict[str, Any]) -> list[tuple[str, str]]:
    """Plain-language answers to the dashboard's three questions."""
    t = g["trend"]
    if t["verdict"] == TOO_FEW:
        improving = f"Not enough decisions yet: record at least {MIN_FOR_TREND} to see a trend."
    elif t["verdict"] == IMPROVING:
        improving = f"Yes. Your recent reasons average {t['recent']}/100, up {t['change']} points from {t['early']}."
    elif t["verdict"] == DECLINING:
        improving = (f"Not lately. Recent reasons average {t['recent']}/100, down {-t['change']} from {t['early']}. "
                     "Slow down and use the tips on each decision.")
    else:
        improving = f"Steady, around {t['recent']}/100. Rewriting weaker reasons is the quickest way up."
    if g["rewrite_gain"] is not None:
        improving += f" Rewriting a reason gained you {g['rewrite_gain']:+d} points on average ({g['rewrites']} rewrite{'s' if g['rewrites'] != 1 else ''})."
    weakest = (f"{g['weakest_label']}. {g['weakest_prompt']}" if g["weakest"] else "Record a decision to find out.")
    most = g["most_revised"]
    revised = (f"{most['label']}: {most['choice_changes']} changed choice{'s' if most['choice_changes'] != 1 else ''} "
               f"and {most['reason_rewrites']} rewritten reason{'s' if most['reason_rewrites'] != 1 else ''}. "
               "Revising after new evidence is a sign of good practice." if most
               else "None yet. When new evidence changes your mind, record the new choice and why.")
    return [("Is my reasoning improving?", improving), ("Which reasoning category is weakest?", weakest),
            ("Which decisions do I revise most?", revised)]

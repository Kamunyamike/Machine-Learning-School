"""Decision Timeline: how a learner's decisions evolved through a project.

* events():           every journal entry in time order, marking revisions
* revision_stories(): one sentence per changed decision ("Encoding on water_source:
                      Ordinal encoding, then One-hot encoding 7 minutes later; the
                      assessment went from May cause problems to Appropriate.")
* figure():           a Plotly timeline, one lane per decision type, coloured by
                      assessment, with revisions joined by a line
* markdown():         the same story as text, for the portfolio and notebook
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import plotly.graph_objects as go

from services import decision_journal as dj
from services import reflection_scoring as rs

LANES = [dj.DECISION_TYPES[t].label for t in ["target", "duplicates", "missing_values", "encoding", "scaling",
                                                "model"]]


def _parse(ts: str) -> datetime | None:
    try:
        return datetime.fromisoformat((ts or "").replace("Z", "+00:00"))
    except ValueError:
        return None


def _verdict(d: dict[str, Any]) -> str:
    return ((d.get("details") or {}).get("assessment") or {}).get("verdict", "")


def events(decisions: list[dict[str, Any]], profile: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Journal entries oldest first, each with lane, revision flag, previous choice and reasoning score."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    out = []
    for d in sorted(decisions, key=lambda d: (d.get("created_at") or "", d.get("id") or 0)):
        key = (d["decision_type"], d.get("subject") or "")
        prev = seen.get(key)
        out.append({
            "id": d["id"], "when": d.get("created_at") or "", "lane": dj.DECISION_TYPES[d["decision_type"]].label,
            "subject": d.get("subject") or "", "choice": d["choice"], "reason": d.get("reason", ""),
            "verdict": _verdict(d), "revision": prev is not None,
            "previous": prev["choice"] if prev else None, "previous_verdict": _verdict(prev) if prev else None,
            "score": rs.score_reason(d.get("reason", ""), d["decision_type"], d["choice"], profile,
                                     subject=d.get("subject") or "")["score"],
        })
        seen[key] = d
    return out


def _gap(a: str, b: str) -> str:
    t0, t1 = _parse(a), _parse(b)
    if not t0 or not t1:
        return "later"
    minutes = int((t1 - t0).total_seconds() // 60)
    if minutes < 1:
        return "moments later"
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''} later"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} hour{'s' if hours != 1 else ''} later"
    return f"{hours // 24} days later"


def revision_stories(decisions: list[dict[str, Any]]) -> list[str]:
    """One sentence per decision the learner changed, oldest change first."""
    stories = []
    history: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in sorted(decisions, key=lambda d: (d.get("created_at") or "", d.get("id") or 0)):
        history.setdefault((d["decision_type"], d.get("subject") or ""), []).append(d)
    for (t, subject), entries in history.items():
        if len(entries) < 2:
            continue
        label = dj.DECISION_TYPES[t].label + (f" on {subject}" if subject else "")
        steps = [entries[0]["choice"]] + [f"{e['choice']} ({_gap(p.get('created_at', ''), e.get('created_at', ''))})"
                                          for p, e in zip(entries, entries[1:])]
        first, last = _verdict(entries[0]), _verdict(entries[-1])
        change = ""
        if first and last and first != last:
            change = (f"; the assessment went from {dj.VERDICT_LABEL[first]} to {dj.VERDICT_LABEL[last]}")
        stories.append(f"{label}: {', then '.join(steps)}{change}.")
    return stories


def figure(decisions: list[dict[str, Any]], colors: dict[str, str],
           profile: dict[str, Any] | None = None) -> go.Figure | None:
    """Timeline figure; ``colors`` maps appropriate/consider/risky to theme colours."""
    evs = events(decisions, profile)
    if not evs:
        return None
    fig = go.Figure()
    for (t, subject) in {(e["lane"], e["subject"]) for e in evs}:
        chain = [e for e in evs if e["lane"] == t and e["subject"] == subject]
        if len(chain) > 1:
            fig.add_trace(go.Scatter(x=[e["when"] for e in chain], y=[t] * len(chain), mode="lines",
                                     line={"color": colors.get("line", "#9aa4b2"), "width": 1, "dash": "dot"},
                                     hoverinfo="skip", showlegend=False))
    for verdict in (dj.APPROPRIATE, dj.CONSIDER, dj.RISKY):
        pts = [e for e in evs if e["verdict"] == verdict]
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[e["when"] for e in pts], y=[e["lane"] for e in pts], mode="markers",
            name=dj.VERDICT_LABEL[verdict],
            marker={"size": [16 if e["revision"] else 12 for e in pts], "color": colors[verdict],
                    "symbol": ["diamond" if e["revision"] else "circle" for e in pts],
                    "line": {"width": 0}},
            customdata=[[e["choice"], e["subject"] or "whole dataset", e["reason"][:90], e["score"],
                         f"revised from {e['previous']}" if e["revision"] else "first choice"] for e in pts],
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[4]}<br>"
                          "Why: %{customdata[2]}<br>Reasoning score: %{customdata[3]}<extra></extra>"))
    fig.update_layout(height=120 + 42 * len({e["lane"] for e in evs}), margin={"l": 0, "r": 10, "t": 10, "b": 0},
                      yaxis={"categoryorder": "array", "categoryarray": list(reversed(LANES)), "title": None},
                      xaxis={"title": None}, legend={"orientation": "h", "y": -0.25},
                      meta={"keep_colors": True})
    return fig


def markdown(decisions: list[dict[str, Any]]) -> str:
    """The timeline as Markdown: dated entries plus how decisions changed."""
    lines = []
    for e in events(decisions):
        when = (_parse(e["when"]) or datetime.min).strftime("%d %b %Y %H:%M") if _parse(e["when"]) else ""
        subject = f" ({e['subject']})" if e["subject"] else ""
        rev = f", revised from {e['previous']}" if e["revision"] else ""
        verdict = f": {dj.VERDICT_LABEL[e['verdict']]}" if e["verdict"] else ""
        lines.append(f"- **{when}**, {e['lane']}{subject}: {e['choice']}{rev}{verdict}")
    stories = revision_stories(decisions)
    if stories:
        lines += ["", "How my decisions changed:", ""] + [f"- {s}" for s in stories]
    return "\n".join(lines)

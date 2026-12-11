"""AI Fallback Mentor: useful guidance when the AI provider fails.

Instead of an error, the learner gets guidance built locally from:

* the dataset profile (column explanations, prioritised cleaning plan,
  the current Dataset Journey step), when a dataset is active;
* the lesson context (explanation, guided example, practice, reflection);

plus a short notice naming the provider, model, the problem and whether a
retry can help. Notebook reviews fall back to the static analysis in
services/notebook_reviewer.py in the same way.
"""

from __future__ import annotations

from typing import Any

from services import ai_instructor
from services import dataset_guidance as guide
from services import dataset_mentor as dm
from services import decision_journal as dj
from services.ai_errors import AIErrorInfo

CLEANING_WORDS = ("clean", "missing", "null", "nan", "duplicate", "outlier", "impute", "fix",
                  "wrong", "error", "inconsistent", "negative", "invalid")
MAX_SUGGESTIONS = 5


def notice(info: AIErrorInfo, source: str) -> str:
    """One-paragraph notice shown above fallback guidance."""
    return (f"_The AI instructor is temporarily unavailable ({info.title}: {info.provider} "
            f"{info.model}). {info.retry_text()} Meanwhile, here is guidance from your {source}._\n\n")


def _column_section(question: str, profile: dict[str, Any]) -> str:
    cols = guide.columns_mentioned(question, profile)
    if not cols:
        return ""
    lines = [f"- `{c['name']}`: {guide.column_explanation(c, profile)}" for c in cols[:5]]
    return "### About the columns you asked about\n" + "\n".join(lines) + "\n\n"


def _cleaning_section(question: str, profile: dict[str, Any], stage: int) -> str:
    wants = any(w in question.lower() for w in CLEANING_WORDS) or dm.step(stage).key in ("dtypes", "missing",
                                                                                          "outliers")
    if not wants:
        return ""
    mentioned = {c["name"] for c in guide.columns_mentioned(question, profile)}
    plan = guide.cleaning_suggestions(profile)
    focused = [s for s in plan if s["column"] in mentioned] or plan
    if not focused:
        return "### Suggested cleaning actions\nNo cleaning issues were found in the profile.\n\n"
    lines = [f"{i}. **{s['priority']}**, `{s['column']}`: {s['issue']}. {s['action']}\n"
             f"   ```python\n   " + s["code"].replace("\n", "\n   ") + "\n   ```"
             for i, s in enumerate(focused[:MAX_SUGGESTIONS], start=1)]
    return "### Suggested cleaning actions\n" + "\n".join(lines) + "\n\n"


def _journal_section(question: str, profile: dict[str, Any], decisions: list[dict[str, Any]]) -> str:
    """Recap of the learner's own decisions: the ones about columns they asked about, else the latest."""
    if not decisions:
        return ""
    current = list(dj.latest(decisions).values())
    mentioned = {c["name"] for c in guide.columns_mentioned(question, profile)}
    relevant = [d for d in current if d.get("subject") in mentioned or
                (d["decision_type"] == "target" and d["choice"] in mentioned)] or current[-3:]
    return "### Your decisions so far\n" + "\n".join(f"- {dj.recap_sentence(d)}" for d in relevant) + "\n\n"


def fallback_reply(question: str, lesson: dict[str, Any], info: AIErrorInfo,
                   dataset: dict[str, Any] | None = None) -> str:
    """Guidance from local data, used when an AI call fails."""
    if dataset:
        profile, stage = dataset["profile"], dataset.get("stage", 0)
        extra = (_journal_section(question, profile, dataset.get("decisions") or [])
                 + _column_section(question, profile) + _cleaning_section(question, profile, stage))
        return dm.offline_reply(question, profile, stage, lesson, note=notice(info, "dataset") + extra)
    return ai_instructor.offline_reply(question, lesson, note=notice(info, "lesson"))

"""Offline Mentor: the always-available provider, and the primary mentor in OFFLINE_ONLY mode.

It needs no network and no credentials. Its answers come from what the platform
already knows about the learner:

* dataset profile: column explanations, prioritised cleaning plan with numbers
  ("`income_kes` is 23% missing and skewed: fill with the median"), journey step;
* Decision Journal: a recap of the learner's own decisions;
* project roadmap: the current stage and its next tasks;
* reflection scores: the weakest reasoning habit, with a concrete tip;
* project rubric: the change worth the most points;
* lesson context: explanation, guided example, practice and reflection.

The learner never sees a provider name or an API error here.
"""

from __future__ import annotations

import logging
from typing import Any, Iterator

from services.ai_gateway.provider_base import Completion, GenerateRequest, Provider, Usage

log = logging.getLogger("ml_mentor_ai.ai")
CLEANING_WORDS = ("clean", "missing", "null", "nan", "duplicate", "outlier", "impute", "fix",
                  "wrong", "error", "inconsistent", "negative", "invalid")
MAX_SUGGESTIONS = 5
SAFE_TEXT = ("Let's keep going with your project. Look at the next step in your project roadmap, make your "
             "prediction in the Project Coach, and record your decision with a reason that uses a fact from "
             "your data.")


class OfflineProvider(Provider):
    """Answers from local data; never fails."""

    key = "offline"
    name = "Offline Mentor"
    external = False

    def enabled(self) -> bool:
        return True

    def model(self) -> str:
        return "local guidance"

    def missing_config(self) -> list[str]:
        return []

    def _text(self, request: GenerateRequest) -> str:
        try:
            text = request.offline()
        except Exception:  # the offline answer must never fail
            log.exception("Offline answer for %s failed; using the safe default.", request.operation)
            text = ""
        return text if text and text.strip() else SAFE_TEXT

    def complete(self, request: GenerateRequest) -> Completion:
        return Completion(self._text(request), Usage(estimated=True))

    def stream(self, request: GenerateRequest) -> Iterator[str | Usage]:
        yield self._text(request)
        yield Usage(estimated=True)


# ---------------------------------------------------------------------------
# Mentor answers built from local data
# ---------------------------------------------------------------------------

def _column_section(question: str, profile: dict[str, Any]) -> str:
    from services import dataset_guidance as guide

    cols = guide.columns_mentioned(question, profile)
    if not cols:
        return ""
    lines = [f"- `{c['name']}`: {guide.column_explanation(c, profile)}" for c in cols[:5]]
    return "### About the columns you asked about\n" + "\n".join(lines) + "\n\n"


def _cleaning_section(question: str, profile: dict[str, Any], stage: int) -> str:
    from services import dataset_guidance as guide
    from services import dataset_mentor as dm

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
    from services import dataset_guidance as guide
    from services import decision_journal as dj

    if not decisions:
        return ""
    current = list(dj.latest(decisions).values())
    mentioned = {c["name"] for c in guide.columns_mentioned(question, profile)}
    relevant = [d for d in current if d.get("subject") in mentioned or
                (d["decision_type"] == "target" and d["choice"] in mentioned)] or current[-3:]
    return "### Your decisions so far\n" + "\n".join(f"- {dj.recap_sentence(d)}" for d in relevant) + "\n\n"


def _coaching_section(profile: dict[str, Any], decisions: list[dict[str, Any]],
                      predictions: list[dict[str, Any]]) -> str:
    """Roadmap position, weakest reasoning habit and the most valuable rubric change."""
    from services import project_roadmap as pr
    from services import project_rubric as rub
    from services import reasoning_analytics as ra
    from services import reflection_scoring as rs

    lines = []
    road = pr.roadmap(profile, decisions, predictions)
    current = next((s for s in road.stages if s.status == pr.CURRENT), None)
    if current:
        lines.append(f"- **Where you are:** {current.title} ({road.progress}% of your roadmap done). "
                     f"Next: {current.tasks[0]}")
    if decisions:
        summary = rs.summary(decisions, {d.get("upload_id"): profile for d in decisions})
        if summary.get("weakest"):
            lines.append(f"- **Strengthen your reasoning:** your weakest habit is {summary['weakest_label'].lower()}"
                         f" (average reason score {summary['reason_avg']}/100). "
                         f"{ra.WEAKEST_ADVICE.get(summary['weakest'], '')}")
        top = rub.evaluate(profile, decisions, predictions, None)["improvements"]
        if top:
            lines.append(f"- **Biggest gain for your project:** {top[0]['tip']}")
    return ("### Your project coach\n" + "\n".join(lines) + "\n\n") if lines else ""


def mentor_reply(question: str, lesson: dict[str, Any], dataset: dict[str, Any] | None = None) -> str:
    """The Offline Mentor's answer to a learner question (dataset-aware when a dataset is active)."""
    from services import ai_instructor
    from services import dataset_mentor as dm

    if dataset:
        profile, stage = dataset["profile"], dataset.get("stage", 0)
        decisions = dataset.get("decisions") or []
        extra = (_coaching_section(profile, decisions, dataset.get("predictions") or [])
                 + _journal_section(question, profile, decisions)
                 + _column_section(question, profile) + _cleaning_section(question, profile, stage))
        return dm.offline_reply(question, profile, stage, lesson, note=extra)
    return ai_instructor.offline_reply(question, lesson, note="")

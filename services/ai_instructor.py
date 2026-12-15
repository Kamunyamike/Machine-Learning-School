"""The AI Instructor: a patient, Socratic ML lecturer that is always lesson-aware.

Every request carries the learner's CURRENT LEARNING CONTEXT:
    * learning path (and progress through it)
    * module (number and title)
    * lesson (number, title, objective, explanation, example, practice task)
    * what has already been covered and what comes next
plus alignment rules that keep answers anchored to that lesson.

When the learner has an active dataset (Dataset Workspace), the prompt also
carries the dataset profile, columns and sample rows, and the instructor
teaches the lesson with the learner's own data (services/dataset_mentor.py).

The page keeps the conversation in ``st.session_state`` (one thread per lesson);
this module is stateless.
"""

from __future__ import annotations

from typing import Any, Iterator

from services import curriculum_manager as cm
from services import dataset_mentor as dm
from services.prompts import (
    INSTRUCTOR_SYSTEM_PROMPT,
    LEARNER_CONTEXT_TEMPLATE,
    LESSON_CONTEXT_TEMPLATE,
)

MAX_HISTORY_MESSAGES = 20   # keeps cost and latency predictable
MAX_FIELD_CHARS = 900
MAX_CODE_CHARS = 1200


def _clip(text: str, limit: int = MAX_FIELD_CHARS) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def lesson_context(lesson: dict[str, Any], completed_ids: set[str] | None = None) -> dict[str, Any]:
    """Where the lesson sits in its path: numbers, neighbours, status."""
    completed_ids = completed_ids or set()
    path = cm.get_path(lesson["path_id"])
    lessons = cm.path_lessons(lesson["path_id"])
    idx = next(i for i, l in enumerate(lessons) if l["id"] == lesson["id"])
    done_in_path = sum(l["id"] in completed_ids for l in lessons)
    return {
        "path_id": lesson["path_id"],
        "path_title": lesson["path_title"],
        "path_progress": f"{done_in_path}/{len(lessons)} lessons completed",
        "module_number": lesson["module_number"],
        "module_count": len(path["modules"]),
        "module_title": lesson["module_title"],
        "lesson_id": lesson["id"],
        "lesson_number": idx + 1,
        "lesson_count": len(lessons),
        "lesson_title": lesson["title"],
        "lesson_status": "completed" if lesson["id"] in completed_ids else "in progress",
        "earlier_lessons": [l["title"] for l in lessons[:idx]],
        "later_lessons": [l["title"] for l in lessons[idx + 1:]],
    }


def build_system_prompt(lesson: dict[str, Any], learner: dict[str, Any] | None = None,
                        completed_ids: set[str] | None = None,
                        dataset: dict[str, Any] | None = None) -> str:
    """System prompt = teaching style + learner + current path/module/lesson + alignment rules
    (+ the learner's dataset profile and journey step when ``dataset`` is given)."""
    learner = learner or {}
    ctx = lesson_context(lesson, completed_ids)
    later = ctx["later_lessons"]
    return "\n".join([
        INSTRUCTOR_SYSTEM_PROMPT,
        LEARNER_CONTEXT_TEMPLATE.format(
            name=learner.get("student_name", "Student"),
            level=learner.get("level", "Beginner"),
            goal=learner.get("goal", "Learn machine learning")),
        LESSON_CONTEXT_TEMPLATE.format(
            path_title=ctx["path_title"], path_progress=ctx["path_progress"],
            module_number=ctx["module_number"], module_count=ctx["module_count"],
            module_title=ctx["module_title"],
            lesson_number=ctx["lesson_number"], lesson_count=ctx["lesson_count"],
            lesson_title=ctx["lesson_title"], lesson_status=ctx["lesson_status"],
            objective=_clip(lesson.get("objective", "")),
            explanation=_clip(lesson.get("explanation", "")),
            guided_example=_clip(lesson.get("guided_example", ""), MAX_CODE_CHARS),
            practice_task=_clip(lesson.get("practice_task", "")),
            reflection=_clip(lesson.get("reflection", "")),
            earlier_lessons=", ".join(ctx["earlier_lessons"][-6:]) or "none (first lesson)",
            later_lessons=", ".join(later[:4]) or "none (last lesson)",
            next_lesson=later[0] if later else "the next learning path",
        ),
        dm.dataset_context(dataset["profile"], dataset.get("stage", 0), lesson,
                           dataset.get("decisions")) if dataset else "",
    ])


MAX_REPLY_TOKENS = 900


def build_messages(history: list[dict[str, str]], lesson: dict[str, Any],
                   learner: dict[str, Any] | None = None,
                   completed_ids: set[str] | None = None,
                   dataset: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Chat messages: lesson-aware system prompt + the last turns of the conversation.

    Replies written by the Offline Mentor are left out: they are templated guidance, and sending them
    to a model would cost tokens without adding context.
    """
    messages = [{"role": "system",
                 "content": build_system_prompt(lesson, learner, completed_ids, dataset)}]
    for m in history[-MAX_HISTORY_MESSAGES:]:
        if m.get("role") in ("user", "assistant") and m.get("content") and not (m.get("local") or m.get("fallback")):
            messages.append({"role": m["role"], "content": m["content"]})
    return messages


def welcome_message(lesson: dict[str, Any], learner: dict[str, Any] | None = None,
                    completed_ids: set[str] | None = None,
                    dataset: dict[str, Any] | None = None) -> str:
    """Opening message that names the path, module and lesson and asks a first question."""
    if dataset:
        return dm.welcome_message(dataset["profile"], dataset.get("stage", 0), lesson, learner,
                                  dataset.get("decisions"))
    name = ((learner or {}).get("student_name") or "there").split()[0]
    ctx = lesson_context(lesson, completed_ids)
    resume = " You've completed this one, so let's revise it." if ctx["lesson_status"] == "completed" else ""
    return (
        f"Hi {name}. We're on **{ctx['path_title']}, Module {ctx['module_number']}: "
        f"{ctx['module_title']}, {ctx['lesson_title']}**.{resume}\n\n"
        f"Objective: {lesson['objective']}\n\n"
        f"Before I explain anything: **{lesson['reflection']}** "
        "Take a guess; there are no wrong answers at this stage."
    )


def stream_reply(history: list[dict[str, str]], lesson: dict[str, Any],
                 learner: dict[str, Any] | None = None,
                 completed_ids: set[str] | None = None,
                 dataset: dict[str, Any] | None = None, meta: dict | None = None) -> Iterator[str]:
    """Yield the reply in chunks, suitable for ``st.write_stream``.

    ``meta["local"]`` is set to True when the Offline Mentor wrote the reply.

    Goes through the AI gateway. In OFFLINE_ONLY mode, with no provider configured, or when every
    provider fails, the Offline Mentor answers from the lesson, the dataset profile and the
    learner's decisions. Never raises and never shows a provider error.
    """
    from services.ai_gateway import GenerateRequest, gateway
    from services.ai_gateway.offline_provider import mentor_reply

    question = history[-1]["content"] if history else ""
    request = GenerateRequest(
        "instructor.chat", build_messages(history, lesson, learner, completed_ids, dataset),
        offline=lambda: mentor_reply(question, lesson, dataset), max_tokens=MAX_REPLY_TOKENS, temperature=0.6)
    yield from gateway.stream(request, meta)


_STOPWORDS = {"what", "when", "where", "which", "does", "with", "this", "that", "from",
              "into", "your", "have", "should", "would", "could", "about", "explain",
              "please", "there", "their", "them", "then", "than", "learn", "lesson", "teach"}


def _match_lesson(question: str) -> dict[str, Any] | None:
    words = {w.strip("?.,!()").lower() for w in question.split()}
    words = {w for w in words if len(w) > 3 and w not in _STOPWORDS}
    best, best_score = None, 0
    for lesson in cm.all_lessons():
        title_words = {w.strip("()").lower() for w in lesson["title"].replace("&", " ").split()
                       if len(w) > 3 and w.lower() not in _STOPWORDS}
        score = len(words & title_words)
        if score > best_score:
            best, best_score = lesson, score
    return best


def offline_reply(question: str, lesson: dict[str, Any], note: str | None = None) -> str:
    """The Offline Mentor's lesson-aligned answer (no AI provider needed).

    ``note`` is placed before the lesson content.
    """
    header = note if note is not None else ""
    other = _match_lesson(question)
    redirect = ""
    if other and other["id"] != lesson["id"]:
        redirect = (f"> Your question sounds related to **{other['title']}** "
                    f"({other['path_title']}). Switch the lesson focus to study it; "
                    f"for now let's stay with **{lesson['title']}**.\n\n")
    return (header + redirect
            + f"### I DO: {lesson['title']}\n{lesson['explanation']}\n\n"
            + f"### WE DO: guided example\n```python\n{lesson['guided_example']}\n```\n\n"
            + f"### YOU DO\n{lesson['practice_task']}\n\n"
            + f"**Reflect:** {lesson['reflection']}")

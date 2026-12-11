"""Tests for the lesson-aware AI Instructor (OpenAI is mocked or offline)."""

from __future__ import annotations

from types import SimpleNamespace

from services import ai_instructor
from services import curriculum_manager as cm

LEARNER = {"student_id": "MLA-2026-0001", "student_name": "Amina Otieno", "level": "Beginner",
           "goal": "Build machine learning models"}


def test_lesson_context_knows_path_module_and_lesson():
    lesson = cm.get_lesson("ml-03-02")
    ctx = ai_instructor.lesson_context(lesson, {"ml-01-01", "ml-02-01"})
    assert ctx["path_title"] == "Machine Learning"
    assert ctx["module_number"] == 3 and ctx["module_title"] == "Encoding"
    assert ctx["module_count"] == len(cm.get_path("machine_learning")["modules"])
    assert ctx["lesson_title"] == "One-Hot Encoding"
    assert ctx["lesson_number"] == 5 and ctx["lesson_status"] == "in progress"
    assert ctx["path_progress"] == "2/14 lessons completed"
    assert ctx["earlier_lessons"][-1] == "Label Encoding"
    assert ctx["later_lessons"][0] == "Mapping Categories Manually"


def test_system_prompt_carries_context_and_alignment_rules():
    lesson = cm.get_lesson("ml-07-01")
    prompt = ai_instructor.build_system_prompt(lesson, LEARNER, {"ml-07-01"})
    for expected in ("Learning path: Machine Learning", "Module 7 of 11: Overfitting",
                     "Overfitting & Underfitting [completed]", lesson["objective"],
                     "LESSON ALIGNMENT RULES", "ASK FIRST", "Amina Otieno",
                     "Build machine learning models", "PolynomialFeatures"):
        assert expected in prompt, expected
    assert "Ridge Regression (L2)" in prompt  # next lesson named for the hand-off


def test_first_and_last_lessons_have_sensible_neighbours():
    first = ai_instructor.build_system_prompt(cm.path_lessons("python_foundations")[0], LEARNER)
    assert "none (first lesson)" in first
    last = ai_instructor.build_system_prompt(cm.path_lessons("ai_engineering")[-1], LEARNER)
    assert "none (last lesson)" in last and "the next learning path" in last


def test_history_is_capped():
    msgs = ai_instructor.build_messages([{"role": "user", "content": "hi"}] * 50,
                                        cm.get_lesson("ml-01-01"), LEARNER)
    assert msgs[0]["role"] == "system"
    assert len(msgs) == 1 + ai_instructor.MAX_HISTORY_MESSAGES


def test_welcome_message_names_the_lesson():
    msg = ai_instructor.welcome_message(cm.get_lesson("ml-05-01"), LEARNER)
    assert "Amina" in msg and "Module 5: Train-Test Split" in msg
    assert "Splitting Data the Right Way" in msg


def test_offline_reply_stays_on_the_current_lesson():
    lesson = cm.get_lesson("ml-03-02")
    reply = "".join(ai_instructor.stream_reply(
        [{"role": "user", "content": "What is overfitting?"}], lesson, LEARNER))
    assert "Overfitting & Underfitting" in reply          # notices the off-lesson question...
    assert "let's stay with **One-Hot Encoding**" in reply  # ...but keeps the focus
    assert "I DO" in reply and "WE DO" in reply and "YOU DO" in reply


def test_openai_receives_lesson_context(monkeypatch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))])
        return iter([chunk])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(ai_instructor, "get_client", lambda: fake)
    lesson = cm.get_lesson("ml-10-01")
    out = "".join(ai_instructor.stream_reply([{"role": "user", "content": "hi"}], lesson, LEARNER))
    assert out == "Hello"
    system = calls[0]["messages"][0]["content"]
    assert "Logistic Regression for Classification" in system and calls[0]["stream"] is True


def test_openai_failure_is_friendly(monkeypatch):
    def create(**_):
        raise TimeoutError("slow")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(ai_instructor, "get_client", lambda: fake)
    status: dict = {}
    lesson = cm.get_lesson("ml-01-01")
    out = "".join(ai_instructor.stream_reply([{"role": "user", "content": "hi"}], lesson, LEARNER,
                                             status=status))
    assert "temporarily unavailable (Request timed out: OpenAI" in out   # notice, not an error
    assert lesson["title"] in out and "WE DO" in out                      # the lesson is still taught
    assert status["error"].category == "timeout" and status["error"].retryable

"""AI resilience: error classification, AI health check, fallback mentor, retry, logging.

OpenAI failures are produced by the real OpenAI SDK talking to an httpx
MockTransport that returns the provider's actual error bodies and headers.
"""

from __future__ import annotations

import logging

import httpx
import pytest
from openai import OpenAI

from database import diagnostics as dx
from services import ai_instructor, openai_client
from services import curriculum_manager as cm
from services import dataset_generator as dg
from services import dataset_guidance as guide
from services import dataset_profiler as dp
from services import notebook_reviewer as nr
from services.ai_errors import describe_ai_error, redact

MODEL = "gpt-4o-mini"
QUOTA = (429, {"error": {"message": "You exceeded your current quota, please check your plan and billing "
                         "details.", "type": "insufficient_quota", "param": None, "code": "insufficient_quota"}},
         {"x-request-id": "req_quota"})
RPM = (429, {"error": {"message": "Rate limit reached for gpt-4o-mini on requests per min (RPM): Limit 3, "
                       "Used 3, Requested 1.", "type": "requests", "param": None, "code": "rate_limit_exceeded"}},
       {"retry-after": "20", "x-ratelimit-limit-requests": "3", "x-ratelimit-remaining-requests": "0"})
BAD_KEY = (401, {"error": {"message": "Incorrect API key provided: sk-proj-abcdEFGHijklMNOP. You can find "
                           "your API key at https://platform.openai.com/account/api-keys.",
                           "type": "invalid_request_error", "param": None, "code": "invalid_api_key"}}, {})
NO_MODEL = (404, {"error": {"message": "The model `gpt-9` does not exist or you do not have access to it.",
                            "type": "invalid_request_error", "param": None, "code": "model_not_found"}}, {})
SERVER = (503, {"error": {"message": "The server is overloaded.", "type": "server_error", "code": None}}, {})


def openai_with(chat: tuple | None = None, models: tuple | None = None, ok_headers: dict | None = None):
    """A real OpenAI client whose HTTP responses are scripted."""
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/chat/completions"):
            if chat:
                status, body, headers = chat
                return httpx.Response(status, json=body, headers=headers)
            return httpx.Response(200, headers=ok_headers or {}, json={
                "id": "c1", "object": "chat.completion", "created": 0, "model": MODEL,
                "choices": [{"index": 0, "finish_reason": "length",
                             "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1, "total_tokens": 12}})
        if models:
            status, body, headers = models
            return httpx.Response(status, json=body, headers=headers)
        if path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": MODEL, "object": "model", "created": 0, "owned_by": "system"}]})
        return httpx.Response(200, json={"id": MODEL, "object": "model", "created": 0, "owned_by": "system"})

    return OpenAI(api_key="sk-proj-test", max_retries=0,
                  http_client=httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.fixture
def use_openai(monkeypatch):
    def install(client: OpenAI) -> None:
        monkeypatch.setattr(openai_client, "get_api_key", lambda: "sk-proj-test")
        monkeypatch.setattr(openai_client, "get_client", lambda: client)
        monkeypatch.setattr(ai_instructor, "get_client", lambda: client)
        monkeypatch.setattr(nr, "get_client", lambda: client)
    return install


def _raise(client: OpenAI) -> Exception:
    try:
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}])
    except Exception as exc:
        return exc
    raise AssertionError("expected an error")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_quota_exhausted_is_not_retryable() -> None:
    info = describe_ai_error(_raise(openai_with(chat=QUOTA)), MODEL)
    assert (info.provider, info.model, info.exc_type) == ("OpenAI", MODEL, "RateLimitError")
    assert info.category == "quota_exhausted" and info.code == "insufficient_quota" and info.status == "429"
    assert not info.retryable and "Billing" in info.recommendation
    assert any("monthly spend limit" in c for c in info.causes) and info.request_id == "req_quota"


def test_rate_limit_is_retryable_with_wait_time() -> None:
    info = describe_ai_error(_raise(openai_with(chat=RPM)), MODEL)
    assert info.category == "rate_limited" and info.retryable and info.retry_after_s == 20
    assert info.rate_limits["x-ratelimit-remaining-requests"] == "0"
    assert "about 20 seconds" in info.retry_text()
    assert any("Requests per minute" in c for c in info.causes)


@pytest.mark.parametrize("scripted, category, retryable", [
    (BAD_KEY, "auth", False), (NO_MODEL, "model_not_found", False), (SERVER, "server", True)])
def test_other_categories(scripted, category, retryable) -> None:
    info = describe_ai_error(_raise(openai_with(chat=scripted)), MODEL)
    assert info.category == category and info.retryable is retryable


def test_connection_error() -> None:
    client = OpenAI(api_key="sk-x", max_retries=0, http_client=httpx.Client(
        transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("dns")))))
    info = describe_ai_error(_raise(client), MODEL)
    assert info.category == "connection" and info.retryable


def test_keys_are_redacted() -> None:
    info = describe_ai_error(_raise(openai_with(chat=BAD_KEY)), MODEL)
    assert "abcdEFGHijklMNOP" not in info.message and "sk-pr***" in info.message
    assert redact("key sk-proj-SECRETSECRET end") == "key sk-pr*** end"


# ---------------------------------------------------------------------------
# AI health check (System Diagnostics)
# ---------------------------------------------------------------------------

def test_health_check_all_green(use_openai) -> None:
    use_openai(openai_with(ok_headers={"x-ratelimit-limit-requests": "500",
                                       "x-ratelimit-remaining-requests": "499"}))
    checks = {c.name: c for c in dx.check_ai()}
    assert [c for c in dx.AI_CHECKS if checks[c].status != dx.PASS] == []
    assert "project key" in checks["Provider and key"].detail
    assert "499 of 500" in checks["Completion test"].detail and "12 tokens" in checks["Completion test"].detail


def test_health_check_detects_exhausted_quota_that_model_lookup_misses(use_openai) -> None:
    use_openai(openai_with(chat=QUOTA))
    checks = {c.name: c for c in dx.check_ai()}
    assert checks["API reachable"].status == dx.PASS and checks["Model reachable"].status == dx.PASS
    completion = checks["Completion test"]
    assert completion.status == dx.FAIL and completion.detail.startswith("Quota exhausted: RateLimitError")
    assert "insufficient_quota" in completion.detail and "Retrying will not help" in completion.fix


def test_health_check_model_not_reachable(use_openai) -> None:
    use_openai(openai_with(models=NO_MODEL))
    checks = {c.name: c for c in dx.check_ai()}
    assert checks["API reachable"].status == dx.FAIL      # the models list fails too in this script
    assert checks["Completion test"].status == dx.SKIP


# ---------------------------------------------------------------------------
# Fallback mentor and retry
# ---------------------------------------------------------------------------

@pytest.fixture
def wash_profile() -> dict:
    ds = dg.generate_dataset("WASH", "Advanced", 600, seed=5)
    return dp.profile_dataset(dp.read_dataset("wash.csv", dg.to_csv_bytes(ds)), "wash.csv")


def test_instructor_falls_back_to_dataset_guidance(use_openai, wash_profile) -> None:
    use_openai(openai_with(chat=QUOTA))
    status: dict = {}
    history = [{"role": "user", "content": "How should I clean water_source and minutes_to_water_round_trip?"}]
    reply = "".join(ai_instructor.stream_reply(history, cm.get_lesson("ml-02-01"), None, set(),
                                               {"profile": wash_profile, "stage": 2}, status=status))
    assert "temporarily unavailable (Quota exhausted: OpenAI gpt-4o-mini)" in reply
    assert "### About the columns you asked about" in reply and "`water_source`" in reply
    assert "### Suggested cleaning actions" in reply and "Step 3 of 8: Missing values" in reply
    assert status["error"].category == "quota_exhausted"


def test_instructor_falls_back_to_lesson_without_dataset(use_openai) -> None:
    use_openai(openai_with(chat=RPM))
    status: dict = {}
    lesson = cm.get_lesson("ml-03-02")
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "explain"}], lesson,
                                               status=status))
    assert "You can retry in about 20 seconds" in reply and lesson["guided_example"][:30] in reply


def test_fallback_replies_are_not_sent_back_to_the_model() -> None:
    lesson = cm.get_lesson("ml-03-02")
    history = [{"role": "user", "content": "q1"},
               {"role": "assistant", "content": "LOCAL GUIDANCE", "fallback": True},
               {"role": "user", "content": "q1"}]
    sent = ai_instructor.build_messages(history, lesson)
    assert all(m["content"] != "LOCAL GUIDANCE" for m in sent)


def test_successful_stream_requests_usage(use_openai) -> None:
    calls = []

    class Fake:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                @staticmethod
                def create(**kwargs):
                    calls.append(kwargs)
                    return iter([])

    use_openai(Fake())
    status: dict = {}
    "".join(ai_instructor.stream_reply([{"role": "user", "content": "x"}], cm.get_lesson("ml-03-02"),
                                       status=status))
    assert calls[0]["stream_options"] == {"include_usage": True} and "error" not in status


def test_notebook_review_falls_back_to_static_analysis(use_openai) -> None:
    from pathlib import Path

    use_openai(openai_with(chat=QUOTA))
    sample = (Path(__file__).resolve().parent.parent / "assets" / "sample_notebook.ipynb").read_bytes()
    report = nr.review_notebook(nr.parse_notebook(sample))
    assert report["mode"] == "offline" and report["ai_error"]["category"] == "quota_exhausted"
    assert "static analysis" in report["note"] and report["score"] > 0


# ---------------------------------------------------------------------------
# Local analysis engine
# ---------------------------------------------------------------------------

def test_column_explanations_cover_every_kind(wash_profile) -> None:
    for col in wash_profile["column_profiles"]:
        text = guide.column_explanation(col, wash_profile)
        assert len(text) > 20
    explain = {c["name"]: guide.column_explanation(c, wash_profile) for c in wash_profile["column_profiles"]}
    assert "exclude it from model features" in explain["household_id"]
    assert "one-hot" in explain["water_source"] and "Likely target" in explain["child_diarrhoea_2wks"]


def test_cleaning_plan_is_prioritised_and_runnable(wash_profile) -> None:
    import numpy as np
    import pandas as pd

    plan = guide.cleaning_suggestions(wash_profile)
    priorities = [s["priority"] for s in plan]
    assert priorities == sorted(priorities, key=guide.PRIORITY_ORDER.get)
    assert plan[0]["issue"].endswith("duplicate rows")
    df = dg.generate_dataset("WASH", "Advanced", 600, seed=5).df.copy()
    scope = {"pd": pd, "np": np, "df": df}
    for s in plan:
        exec(s["code"], scope)  # every suggestion runs on the learner's data, in order
    cleaned = scope["df"]
    assert cleaned.duplicated(subset=["household_id"]).sum() == 0


# ---------------------------------------------------------------------------
# Debug logging
# ---------------------------------------------------------------------------

def test_debug_logging_includes_details_without_secrets(use_openai, monkeypatch, caplog) -> None:
    monkeypatch.setenv("DEBUG_MODE", "true")
    use_openai(openai_with(chat=BAD_KEY))
    with caplog.at_level(logging.INFO, logger="ml_mentor_ai.ai"):
        "".join(ai_instructor.stream_reply([{"role": "user", "content": "hello there"}],
                                           cm.get_lesson("ml-03-02"), status={}))
    text = caplog.text
    assert "AI debug instructor.chat" in text and "model=gpt-4o-mini" in text
    assert "exc=AuthenticationError" in text and "prompt_tokens~" in text and "max_tokens=900" in text
    assert "abcdEFGHijklMNOP" not in text


def test_no_debug_details_when_debug_is_off(use_openai, monkeypatch, caplog) -> None:
    monkeypatch.delenv("DEBUG_MODE", raising=False)
    use_openai(openai_with(chat=QUOTA))
    with caplog.at_level(logging.INFO, logger="ml_mentor_ai.ai"):
        "".join(ai_instructor.stream_reply([{"role": "user", "content": "x"}], cm.get_lesson("ml-03-02"),
                                           status={}))
    assert "AI call instructor.chat failed" in caplog.text and "AI debug" not in caplog.text

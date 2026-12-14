"""AI gateway: offline-first default, failover across providers, recovery, budget, and learner safety.

Provider calls go through the real OpenAI SDK (the protocol all external providers speak) to an
httpx MockTransport that returns each provider's scripted responses, including streamed ones.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

from database import diagnostics as dx
from database import models
from services import ai_instructor
from services import curriculum_manager as cm
from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import notebook_reviewer as nr
from services.ai_gateway import GenerateRequest, gateway
from services.ai_gateway import cost_tracker as ct
from services.ai_gateway import provider_factory as pf
from services.ai_gateway.health_monitor import DEGRADED_SECONDS, LONG_COOLDOWN, monitor
from services.ai_gateway.offline_provider import mentor_reply

ROOT = Path(__file__).resolve().parent.parent
QUOTA = (429, {"error": {"message": "You exceeded your current quota, please check your plan and billing details.",
                         "type": "insufficient_quota", "code": "insufficient_quota"}}, {})
RATE = (429, {"error": {"message": "Rate limit reached.", "type": "requests", "code": "rate_limit_exceeded"}},
        {"retry-after": "20"})
UNAVAILABLE = (503, {"error": {"message": "Service unavailable.", "type": "server_error", "code": None}}, {})
TIMEOUT, CONNECTION = "timeout", "connection"


class Scripted:
    """A real OpenAI SDK client whose HTTP replies follow a script; counts the calls."""

    def __init__(self, failure: tuple | str | None = None, text: str = "Answer from the provider.",
                 fail_mid_stream: bool = False) -> None:
        self.failure, self.text, self.fail_mid_stream, self.calls = failure, text, fail_mid_stream, 0
        self.client = OpenAI(api_key="test", base_url="https://provider.test/v1", max_retries=0,
                             http_client=httpx.Client(transport=httpx.MockTransport(self._handle)))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.failure == TIMEOUT:
            raise httpx.ReadTimeout("timed out", request=request)
        if self.failure == CONNECTION:
            raise httpx.ConnectError("name resolution failed", request=request)
        if self.failure:
            status, body, headers = self.failure
            return httpx.Response(status, json=body, headers=headers)
        body = json.loads(request.content)
        if body.get("stream"):
            parts = [self.text[:10], self.text[10:]]
            events = [{"id": "s", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                       "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in parts]
            events.append({"id": "s", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                           "choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 10,
                                                    "total_tokens": 50}})
            sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events[:1 if self.fail_mid_stream else None])
            if self.fail_mid_stream:
                sse += "data: {not json\n\n"
            return httpx.Response(200, text=sse + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": self.text}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50}})


@pytest.fixture
def providers(use_provider):
    """providers(openai=Scripted(...), openrouter=..., gemini=..., mode="AUTO"): configure and script providers."""
    def install(mode: str = "AUTO", **scripted: Scripted) -> dict[str, Scripted]:
        for key, fake in scripted.items():
            use_provider(fake.client, key, mode)
        pf.set_override(mode)
        return scripted
    return install


def _request(offline_text: str = "Offline guidance.") -> GenerateRequest:
    return GenerateRequest("test.op", [{"role": "user", "content": "How should I handle missing values?"}],
                           offline=lambda: offline_text, max_tokens=50)


@pytest.fixture
def clock(monkeypatch):
    """Control the health monitor's clock: clock.advance(seconds)."""
    class Clock:
        now = 1_000_000.0

        def advance(self, seconds: float) -> None:
            self.now += seconds
    c = Clock()
    monkeypatch.setattr(monitor, "_clock", lambda: c.now)
    return c


# ---------------------------------------------------------------------------
# Offline-first pilot policy
# ---------------------------------------------------------------------------

def test_default_is_offline_only_even_with_every_provider_configured(providers) -> None:
    fakes = providers(openai=Scripted(), openrouter=Scripted(), gemini=Scripted())
    pf.set_override(None)                                   # no administrator choice: the default applies
    assert pf.configured_mode() == (pf.OFFLINE_ONLY, "default")
    response = gateway.generate(_request())
    assert response.offline and response.text == "Offline guidance."
    assert sum(f.calls for f in fakes.values()) == 0        # no external call at all


def test_invalid_or_missing_mode_falls_back_to_offline_only(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER_MODE", "auto")
    assert pf.configured_mode() == ("AUTO", "AI_PROVIDER_MODE")
    monkeypatch.setenv("AI_PROVIDER_MODE", "EVERYTHING")
    assert pf.configured_mode() == (pf.OFFLINE_ONLY, "default")
    with pytest.raises(ValueError):
        pf.set_override("EVERYTHING")


def test_full_journey_without_any_key() -> None:
    """No OPENAI_API_KEY: the instructor, dataset mentor and reviewer all answer usefully."""
    lesson = cm.get_lesson("ml-03-02")
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "Explain encoding"}], lesson))
    assert "One-Hot Encoding" in reply and "YOU DO" in reply
    report = nr.review_notebook(nr.parse_notebook(Path(ROOT / "assets" / "sample_notebook.ipynb").read_bytes()))
    assert report["mode"] == "offline" and report["score"] > 0
    assert gateway.mode().effective == pf.OFFLINE_ONLY


# ---------------------------------------------------------------------------
# Failover
# ---------------------------------------------------------------------------

def test_openai_quota_exhausted_fails_over_to_openrouter(providers) -> None:
    fakes = providers(openai=Scripted(QUOTA), openrouter=Scripted(text="From the next provider."))
    response = gateway.generate(_request())
    assert response.text == "From the next provider." and response.provider == "openrouter" and not response.offline
    assert response.attempts == [{"provider": "OpenAI", "model": "openai-test-model", "category": "quota_exhausted"}]
    gateway.generate(_request())                            # OpenAI is now paused: not called again
    assert fakes["openai"].calls == 1 and fakes["openrouter"].calls == 2
    health = {h["key"]: h for h in gateway.provider_health()}
    assert health["openai"]["state"] == "red" and health["openrouter"]["state"] == "green"


@pytest.mark.parametrize("first, second", [(RATE, UNAVAILABLE), (TIMEOUT, CONNECTION), (UNAVAILABLE, QUOTA)])
def test_failover_reaches_gemini(providers, first, second) -> None:
    providers(openai=Scripted(first), openrouter=Scripted(second), gemini=Scripted(text="Gemini answered."))
    response = gateway.generate(_request())
    assert response.provider == "gemini" and response.text == "Gemini answered."
    assert [a["provider"] for a in response.attempts] == ["OpenAI", "OpenRouter"]


def test_every_provider_failing_falls_back_offline_and_switches_mode(providers) -> None:
    fakes = providers(openai=Scripted(QUOTA), openrouter=Scripted(TIMEOUT), gemini=Scripted(UNAVAILABLE))
    response = gateway.generate(_request("Your dataset has 23% missing values in income_kes."))
    assert response.offline and response.text.startswith("Your dataset has 23% missing")
    state = gateway.mode()
    assert state.configured == "AUTO" and state.effective == pf.OFFLINE_ONLY and "every external provider failed" in state.reason
    calls = sum(f.calls for f in fakes.values())
    gateway.generate(_request())                            # degraded: no external calls
    assert sum(f.calls for f in fakes.values()) == calls


def test_unconfigured_providers_are_skipped(providers, monkeypatch) -> None:
    fakes = providers(gemini=Scripted(text="Only Gemini is configured."))
    assert gateway.generate(_request()).provider == "gemini"
    monkeypatch.setenv("OPENROUTER_API_KEY", "key-without-model")   # no OPENROUTER_MODEL: never guessed
    assert not pf.provider("openrouter").enabled() and pf.provider("openrouter").missing_config() == ["OPENROUTER_MODEL"]
    assert fakes["gemini"].calls == 1


def test_single_provider_modes_end_with_the_offline_mentor(providers) -> None:
    fakes = providers(mode="OPENROUTER_ONLY", openai=Scripted(), openrouter=Scripted(QUOTA))
    response = gateway.generate(_request())
    assert response.offline and fakes["openai"].calls == 0 and fakes["openrouter"].calls == 1
    assert [p.key for p in pf.chain("GEMINI_ONLY")] == ["gemini", "offline"]


def test_provider_recovers_after_its_cooldown(providers, clock) -> None:
    fakes = providers(openai=Scripted(QUOTA), openrouter=Scripted(QUOTA))
    assert gateway.generate(_request()).offline
    clock.advance(DEGRADED_SECONDS + 1)
    assert gateway.mode().effective == pf.OFFLINE_ONLY      # providers still paused (quota: long cooldown)
    clock.advance(LONG_COOLDOWN)
    fakes["openai"].failure = None                          # billing fixed
    assert gateway.mode().effective == "AUTO"
    response = gateway.generate(_request())
    assert response.provider == "openai" and not response.offline
    assert {h["key"]: h["state"] for h in gateway.provider_health()}["openai"] == "green"


def test_rate_limit_cooldown_follows_retry_after(providers, clock) -> None:
    fakes = providers(openai=Scripted(RATE), openrouter=Scripted(text="ok"))
    gateway.generate(_request())
    assert 19 <= monitor.cooldown_left("openai") <= 20
    clock.advance(21)
    fakes["openai"].failure = None
    assert gateway.generate(_request()).provider == "openai"


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def test_stream_fails_over_before_the_first_chunk(providers) -> None:
    providers(openai=Scripted(QUOTA), openrouter=Scripted(text="Streamed by the next provider."))
    assert "".join(gateway.stream(_request())) == "Streamed by the next provider."


def test_stream_interrupted_midway_finishes_with_offline_guidance(providers) -> None:
    providers(openai=Scripted(fail_mid_stream=True, text="Partial answer that breaks"))
    out = "".join(gateway.stream(_request("Offline guidance.")))
    assert out.startswith("Partial an") and out.endswith("Offline guidance.") and "error" not in out.lower()


def test_instructor_never_shows_provider_errors(providers) -> None:
    providers(openai=Scripted(QUOTA), openrouter=Scripted(TIMEOUT), gemini=Scripted(UNAVAILABLE))
    ds = dg.generate_dataset("WASH", "Intermediate", 400, seed=3)
    profile = dp.profile_dataset(dp.read_dataset("wash.csv", dg.to_csv_bytes(ds)), "wash.csv")
    out = "".join(ai_instructor.stream_reply([{"role": "user", "content": "How do I clean missing values?"}],
                                             cm.get_lesson("ml-03-02"), None, set(), {"profile": profile, "stage": 2}))
    for word in ("quota", "RateLimit", "OpenAI", "OpenRouter", "Gemini", "API", "unavailable", "timed out"):
        assert word not in out
    assert "### Suggested cleaning actions" in out and "### Your project coach" in out


# ---------------------------------------------------------------------------
# Cost protection
# ---------------------------------------------------------------------------

def test_budget_warning_then_automatic_offline(providers, monkeypatch) -> None:
    fakes = providers(openai=Scripted())
    monkeypatch.setenv("MONTHLY_AI_BUDGET", "1.00")
    monkeypatch.setenv("AI_COST_PER_1K_TOKENS", "17")       # 50 tokens = 0.85 USD a call
    gateway.generate(_request())
    status = ct.tracker.status()
    assert status["level"] == ct.WARNING and status["pct"] == 85.0
    assert gateway.mode().effective == "AUTO"
    ct.tracker._read_at = 0                                 # re-read spend from ai_usage
    gateway.generate(_request())                            # 1.70 USD: over budget
    assert ct.tracker.status()["level"] == ct.EXHAUSTED
    state = gateway.mode()
    assert state.effective == pf.OFFLINE_ONLY and state.reason == "monthly AI budget reached"
    assert gateway.generate(_request()).offline and fakes["openai"].calls == 2


def test_usage_is_recorded_without_learner_data(providers) -> None:
    providers(openai=Scripted())
    gateway.generate(_request())
    rows = models.get_client().table("ai_usage").select("*").execute().data
    assert len(rows) == 1 and rows[0]["provider"] == "openai" and rows[0]["prompt_tokens"] == 40
    assert rows[0]["estimated_cost"] == pytest.approx(0.0001)
    assert not {"student_id", "prompt", "messages"} & set(rows[0])


def test_spend_survives_a_restart(providers, monkeypatch) -> None:
    providers(openai=Scripted())
    monkeypatch.setenv("AI_COST_PER_1K_TOKENS", "2")
    gateway.generate(_request())
    ct.tracker.reset()                                      # a new server process
    assert ct.tracker.spent() == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Configuration, diagnostics, architecture
# ---------------------------------------------------------------------------

def test_provider_endpoints_and_placeholder_keys(monkeypatch) -> None:
    assert str(pf.provider("openrouter").url()) == "https://openrouter.ai/api/v1"
    assert "generativelanguage.googleapis.com/v1beta/openai" in str(pf.provider("gemini").url())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-your-key-here")
    assert not pf.provider("openai").enabled()
    monkeypatch.setenv("LOCAL_MODEL_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LOCAL_MODEL", "llama")
    assert pf.provider("local").enabled() and ct.rate("local") == 0.0


def test_live_provider_test_is_only_for_administrators(providers) -> None:
    fakes = providers(openai=Scripted(QUOTA), openrouter=Scripted())
    passive = {c.name: c for c in dx.check_ai()}
    assert sum(f.calls for f in fakes.values()) == 0 and passive["OpenAI"].status == dx.SKIP
    live = {c.name: c for c in dx.check_ai(test_external=True)}
    assert live["OpenAI"].status == dx.FAIL and "Quota exhausted" in live["OpenAI"].detail
    assert live["OpenRouter"].status == dx.PASS


def test_no_module_outside_the_gateway_imports_openai() -> None:
    offenders = []
    for path in [ROOT / "app.py", *ROOT.glob("components/*.py"), *ROOT.glob("pages/*.py"),
                 *ROOT.glob("services/*.py"), *ROOT.glob("database/*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(n == "openai" or n.startswith("openai.") for n in names):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_learner_pages_never_mention_provider_configuration() -> None:
    for path in [*ROOT.glob("pages/*.py"), ROOT / "components" / "ui.py",
                 ROOT / "services" / "ai_instructor.py", ROOT / "services" / "dataset_mentor.py"]:
        text = path.read_text(encoding="utf-8")
        assert "OPENAI_API_KEY" not in text and "Offline AI mode" not in text, path.name


def test_offline_mentor_uses_the_learners_project() -> None:
    ds = dg.generate_dataset("WASH", "Intermediate", 500, seed=9)
    profile = dp.profile_dataset(dp.read_dataset("wash.csv", dg.to_csv_bytes(ds)), "wash.csv")
    reply = mentor_reply("What should I do about missing values?", cm.get_lesson("ml-03-02"),
                         {"profile": profile, "stage": 2})
    missing = max((c for c in profile["column_profiles"] if c["missing"]), key=lambda c: c["missing_pct"])
    assert f"`{missing['name']}`" in reply and "%" in reply           # names the column and its numbers
    assert "**Where you are:** Dataset Understanding" in reply         # the roadmap stage


# ---------------------------------------------------------------------------
# Edge cases: nothing may ever reach the learner as an error
# ---------------------------------------------------------------------------

def test_offline_answer_that_crashes_still_gives_useful_text() -> None:
    def broken() -> str:
        raise KeyError("profile")
    response = gateway.generate(GenerateRequest("test.op", [], offline=broken))
    assert response.offline and "project roadmap" in response.text
    assert "project roadmap" in "".join(gateway.stream(GenerateRequest("test.op", [], offline=lambda: "  ")))


def test_empty_provider_answers_fail_over(providers) -> None:
    providers(openai=Scripted(text=""), openrouter=Scripted(text="Real answer."))
    assert gateway.generate(_request()).provider == "openrouter"
    monitor.reset()
    assert "".join(gateway.stream(_request())) == "Real answer."


def test_reviewer_ignores_answers_that_are_not_json(providers) -> None:
    providers(openai=Scripted(text="This is not JSON"))
    report = nr.review_notebook(nr.parse_notebook(Path(ROOT / "assets" / "sample_notebook.ipynb").read_bytes()))
    assert report["mode"] == "offline" and "ai_error" not in report
    providers(openai=Scripted(text="[1, 2]"))
    assert nr.review_notebook(nr.parse_notebook(Path(ROOT / "assets" / "sample_notebook.ipynb").read_bytes()))[
        "mode"] == "offline"


def test_debug_logging_has_details_but_no_secrets(providers, monkeypatch, caplog) -> None:
    import logging

    monkeypatch.setenv("DEBUG_MODE", "true")
    providers(openai=Scripted((401, {"error": {"message": "Incorrect API key provided: sk-proj-abcdEFGHijklMNOP.",
                                               "type": "invalid_request_error", "code": "invalid_api_key"}}, {})))
    with caplog.at_level(logging.INFO, logger="ml_mentor_ai.ai"):
        gateway.generate(_request())
    assert "failed on OpenAI openai-test-model" in caplog.text and "AuthenticationError (auth)" in caplog.text
    assert "AI debug OpenAI: status=401 code=invalid_api_key" in caplog.text
    assert "abcdEFGHijklMNOP" not in caplog.text


def test_mode_reason_when_no_provider_is_configured() -> None:
    pf.set_override("AUTO")
    state = gateway.mode()
    assert state.effective == pf.OFFLINE_ONLY and state.reason == "no provider of AUTO is configured"
    assert gateway.generate(_request()).offline


def test_cost_settings_are_validated(monkeypatch) -> None:
    monkeypatch.setenv("MONTHLY_AI_BUDGET", "plenty")
    monkeypatch.setenv("AI_COST_PER_1K_TOKENS", "cheap")
    assert ct.budget() is None and ct.rate("openai") == ct.DEFAULT_COST_PER_1K
    monkeypatch.setenv("OPENROUTER_COST_PER_1K_TOKENS", "0.5")
    assert ct.rate("openrouter") == 0.5 and ct.estimate("openrouter", 2000) == 1.0
    monkeypatch.setenv("MONTHLY_AI_BUDGET", "0")
    assert ct.tracker.status()["level"] == ct.EXHAUSTED            # a zero budget means no external AI


def test_cost_tracking_without_the_usage_table(providers, monkeypatch) -> None:
    providers(openai=Scripted())
    monkeypatch.setenv("AI_COST_PER_1K_TOKENS", "2")
    models.set_unavailable_tables(["ai_usage"])                     # migration 007 not applied yet
    gateway.generate(_request())
    assert ct.tracker.spent() == pytest.approx(0.1)                 # counted in memory
    from database import ai_usage_store

    def broken():
        raise ConnectionError("database down")
    models.set_unavailable_tables([])
    monkeypatch.setattr(ai_usage_store, "get_client", broken)
    assert models.record_usage({"provider": "openai"}) is False and models.spend_since("2026-01-01") is None
    gateway.generate(_request())                                    # a broken database never interrupts


def test_spend_resets_at_the_start_of_a_month(monkeypatch) -> None:
    from datetime import datetime, timezone

    ct.tracker.record("openai", "m", "op", 500, 500, 10, True)
    assert ct.tracker.spent() > 0
    monkeypatch.setattr(ct, "month_start", lambda now=None: datetime(2099, 1, 1, tzinfo=timezone.utc))
    ct.tracker._read_at = 0
    assert ct.tracker.spent() == 0


def test_provider_interface_and_client_construction() -> None:
    from services.ai_gateway.provider_base import Provider, _client

    base = Provider()
    for call in (base.enabled, base.model, base.missing_config):
        with pytest.raises(NotImplementedError):
            call()
    for call in (base.complete, base.stream):
        with pytest.raises(NotImplementedError):
            call(_request())
    client = _client("k", "https://openrouter.ai/api/v1", 5.0)
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1") and client.max_retries == 0
    assert pf.provider("gemini").client() is pf.provider("gemini").client()   # cached


def test_degraded_state_can_be_cleared_by_an_administrator(providers) -> None:
    providers(openai=Scripted(UNAVAILABLE))
    gateway.generate(_request())
    assert monitor.degraded()[0]
    monitor.clear_degraded()
    assert not monitor.degraded()[0]


def test_cost_tracking_survives_a_failing_data_layer(monkeypatch) -> None:
    def broken(*_a, **_k):
        raise RuntimeError("data layer unavailable")
    monkeypatch.setattr(models, "record_usage", broken)
    monkeypatch.setattr(models, "spend_since", broken)
    assert ct.tracker.record("openai", "m", "op", 1000, 0, 5, True) == pytest.approx(0.002)
    ct.tracker._read_at = 0
    assert ct.tracker.spent() == pytest.approx(0.002)                # falls back to this process's count


def test_offline_provider_streams_and_coaches_at_every_stage() -> None:
    from services import decision_journal as dj
    from services.ai_gateway.offline_provider import OfflineProvider, _coaching_section

    assert list(OfflineProvider().stream(GenerateRequest("op", [], offline=lambda: "Hi")))[0] == "Hi"
    ds = dg.generate_dataset("WASH", "Intermediate", 300, seed=2)
    df = dp.read_dataset("wash.csv", dg.to_csv_bytes(ds))
    profile = dp.profile_dataset(df, "wash.csv")
    strong = ("water_source has 5 categories with no order, so one-hot avoids a false ranking; I rejected ordinal "
              "encoding and expect the model to treat each source separately, which I will check in the test score.")
    decisions = [{"id": 1, "upload_id": 1, "decision_type": "target", "subject": "", "choice": "child_diarrhoea_2wks",
                  "reason": strong, "outcome": "",
                  "details": dj.make_details("target", "", "child_diarrhoea_2wks", df, profile, []),
                  "created_at": "2026-12-14T10:00:00"}]
    text = _coaching_section(profile, decisions, [])
    assert "**Where you are:**" in text and "**Biggest gain for your project:**" in text
    assert "no question about columns" not in mentor_reply("no question about columns", cm.get_lesson("ml-03-02"),
                                                           {"profile": profile, "stage": 0, "decisions": decisions})


def test_local_replies_are_never_sent_to_a_model(providers) -> None:
    meta: dict = {}
    lesson = cm.get_lesson("ml-03-02")
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "hi"}], lesson, meta=meta))
    assert meta["local"] is True
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": reply, "local": True},
               {"role": "user", "content": "and now?"}]
    sent = ai_instructor.build_messages(history, lesson)
    assert [m["role"] for m in sent] == ["system", "user", "user"]
    providers(openai=Scripted(text="From the model."))
    meta = {}
    assert "".join(ai_instructor.stream_reply(history, lesson, meta=meta)) == "From the model."
    assert meta["local"] is False

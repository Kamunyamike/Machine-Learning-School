"""Pilot configuration: FREE_ONLY with OpenRouter (free model), then NVIDIA, then the Offline Mentor.

Only OpenRouter and NVIDIA are configured, as in the pilot secrets. OpenAI has a key too, to prove that
FREE_ONLY never calls it. Groq and the other optional channels have no credentials. Provider calls go
through the real OpenAI SDK to scripted HTTP replies (test_ai_gateway.Scripted).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from database import diagnostics as dx
from services import ai_instructor
from services import curriculum_manager as cm
from services import notebook_reviewer as nr
from services import release_check
from services.ai_gateway import GenerateRequest, ModeState, gateway
from services.ai_gateway import cost_tracker as ct
from services.ai_gateway import provider_factory as pf
from services.ai_gateway.health_monitor import LONG_COOLDOWN, monitor
from test_ai_gateway import CONNECTION, QUOTA, RATE, TIMEOUT, UNAVAILABLE, Scripted

ROOT = Path(__file__).resolve().parent.parent
FREE_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
NVIDIA_MODEL = "meta/llama-3.3-70b-instruct"
PAYMENT = (402, {"error": {"message": "Insufficient credits. Add more using https://openrouter.ai/credits",
                           "code": 402}}, {})
PROVIDER_WORDS = ("OpenRouter", "NVIDIA", "OpenAI", "429", "402", "503", "quota", "rate limit", "API key",
                  "error", "unavailable", "timed out")


@pytest.fixture
def pilot(providers, monkeypatch):
    """pilot(openrouter=Scripted(...), nvidia=Scripted(...)): the pilot secrets with scripted providers."""
    def install(openrouter: Scripted, nvidia: Scripted, order: str | None = None) -> dict[str, Scripted]:
        fakes = providers(mode=pf.FREE_ONLY, openai=Scripted(text="PAID OPENAI ANSWER"),
                          openrouter=openrouter, nvidia=nvidia)
        pf.set_override(None)                                    # no override: the FREE_ONLY default applies
        monkeypatch.setenv("AI_PROVIDER_MODE", "FREE_ONLY")
        monkeypatch.setenv("OPENROUTER_MODEL", FREE_MODEL)
        monkeypatch.delenv("NVIDIA_MODEL")                       # the recommended default is used
        if order is not None:
            monkeypatch.setenv("AI_FREE_CHANNELS", order)
        return fakes
    return install


def _request() -> GenerateRequest:
    return GenerateRequest("test.op", [{"role": "user", "content": "How should I handle missing values?"}],
                           offline=lambda: "Your dataset has 23% missing values in income_kes.", max_tokens=50)


def _texts(value: object) -> list[str]:
    """Every string value in a nested report (not its field names)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _texts(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _texts(v)]
    return []


def _chain() -> list[str]:
    return [p.name for p in pf.chain(pf.FREE_ONLY) if not p.external or p.enabled()]


@pytest.mark.parametrize("order", [None, "openrouter,nvidia", " OpenRouter , NVIDIA "])
def test_pilot_order_is_openrouter_then_nvidia_then_offline(pilot, order) -> None:
    pilot(Scripted(), Scripted(), order)
    assert pf.configured_mode() == (pf.FREE_ONLY, "AI_PROVIDER_MODE")
    assert _chain() == ["OpenRouter", "NVIDIA NIM", "Offline Mentor"]
    assert gateway.mode().effective == pf.FREE_ONLY and gateway.mode().reason == ""
    assert pf.provider("nvidia").model() == NVIDIA_MODEL


def test_openrouter_answers_first_and_openai_is_never_called(pilot) -> None:
    fakes = pilot(Scripted(text="From OpenRouter."), Scripted())
    response = gateway.generate(_request())
    assert (response.provider, response.model, response.text) == ("openrouter", FREE_MODEL, "From OpenRouter.")
    assert "".join(gateway.stream(_request())) == "From OpenRouter."
    assert fakes["openai"].calls == 0 and fakes["nvidia"].calls == 0
    assert ct.tracker.spent() == 0.0                             # free model: no estimated cost


@pytest.mark.parametrize("failure, category", [(QUOTA, "quota_exhausted"), (PAYMENT, "quota_exhausted"),
                                               (RATE, "rate_limited"), (UNAVAILABLE, "server"),
                                               (TIMEOUT, "timeout"), (CONNECTION, "connection")])
def test_openrouter_failure_moves_to_nvidia(pilot, failure, category) -> None:
    fakes = pilot(Scripted(failure), Scripted(text="From NVIDIA."))
    response = gateway.generate(_request())
    assert response.provider == "nvidia" and response.model == NVIDIA_MODEL and response.text == "From NVIDIA."
    assert response.attempts == [{"provider": "OpenRouter", "model": FREE_MODEL, "category": category}]
    assert "".join(gateway.stream(_request())) == "From NVIDIA."  # OpenRouter is paused: NVIDIA directly
    assert fakes["openrouter"].calls == 1 and fakes["openai"].calls == 0


@pytest.mark.parametrize("failure", [QUOTA, PAYMENT, RATE, UNAVAILABLE, TIMEOUT, CONNECTION])
def test_nvidia_failure_moves_to_the_offline_mentor(pilot, failure) -> None:
    fakes = pilot(Scripted(QUOTA), Scripted(failure))
    response = gateway.generate(_request())
    assert response.offline and response.provider == "offline"
    assert response.text == "Your dataset has 23% missing values in income_kes."
    assert [a["provider"] for a in response.attempts] == ["OpenRouter", "NVIDIA NIM"]
    assert gateway.mode().effective == pf.OFFLINE_ONLY             # degraded for a while, then retried
    assert "".join(gateway.stream(_request())).startswith("Your dataset has 23% missing")
    assert fakes["openai"].calls == 0


def test_nvidia_alone_runs_the_pilot_when_openrouter_is_not_configured(pilot, monkeypatch) -> None:
    fakes = pilot(Scripted(), Scripted(text="From NVIDIA."))
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert _chain() == ["NVIDIA NIM", "Offline Mentor"]
    assert gateway.generate(_request()).provider == "nvidia" and fakes["openrouter"].calls == 0


def test_a_paid_openrouter_model_is_never_used_in_free_only(pilot, monkeypatch) -> None:
    fakes = pilot(Scripted(text="Paid OpenRouter."), Scripted(text="From NVIDIA."))
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")
    assert _chain() == ["NVIDIA NIM", "Offline Mentor"]
    assert gateway.generate(_request()).provider == "nvidia" and fakes["openrouter"].calls == 0
    checks = {c.name: c for c in dx.check_ai()}
    assert checks["OpenRouter"].status == dx.WARN and ":free" in checks["OpenRouter"].fix
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/free")      # the free models router is free too
    assert _chain() == ["OpenRouter", "NVIDIA NIM", "Offline Mentor"]


def test_openrouter_recovers_after_its_cooldown(pilot, clock) -> None:
    fakes = pilot(Scripted(QUOTA), Scripted(text="From NVIDIA."))
    assert gateway.generate(_request()).provider == "nvidia"
    clock.advance(LONG_COOLDOWN + 1)
    fakes["openrouter"].failure = None                           # the next UTC day: free quota is back
    assert gateway.generate(_request()).provider == "openrouter"


def test_learners_never_see_provider_errors(pilot) -> None:
    pilot(Scripted(QUOTA), Scripted(UNAVAILABLE))
    lesson = cm.get_lesson("ml-03-02")
    meta: dict = {}
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "Explain encoding"}], lesson, meta=meta))
    assert meta["local"] and "One-Hot Encoding" in reply
    report = nr.review_notebook(nr.parse_notebook((ROOT / "assets" / "sample_notebook.ipynb").read_bytes()))
    assert report["mode"] == "offline" and report["score"] > 0
    shown = reply + " " + " ".join(_texts(report))                # what a learner reads: the review's text
    assert not [w for w in PROVIDER_WORDS if w.lower() in shown.lower()], shown[:300]


def test_learner_answer_from_nvidia_has_no_trace_of_the_openrouter_failure(pilot) -> None:
    pilot(Scripted(PAYMENT), Scripted(text="Start with a majority-class baseline."))
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "Baseline?"}],
                                               cm.get_lesson("ml-03-02")))
    assert reply == "Start with a majority-class baseline."


def test_diagnostics_report_the_provider_that_answered_last(pilot) -> None:
    fakes = pilot(Scripted(text="From OpenRouter."), Scripted(text="From NVIDIA."))
    assert {c.name: c for c in dx.check_ai()}["Last answer"].detail == "No AI request since the server started."
    gateway.generate(_request())
    last = gateway.last_answer
    assert (last["provider"], last["model"], last["offline"], last["attempts"]) == ("OpenRouter", FREE_MODEL,
                                                                                    False, [])
    assert dx.describe_last_answer(last).startswith(f"OpenRouter ({FREE_MODEL}) answered test.op at ")

    fakes["openrouter"].failure = QUOTA
    list(gateway.stream(_request()))
    detail = {c.name: c for c in dx.check_ai()}["Last answer"].detail
    assert detail.startswith(f"NVIDIA NIM ({NVIDIA_MODEL}) answered test.op")
    assert detail.endswith("after OpenRouter: quota_exhausted.")

    fakes["nvidia"].failure = TIMEOUT
    monitor.reset()                                              # retry both now
    gateway.generate(_request())
    detail = {c.name: c for c in dx.check_ai()}["Last answer"].detail
    assert detail.startswith("Offline Mentor (local guidance) answered test.op")
    assert detail.endswith("after OpenRouter: quota_exhausted; NVIDIA NIM: timeout.")
    health = {h["key"]: h for h in gateway.provider_health()}
    assert health["openrouter"]["state"] == "red" and health["nvidia"]["state"] == "yellow"


def test_missing_groq_credentials_raise_no_warning(pilot) -> None:
    pilot(Scripted(text="ok"), Scripted(text="ok"))
    gateway.generate(_request())
    checks = dx.check_ai()
    assert [c.name for c in checks if c.status in (dx.WARN, dx.FAIL)] == [], [(c.name, c.detail) for c in checks]
    names = [c.name for c in checks]
    assert "Groq" not in names and "OpenRouter" in names and "NVIDIA NIM" in names
    assert "groq" not in [h["key"] for h in gateway.provider_health()]
    assert "Groq" not in " ".join(c.detail for c in checks)


def test_release_verification_ai_providers(pilot, monkeypatch) -> None:
    check = release_check.check_ai_providers()
    assert check.status == dx.FAIL and "FREE_ONLY (default)" in check.detail
    assert "NVIDIA_API_KEY" in check.fix and "Groq" not in check.fix

    fakes = pilot(Scripted(), Scripted())                       # OpenRouter + NVIDIA, no Groq
    check = release_check.check_ai_providers()
    assert check.status == dx.PASS, check.detail
    assert check.detail == (f"FREE_ONLY (AI_PROVIDER_MODE): 2 external provider(s) configured. Order: OpenRouter "
                            f"({FREE_MODEL}) > NVIDIA NIM ({NVIDIA_MODEL}) > Offline Mentor.")

    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")      # paid: left out, but NVIDIA still serves
    check = release_check.check_ai_providers()
    assert check.status == dx.WARN and "paid model" in check.detail and "1 external provider" in check.detail

    monkeypatch.setenv("AI_FREE_CHANNELS", "openrouter,nvidia,grok")
    assert "unknown names (grok)" in release_check.check_ai_providers().detail

    monkeypatch.setenv("AI_PROVIDER_MODE", "OFFLINE_ONLY")                 # chosen on purpose: no external calls
    assert release_check.check_ai_providers().status == dx.PASS
    assert gateway.mode() == ModeState(pf.OFFLINE_ONLY, "AI_PROVIDER_MODE", pf.OFFLINE_ONLY)
    response = gateway.generate(_request())
    assert response.offline and sum(f.calls for f in fakes.values()) == 0


def test_release_verification_fails_for_an_external_mode_without_providers(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER_MODE", "AUTO")
    check = release_check.check_ai_providers()
    assert check.status == dx.FAIL and "AUTO (AI_PROVIDER_MODE) is enabled" in check.detail


def test_ai_configuration_summary_shows_the_pilot_order(pilot, monkeypatch) -> None:
    from components.ai_config_ui import _free_summary

    pilot(Scripted(), Scripted())
    text = _free_summary()
    assert text.startswith(f"FREE_ONLY order: OpenRouter ({FREE_MODEL}) > NVIDIA NIM ({NVIDIA_MODEL}) > Offline "
                           "Mentor. Optional extra channels (free_channels.py): none configured.")
    assert "Groq" not in text
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-4o")
    monkeypatch.delenv("NVIDIA_API_KEY")
    text = _free_summary()
    assert "NVIDIA NIM (needs NVIDIA_API_KEY)" in text and "OpenRouter is left out" in text


def test_diagnostics_explain_an_offline_answer_while_providers_are_paused(pilot) -> None:
    fakes = pilot(Scripted(CONNECTION), Scripted(CONNECTION))
    gateway.generate(_request())                                  # both fail: paused for a while
    gateway.generate(_request())                                  # answered offline without trying them
    assert fakes["openrouter"].calls == 1 and fakes["nvidia"].calls == 1
    detail = dx.describe_last_answer(gateway.last_answer)
    assert detail.startswith("Offline Mentor (local guidance) answered test.op")
    assert "(no provider was tried: every external provider failed (OpenRouter, NVIDIA NIM)" in detail
    checks = {c.name: c for c in dx.check_ai()}
    assert checks["OpenRouter"].status == dx.WARN and "connection" in checks["OpenRouter"].detail
    assert "not used" not in checks["NVIDIA NIM"].detail
    health = {h["key"]: h for h in gateway.provider_health()}
    assert health["openrouter"]["in_use"] and health["nvidia"]["in_use"] and not health["openai"]["in_use"]
    assert health["openai"]["state"] == "grey" and health["openai"]["enabled"]   # keyed, but never used here

"""Free-tier AI channels: endpoints, ordering, FREE_ONLY, provider quirks, cost and the failover time limit.

Calls go through the real OpenAI SDK to scripted HTTP replies (see test_ai_gateway.Scripted).
"""

from __future__ import annotations

import json
import time

import httpx
import pytest

from database import diagnostics as dx
from services import notebook_reviewer as nr
from services.ai_errors import describe_ai_error
from services.ai_gateway import GenerateRequest, gateway
from services.ai_gateway import cost_tracker as ct
from services.ai_gateway import free_channels as fc
from services.ai_gateway import provider_factory as pf
from test_ai_gateway import QUOTA, RATE, UNAVAILABLE, Scripted


class Recording(Scripted):
    """Scripted provider that also keeps each request body and can answer slowly."""

    def __init__(self, *args, delay: float = 0.0, usage: bool = True, **kwargs) -> None:
        self.bodies: list[dict] = []
        self.delay, self.usage = delay, usage
        super().__init__(*args, **kwargs)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        time.sleep(self.delay)
        response = super()._handle(request)
        if self.usage or response.status_code != 200:
            return response
        if response.headers.get("content-type") == "text/event-stream":   # drop the usage event
            text = "".join(line + "\n\n" for line in response.text.split("\n\n") if line and "usage" not in line)
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        body = response.json()
        body.pop("usage")
        return httpx.Response(200, json=body)


def _request(json_mode: bool = False) -> GenerateRequest:
    return GenerateRequest("test.op", [{"role": "user", "content": "What is a baseline model?"}],
                           offline=lambda: "Offline guidance.", max_tokens=50, json_mode=json_mode)


def test_channel_endpoints_match_the_providers_documentation(monkeypatch) -> None:
    urls = {k: fc.CHANNELS[k].url() for k in ("groq", "cerebras", "nvidia", "ovh", "cohere")}
    assert urls == {"groq": "https://api.groq.com/openai/v1", "cerebras": "https://api.cerebras.ai/v1",
                    "nvidia": "https://integrate.api.nvidia.com/v1",
                    "ovh": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
                    "cohere": "https://api.cohere.ai/compatibility/v1"}
    cloudflare = fc.CHANNELS["cloudflare"]
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cf-token")
    monkeypatch.setenv("CLOUDFLARE_MODEL", "@cf/some/model")
    assert cloudflare.url() == "" and cloudflare.missing_config() == ["CLOUDFLARE_ACCOUNT_ID"]
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "abc123")
    assert cloudflare.url() == "https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1" and cloudflare.enabled()


def test_only_nvidia_has_a_recommended_model(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-real-looking")
    groq = fc.CHANNELS["groq"]
    assert not groq.enabled() and groq.missing_config() == ["GROQ_MODEL"] and groq.model() == ""
    assert [k for k, p in fc.CHANNELS.items() if p.default_model] == ["nvidia"]
    assert pf.provider("openrouter").model() == ""                   # OpenRouter: never assumed
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    assert fc.CHANNELS["nvidia"].enabled() and fc.CHANNELS["nvidia"].model() == "meta/llama-3.3-70b-instruct"
    monkeypatch.setenv("NVIDIA_MODEL", "nvidia/another-model")
    assert fc.CHANNELS["nvidia"].model() == "nvidia/another-model"
    monkeypatch.setenv("GROQ_API_KEY", "your-key-here")            # placeholder keys are ignored
    monkeypatch.setenv("GROQ_MODEL", "a-model")
    assert groq.missing_config() == ["GROQ_API_KEY"]


def test_custom_channel_reaches_any_listed_service(monkeypatch) -> None:
    custom = fc.CHANNELS["custom"]
    assert custom.name == "Custom free channel" and set(custom.missing_config()) == {
        "CUSTOM_AI_URL", "CUSTOM_AI_API_KEY", "CUSTOM_AI_MODEL"}
    for name, value in {"CUSTOM_AI_URL": "https://api.example-free.ai/v1/", "CUSTOM_AI_API_KEY": "k",
                        "CUSTOM_AI_MODEL": "m", "CUSTOM_AI_NAME": "Routeway"}.items():
        monkeypatch.setenv(name, value)
    assert custom.enabled() and custom.url() == "https://api.example-free.ai/v1" and custom.name == "Routeway"


def test_auto_uses_free_channels_after_the_paid_providers(providers) -> None:
    fakes = providers(openai=Recording(QUOTA), groq=Recording(text="From Groq."))
    assert pf.keys("AUTO") == ["openai", "openrouter", "gemini", *fc.CHANNEL_KEYS, "local", "offline"]  # no duplicate
    response = gateway.generate(_request())
    assert response.provider == "groq" and response.text == "From Groq." and not response.offline
    assert [a["provider"] for a in response.attempts] == ["OpenAI"] and fakes["groq"].calls == 1


def test_free_only_never_calls_a_paid_provider(providers) -> None:
    fakes = providers(mode="FREE_ONLY", openai=Recording(text="Paid."), nvidia=Recording(text="From NVIDIA."))
    assert pf.keys("FREE_ONLY") == [*fc.CHANNEL_KEYS, "offline"]    # OpenRouter has no free model here
    response = gateway.generate(_request())
    assert response.provider == "nvidia" and fakes["openai"].calls == 0
    assert "".join(gateway.stream(_request())) == "From NVIDIA." and fakes["openai"].calls == 0


def test_free_channel_order_and_selection(providers, monkeypatch) -> None:
    fakes = providers(mode="FREE_ONLY", groq=Recording(text="Groq."), ovh=Recording(text="OVH."))
    monkeypatch.setenv("AI_FREE_CHANNELS", "ovh, unknown, groq, ovh")
    assert fc.order() == ["ovh", "groq"] and pf.keys("FREE_ONLY") == ["ovh", "groq", "offline"]
    assert gateway.generate(_request()).provider == "ovh" and fakes["groq"].calls == 0
    monkeypatch.setenv("AI_FREE_CHANNELS", "groq")                 # channels left out are never called
    providers(mode="FREE_ONLY", ovh=Recording(QUOTA))
    assert gateway.generate(_request()).provider == "groq"


def test_daily_free_limit_moves_to_the_next_channel(providers) -> None:
    fakes = providers(mode="FREE_ONLY", groq=Recording(RATE), nvidia=Recording(UNAVAILABLE),
                      cohere=Recording(text="From Cohere."))
    response = gateway.generate(_request())
    assert response.provider == "cohere"
    assert [(a["provider"], a["category"]) for a in response.attempts] == [("NVIDIA NIM", "server"),
                                                                          ("Groq", "rate_limited")]
    gateway.generate(_request())                                   # both paused: straight to Cohere
    assert fakes["groq"].calls == 1 and fakes["nvidia"].calls == 1 and fakes["cohere"].calls == 2


def test_every_free_channel_failing_falls_back_offline(providers) -> None:
    providers(mode="FREE_ONLY", groq=Recording(QUOTA), cerebras=Recording(UNAVAILABLE))
    response = gateway.generate(_request())
    assert response.offline and response.text == "Offline guidance."
    assert gateway.mode().effective == pf.OFFLINE_ONLY and "every external provider failed" in gateway.mode().reason


def test_provider_quirks_streaming_usage_and_json_mode(providers) -> None:
    fakes = providers(mode="FREE_ONLY", cohere=Recording(text="Streamed from Cohere."))
    assert "".join(gateway.stream(_request())) == "Streamed from Cohere."
    assert "stream_options" not in fakes["cohere"].bodies[-1]       # Cohere rejects stream_options
    gateway.generate(_request(json_mode=True))
    assert "response_format" not in fakes["cohere"].bodies[-1]
    groq = providers(mode="FREE_ONLY", groq=Recording(text="{}"))["groq"]
    gateway.generate(_request(json_mode=True))
    assert groq.bodies[-1]["response_format"] == {"type": "json_object"}
    list(gateway.stream(_request()))
    assert groq.bodies[-1]["stream_options"] == {"include_usage": True}


def test_providers_that_report_no_token_usage_are_estimated(providers, monkeypatch) -> None:
    monkeypatch.setenv("COHERE_COST_PER_1K_TOKENS", "1")
    providers(mode="FREE_ONLY", cohere=Recording(text="An answer of about forty characters long.", usage=False))
    assert gateway.generate(_request()).provider == "cohere"
    spent = ct.tracker.spent()
    assert 0 < spent < 0.05                                          # estimated from the text, not zero
    assert "".join(gateway.stream(_request())).startswith("An answer")
    assert ct.tracker.spent() > spent


def test_reviewer_accepts_json_wrapped_in_a_fence_or_sentence() -> None:
    assert nr.json_object('```json\n{"score": 80}\n```') == {"score": 80}
    assert nr.json_object('Here is the review: {"score": 72, "notes": ["a"]} Hope it helps.') == {
        "score": 72, "notes": ["a"]}
    for bad in ("no json here", "[1, 2]", "{broken"):
        with pytest.raises(ValueError):
            nr.json_object(bad)
    assert nr.json_object("") == {}


def test_free_channels_cost_nothing_unless_told_otherwise(providers, monkeypatch) -> None:
    providers(mode="FREE_ONLY", groq=Recording(text="Free answer."))
    gateway.generate(_request())
    assert ct.rate("groq") == 0.0 and ct.tracker.spent() == 0.0
    monkeypatch.setenv("CEREBRAS_COST_PER_1K_TOKENS", "0.0006")
    assert ct.rate("cerebras") == 0.0006 and ct.rate("openai") == ct.DEFAULT_COST_PER_1K


def test_failover_time_limit_hands_over_to_the_offline_mentor(providers, monkeypatch) -> None:
    monkeypatch.setenv("AI_FAILOVER_SECONDS", "0.05")
    fakes = providers(mode="FREE_ONLY", nvidia=Recording(UNAVAILABLE, delay=0.1), groq=Recording(text="Late."))
    response = gateway.generate(_request())
    assert response.offline and fakes["groq"].calls == 0
    assert gateway.mode().effective == "FREE_ONLY"                  # not every channel failed: no offline switch
    assert "".join(gateway.stream(_request())) == "Late."          # nvidia paused, groq answers in time


def test_failover_seconds_setting(monkeypatch) -> None:
    from services.ai_gateway.gateway import failover_seconds

    assert failover_seconds() == 30.0
    for value, expected in (("12", 12.0), ("abc", 30.0), ("0", 30.0), ("-5", 30.0)):
        monkeypatch.setenv("AI_FAILOVER_SECONDS", value)
        assert failover_seconds() == expected


def test_diagnostics_show_configured_free_channels_only(providers, monkeypatch) -> None:
    assert pf.listed() == ["openrouter", "nvidia", "offline"]        # the pilot providers, always
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk-test")              # partly configured: shown, with what is missing
    providers(mode="FREE_ONLY", groq=Recording(text="ok"))
    assert pf.listed() == ["openrouter", "nvidia", "groq", "cerebras", "offline"]
    checks = {c.name: c for c in dx.check_ai()}
    assert checks["Cerebras"].status == dx.SKIP and "CEREBRAS_MODEL" in checks["Cerebras"].detail
    assert "Groq" in checks and "Cohere" not in checks
    health = {h["key"]: h for h in gateway.provider_health()}
    assert health["groq"]["enabled"] and health["groq"]["in_use"] and not health["cerebras"]["enabled"]


def test_payment_required_counts_as_exhausted_credit() -> None:
    from openai import APIStatusError

    response = httpx.Response(402, json={"error": {"message": "Insufficient credits"}},
                              request=httpx.Request("POST", "https://free.test/v1/chat/completions"))
    info = describe_ai_error(APIStatusError("Insufficient credits", response=response, body=None), "m", "Groq")
    assert info.category == "quota_exhausted" and info.provider == "Groq"


def test_settings_list_and_modes() -> None:
    names = fc.all_settings()
    for expected in ("AI_FREE_CHANNELS", "GROQ_API_KEY", "GROQ_MODEL", "CLOUDFLARE_ACCOUNT_ID", "CUSTOM_AI_URL",
                     "CUSTOM_AI_NAME", "COHERE_COST_PER_1K_TOKENS"):
        assert expected in names
    assert "FREE_ONLY" in pf.MODES and pf.configured_mode() == ("FREE_ONLY", "default")
    assert all(spec.signup for spec in fc.SPECS)

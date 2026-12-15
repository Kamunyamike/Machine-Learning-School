"""Shared pytest fixtures.

* Every test gets a fresh in-memory Supabase stand-in (``MemoryClient``), so
  the suite needs no network, no Supabase project and no secrets.
* AI runs in the default FREE_ONLY mode with no credentials, so the Offline Mentor answers and
  no provider is ever called; gateway tests inject scripted provider clients where needed.
* ``tests/test_supabase.py`` also checks the *real* supabase-py SDK's HTTP
  requests through a mock transport, and has opt-in live tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def memory_db():
    from database import supabase_client
    from database.memory_client import MemoryClient

    from database import models

    client = MemoryClient()
    supabase_client.set_client_override(client)
    models.set_unavailable_tables([])
    yield client
    supabase_client.set_client_override(None)
    models.set_unavailable_tables([])


AI_SETTINGS = ("AI_PROVIDER_MODE", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENROUTER_API_KEY", "OPENROUTER_MODEL",
               "GEMINI_API_KEY", "GEMINI_MODEL", "LOCAL_MODEL_URL", "LOCAL_MODEL", "LOCAL_MODEL_API_KEY",
               "MONTHLY_AI_BUDGET", "AI_COST_PER_1K_TOKENS", "ADMIN_PASSWORD", "ANALYTICS_PASSWORD")


@pytest.fixture(autouse=True)
def offline_ai(monkeypatch):
    """Every test starts in the default mode (FREE_ONLY) with no provider credentials and a fresh gateway,
    so the Offline Mentor answers unless a test configures a provider."""
    from services.ai_gateway import gateway
    from services.ai_gateway import provider_factory as pf
    from services.ai_gateway.cost_tracker import tracker
    from services.ai_gateway.health_monitor import monitor

    from services.ai_gateway.free_channels import all_settings

    for name in (*AI_SETTINGS, "AI_FAILOVER_SECONDS", *all_settings()):
        monkeypatch.delenv(name, raising=False)
    pf.set_override(None)
    monitor.reset()
    tracker.reset()
    gateway.last_answer = None
    yield
    pf.set_override(None)
    monitor.reset()
    tracker.reset()
    gateway.last_answer = None


@pytest.fixture
def use_provider(monkeypatch):
    """Route the gateway to a fake client: use_provider(fake, key="openai", mode=None).

    Sets the provider's key and model, replaces its SDK client, and selects ``mode``
    (default: the provider's *_ONLY mode).
    """
    from services.ai_gateway import provider_factory as pf

    def install(fake, key: str = "openai", mode: str | None = None):
        p = pf.provider(key)
        if p.key_setting:
            monkeypatch.setenv(p.key_setting, f"test-key-{key}")
        if p.base_url_setting:
            monkeypatch.setenv(p.base_url_setting, "http://localhost:11434/v1")
        monkeypatch.setenv(p.model_setting, f"{key}-test-model")
        for name in p.missing_config():  # free channels: URL settings such as CLOUDFLARE_ACCOUNT_ID
            monkeypatch.setenv(name, "https://free.test/v1" if name.endswith("_URL") else "test-account")
        monkeypatch.setattr(p, "client", lambda: fake)
        pf.set_override(mode or f"{key.upper()}_ONLY")
        return p
    return install


@pytest.fixture
def learner():
    from database import models

    return models.create_profile("Amina Otieno", "Build machine learning models",
                                 "Beginner", "python_foundations")


@pytest.fixture
def sid(learner):
    """The fixture learner's generated student_id (MLA-YYYY-NNNN)."""
    return learner["student_id"]


@pytest.fixture
def providers(use_provider):
    """providers(openai=Scripted(...), groq=..., mode="AUTO"): configure scripted providers and select a mode.

    Each value has a ``client`` (an OpenAI SDK client); see tests/test_ai_gateway.Scripted.
    """
    from services.ai_gateway import provider_factory as pf

    def install(mode: str = "AUTO", **scripted):
        for key, fake in scripted.items():
            use_provider(fake.client, key, mode)
        pf.set_override(mode)
        return scripted
    return install


@pytest.fixture
def clock(monkeypatch):
    """Control the AI health monitor's clock: clock.advance(seconds)."""
    from services.ai_gateway.health_monitor import monitor

    class Clock:
        now = 1_000_000.0

        def advance(self, seconds: float) -> None:
            self.now += seconds
    c = Clock()
    monkeypatch.setattr(monitor, "_clock", lambda: c.now)
    return c

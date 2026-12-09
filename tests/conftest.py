"""Shared pytest fixtures.

* Every test gets a fresh in-memory Supabase stand-in (``MemoryClient``), so
  the suite needs no network, no Supabase project and no secrets.
* AI is forced offline so OpenAI is never called; individual tests inject fake
  OpenAI clients where needed.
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


@pytest.fixture(autouse=True)
def offline_ai(monkeypatch):
    import services.ai_instructor as ai_instructor
    import services.notebook_reviewer as notebook_reviewer

    monkeypatch.setattr(notebook_reviewer, "get_client", lambda: None)
    monkeypatch.setattr(ai_instructor, "get_client", lambda: None)


@pytest.fixture
def learner():
    from database import models

    return models.create_profile("Amina Otieno", "Build machine learning models",
                                 "Beginner", "python_foundations")


@pytest.fixture
def sid(learner):
    """The fixture learner's generated student_id (MLA-YYYY-NNNN)."""
    return learner["student_id"]

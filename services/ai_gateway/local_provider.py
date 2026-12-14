"""Local model: LOCAL_MODEL_URL and LOCAL_MODEL (an OpenAI-compatible server such as Ollama or vLLM).

LOCAL_MODEL_API_KEY is optional; most local servers do not need one.
"""

from __future__ import annotations

from services.ai_gateway.provider_base import OpenAICompatibleProvider


class LocalProvider(OpenAICompatibleProvider):
    """A self-hosted model server speaking the OpenAI protocol (no per-token cost)."""

    key = "local"
    name = "Local model"
    key_setting = "LOCAL_MODEL_API_KEY"
    model_setting = "LOCAL_MODEL"
    base_url_setting = "LOCAL_MODEL_URL"
    needs_key = False
    timeout = 90.0

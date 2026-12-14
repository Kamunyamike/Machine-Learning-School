"""OpenAI: OPENAI_API_KEY and OPENAI_MODEL (default gpt-4o-mini, as before)."""

from __future__ import annotations

from services.ai_gateway.provider_base import OpenAICompatibleProvider

DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI's own API (the existing behaviour, unchanged)."""

    key = "openai"
    name = "OpenAI"
    key_setting = "OPENAI_API_KEY"
    model_setting = "OPENAI_MODEL"
    default_model = DEFAULT_MODEL

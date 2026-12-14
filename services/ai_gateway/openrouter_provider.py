"""OpenRouter: OPENROUTER_API_KEY and OPENROUTER_MODEL (required; no model is hard-coded)."""

from __future__ import annotations

from services.ai_gateway.provider_base import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter's OpenAI-compatible API, which routes to many model vendors."""

    key = "openrouter"
    name = "OpenRouter"
    key_setting = "OPENROUTER_API_KEY"
    model_setting = "OPENROUTER_MODEL"
    base_url = "https://openrouter.ai/api/v1"

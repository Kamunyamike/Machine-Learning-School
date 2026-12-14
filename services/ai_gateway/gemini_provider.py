"""Gemini: GEMINI_API_KEY and GEMINI_MODEL (required; no model is hard-coded).

Uses Gemini's OpenAI-compatible endpoint, so no extra dependency is needed.
"""

from __future__ import annotations

from services.ai_gateway.provider_base import OpenAICompatibleProvider


class GeminiProvider(OpenAICompatibleProvider):
    """Google Gemini through its OpenAI-compatible endpoint."""

    key = "gemini"
    name = "Gemini"
    key_setting = "GEMINI_API_KEY"
    model_setting = "GEMINI_MODEL"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"

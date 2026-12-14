"""Provider modes and the provider chain for each mode.

The mode is chosen by an administrator, never by the presence of credentials:

1. an override set by an administrator in Settings, System Diagnostics, AI Configuration
   (this server process only; it resets on restart), else
2. the AI_PROVIDER_MODE secret, else
3. OFFLINE_ONLY (pilot policy: no external AI calls unless an administrator opts in).

| Mode            | Provider chain                                                          |
|-----------------|-------------------------------------------------------------------------|
| OFFLINE_ONLY    | Offline Mentor                                                          |
| AUTO            | OpenAI, OpenRouter, Gemini, free channels, Local model, Offline Mentor  |
| FREE_ONLY       | Free channels, Offline Mentor (no paid provider is called)              |
| OPENAI_ONLY     | OpenAI, Offline Mentor                                                  |
| OPENROUTER_ONLY | OpenRouter, Offline Mentor                                              |
| GEMINI_ONLY     | Gemini, Offline Mentor                                                  |
| LOCAL_ONLY      | Local model, Offline Mentor                                             |

"Free channels" are the free-tier providers of free_channels.py, in the order of AI_FREE_CHANNELS.
The Offline Mentor is always last, so a learner is never blocked.
"""

from __future__ import annotations

import logging
import threading

from services.ai_gateway import free_channels
from services.ai_gateway.gemini_provider import GeminiProvider
from services.ai_gateway.local_provider import LocalProvider
from services.ai_gateway.offline_provider import OfflineProvider
from services.ai_gateway.openai_provider import OpenAIProvider
from services.ai_gateway.openrouter_provider import OpenRouterProvider
from services.ai_gateway.provider_base import Provider
from services.runtime_config import read_setting

log = logging.getLogger("ml_mentor_ai.ai")
OFFLINE_ONLY, AUTO, FREE_ONLY = "OFFLINE_ONLY", "AUTO", "FREE_ONLY"
DEFAULT_MODE = OFFLINE_ONLY
FREE = "@free"  # placeholder in a chain for the free channels, in their configured order
PROVIDERS: dict[str, Provider] = {p.key: p for p in (OpenAIProvider(), OpenRouterProvider(), GeminiProvider(),
                                                     *free_channels.CHANNELS.values(), LocalProvider(),
                                                     OfflineProvider())}
PRIORITY = ("openai", "openrouter", "gemini", FREE, "local", "offline")
MODES: dict[str, tuple[str, ...]] = {
    OFFLINE_ONLY: ("offline",),
    AUTO: PRIORITY,
    FREE_ONLY: (FREE, "offline"),
    "OPENAI_ONLY": ("openai", "offline"),
    "OPENROUTER_ONLY": ("openrouter", "offline"),
    "GEMINI_ONLY": ("gemini", "offline"),
    "LOCAL_ONLY": ("local", "offline"),
}

_override_lock = threading.Lock()
_override: str | None = None


def set_override(mode: str | None) -> None:
    """Administrator override for this server process (None returns to the secret or the default)."""
    global _override
    if mode is not None and mode not in MODES:
        raise ValueError(f"Unknown AI provider mode: {mode}")
    with _override_lock:
        _override = mode


def override() -> str | None:
    """The administrator override, if any."""
    with _override_lock:
        return _override


def configured_mode() -> tuple[str, str]:
    """(mode, where it comes from: 'override', 'AI_PROVIDER_MODE' or 'default')."""
    current = override()
    if current:
        return current, "override"
    value = read_setting("AI_PROVIDER_MODE").upper().replace("-", "_")
    if value in MODES:
        return value, "AI_PROVIDER_MODE"
    if value:
        log.warning("AI_PROVIDER_MODE=%r is not a valid mode; using %s.", value, DEFAULT_MODE)
    return DEFAULT_MODE, "default"


def _expand(keys: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for key in keys:
        out += free_channels.order() if key == FREE else [key]
    return out


def keys(mode: str) -> list[str]:
    """Provider keys tried for a mode, in order, with the free channels expanded."""
    return _expand(MODES.get(mode, MODES[OFFLINE_ONLY]))


def chain(mode: str) -> list[Provider]:
    """The providers tried for a mode, in order (the Offline Mentor is always last)."""
    return [PROVIDERS[k] for k in keys(mode)]


def listed() -> list[str]:
    """Providers shown in diagnostics: the main ones always, free channels once any setting is present."""
    return [k for k in _expand(PRIORITY)
            if k not in free_channels.CHANNELS or free_channels.CHANNELS[k].touched()]


def provider(key: str) -> Provider:
    """A provider by key."""
    return PROVIDERS[key]

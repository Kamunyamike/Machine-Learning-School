"""Single place where the OpenAI client is created.

Credentials come from ``st.secrets["OPENAI_API_KEY"]`` (Streamlit Cloud, or
``.streamlit/secrets.toml`` locally). The ``OPENAI_API_KEY`` environment
variable is used as a fallback so tests and scripts can run without Streamlit.
No key is ever hard-coded.

When no key is configured every AI feature degrades gracefully to an offline
mode instead of crashing, so the app is always usable.
"""

from __future__ import annotations

import os
from functools import lru_cache

DEFAULT_MODEL = "gpt-4o-mini"


def _read_secret(name: str) -> str | None:
    try:
        import streamlit as st

        value = st.secrets[name]
    except Exception:  # no secrets file, key missing, or not running under Streamlit
        value = None
    return value or os.environ.get(name)


def get_api_key() -> str | None:
    """The configured OpenAI key, or None when missing or still a placeholder."""
    key = (_read_secret("OPENAI_API_KEY") or "").strip()
    if not key or key.startswith("sk-your") or key == "replace-me":
        return None
    return key


def get_model() -> str:
    """Chat model name (OPENAI_MODEL secret, default gpt-4o-mini)."""
    return _read_secret("OPENAI_MODEL") or DEFAULT_MODEL


def ai_available() -> bool:
    """True when an OpenAI key is configured."""
    return get_api_key() is not None


@lru_cache(maxsize=4)
def _client_for(api_key: str):
    from openai import OpenAI

    return OpenAI(api_key=api_key, timeout=60, max_retries=2)


def get_client():
    """Return a cached OpenAI client, or ``None`` when no key is configured."""
    key = get_api_key()
    return _client_for(key) if key else None

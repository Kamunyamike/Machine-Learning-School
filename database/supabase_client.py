"""Supabase connection.

Credentials come only from ``st.secrets`` (``.streamlit/secrets.toml`` locally,
App settings → Secrets on Streamlit Cloud)::

    SUPABASE_URL = "https://<project-ref>.supabase.co"
    SUPABASE_KEY = "<secret / service_role key>"

Environment variables with the same names are accepted as a fallback for
scripts and CI. If no credentials are configured, the app runs in **demo mode**
on an in-memory store (``memory_client.MemoryClient``) with the same API, so
every page still works; data is lost when the app restarts.

Only this module and ``components/session.py`` need to change when Supabase
Auth is introduced (see docs/ARCHITECTURE.md §7).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from database.memory_client import MemoryClient

PLACEHOLDER_MARKERS = ("your-project", "your-secret", "your-service", "replace-me")

_override: Any = None  # tests inject a client here


def _read_secret(name: str) -> str:
    try:
        import streamlit as st

        value = st.secrets[name]
    except Exception:  # no secrets file / key missing / not under Streamlit
        value = None
    return str(value or os.environ.get(name) or "").strip()


def get_config() -> tuple[str, str] | None:
    """Return (url, key) if real-looking credentials are configured."""
    url, key = _read_secret("SUPABASE_URL"), _read_secret("SUPABASE_KEY")
    if not url or not key:
        return None
    if any(m in (url + key).lower() for m in PLACEHOLDER_MARKERS):
        return None
    return url, key


@lru_cache(maxsize=2)
def _real_client(url: str, key: str):
    from supabase import ClientOptions, create_client

    return create_client(
        url, key,
        options=ClientOptions(
            postgrest_client_timeout=20,
            storage_client_timeout=60,
            auto_refresh_token=False,   # no user sessions in V1
            persist_session=False,
        ),
    )


@lru_cache(maxsize=1)
def _demo_client() -> MemoryClient:
    return MemoryClient()


def get_client():
    """The Supabase client (or the in-memory demo client)."""
    if _override is not None:
        return _override
    cfg = get_config()
    return _real_client(*cfg) if cfg else _demo_client()


def is_demo_mode() -> bool:
    """True when running on the in-memory store because no Supabase secrets are set."""
    return bool(getattr(get_client(), "is_demo", False))


def set_client_override(client: Any) -> None:
    """Use a specific client (tests). Pass None to restore normal behaviour."""
    global _override
    _override = client

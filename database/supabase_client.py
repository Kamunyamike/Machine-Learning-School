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

import base64
import json
import os
import re
import threading
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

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


def read_setting(name: str) -> str:
    """A value from st.secrets (or the environment), stripped; "" when missing."""
    return _read_secret(name)


def _jwt_claims(key: str) -> dict[str, Any]:
    """Claims of a legacy JWT key (anon / service_role); {} for other key formats."""
    parts = key.split(".")
    if len(parts) != 3:
        return {}
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return {}


def key_type(key: str) -> str:
    """secret | publishable | service_role | anon | unknown (never returns the key itself)."""
    if key.startswith("sb_secret_"):
        return "secret"
    if key.startswith("sb_publishable_"):
        return "publishable"
    role = _jwt_claims(key).get("role")
    return role if role in ("service_role", "anon") else "unknown"


def credential_status() -> dict[str, Any]:
    """Check SUPABASE_URL / SUPABASE_KEY without revealing them.

    Returns ``{"url_set", "key_set", "url_host", "key_type", "problems": [...]}``;
    an empty ``problems`` list means the credentials look usable.
    """
    url, key = _read_secret("SUPABASE_URL"), _read_secret("SUPABASE_KEY")
    problems: list[str] = []
    if not url:
        problems.append("SUPABASE_URL is missing from st.secrets.")
    if not key:
        problems.append("SUPABASE_KEY is missing from st.secrets.")
    if any(m in (url + key).lower() for m in PLACEHOLDER_MARKERS):
        problems.append("SUPABASE_URL or SUPABASE_KEY still contains the placeholder from secrets.toml.example.")
    parsed = urlparse(url) if url else None
    host = (parsed.hostname or "") if parsed else ""
    if url:
        if parsed.scheme != "https" and host not in ("localhost", "127.0.0.1"):
            problems.append("SUPABASE_URL must start with https://.")
        if parsed.path not in ("", "/"):
            problems.append(f"SUPABASE_URL must not include a path (found '{parsed.path}'). "
                            "Use https://<project-ref>.supabase.co only.")
        if not host:
            problems.append("SUPABASE_URL is not a valid URL.")
    ktype = key_type(key) if key else ""
    if ktype in ("publishable", "anon"):
        problems.append(f"SUPABASE_KEY is the {ktype} key. ML Mentor AI needs the secret key "
                        "('sb_secret_...') or the legacy service_role key.")
    claims = _jwt_claims(key) if key else {}
    ref = claims.get("ref", "")
    if ref and host.endswith(".supabase.co") and not host.startswith(ref + "."):
        problems.append("SUPABASE_KEY belongs to a different Supabase project than SUPABASE_URL.")
    if key and re.search(r"\s", key):
        problems.append("SUPABASE_KEY contains spaces or line breaks; paste it again on one line.")
    return {"url_set": bool(url), "key_set": bool(key), "url_host": host, "key_type": ktype,
            "problems": problems}


def get_config() -> tuple[str, str] | None:
    """Return (url, key) if real-looking credentials are configured."""
    url, key = _read_secret("SUPABASE_URL"), _read_secret("SUPABASE_KEY")
    if not url or not key:
        return None
    if any(m in (url + key).lower() for m in PLACEHOLDER_MARKERS):
        return None
    return url, key


_last_response = threading.local()


def _record_response(response: Any) -> None:
    _last_response.value = (str(response.status_code), response.reason_phrase or "")


def reset_last_http_status() -> None:
    """Forget the last HTTP status (called before each data-layer operation)."""
    _last_response.value = None


def last_http_status() -> tuple[str, str] | None:
    """(status, reason) of the last Supabase HTTP response on this thread, if it was an error."""
    value = getattr(_last_response, "value", None)
    return value if value and int(value[0]) >= 400 else None


def create_supabase_client(url: str, key: str, transport: Any = None):
    """A supabase.Client whose HTTP layer records each response's status for diagnostics.

    The SDK drops the HTTP status from JSON errors; recording it lets error
    reports say e.g. "HTTP 403 Forbidden". ``transport`` is for tests.
    """
    import httpx
    from supabase import ClientOptions, create_client

    http = httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0), transport=transport,
                        event_hooks={"response": [_record_response]})
    return create_client(
        url, key,
        options=ClientOptions(
            httpx_client=http,
            auto_refresh_token=False,   # no user sessions in V1
            persist_session=False,
        ),
    )


@lru_cache(maxsize=2)
def _real_client(url: str, key: str):
    return create_supabase_client(url, key)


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

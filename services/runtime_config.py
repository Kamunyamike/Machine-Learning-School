"""Runtime settings read from st.secrets (or the environment): one place for flags.

DEBUG_MODE = true enables full stack traces in the app and detailed AI and
database diagnostics in the server log. Secret values are never logged.
"""

from __future__ import annotations

import os


def read_setting(name: str) -> str:
    """A value from st.secrets, falling back to the environment; "" when missing."""
    try:
        import streamlit as st

        value = st.secrets[name]
    except Exception:  # no secrets file, key missing, or not running under Streamlit
        value = None
    return str(value if value is not None else os.environ.get(name) or "").strip()


def debug_mode() -> bool:
    """True when DEBUG_MODE is true/1/yes/on."""
    return read_setting("DEBUG_MODE").lower() in ("true", "1", "yes", "on")

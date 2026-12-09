"""Settings pages: Theme (with Focus Mode) and Reset Session."""

from __future__ import annotations

import streamlit as st

from components import session
from components import theme_manager as tm
from components.ui import page_header, section


def theme_page() -> None:
    """Choose Dark Blue or Light, and toggle Focus Mode."""
    page_header("Theme", "Choose how ML Mentor AI looks. Your choice lasts for this session.",
                eyebrow="Settings")
    keys = list(tm.THEMES)
    current = tm.current_theme().key
    choice = st.radio("Colour theme", keys, index=keys.index(current), horizontal=True,
                      format_func=lambda k: tm.THEMES[k].label,
                      captions=["Default. Low-glare for long study sessions.",
                                "High clarity in bright rooms."])
    if choice != current:
        tm.set_theme(choice)
        st.rerun()

    section("Focus mode")
    st.caption("Hides the sidebar and widens the reading area. Exit any time from the top of the page.")
    if st.button("Enter focus mode", disabled=tm.focus_mode()):
        tm.set_focus_mode(True)
        st.rerun()


def reset_page() -> None:
    """End the current session and return to the welcome screen."""
    page_header("Reset session", "Sign out of this browser session.", eyebrow="Settings")
    sid = st.session_state.get("student_id", "")
    st.markdown(
        "Resetting clears this session: the active learner, open conversations and the current "
        "dataset. Your saved progress is not deleted. Return any time with your Student ID"
        + (f" <span class='mm-id'>{sid}</span>." if sid else "."), unsafe_allow_html=True)
    if st.button("Reset session", type="primary"):
        theme = st.session_state.get(tm.THEME_KEY)
        session.end_session()
        if theme:
            tm.set_theme(theme)  # keep the visual preference
        st.rerun()

"""ML Mentor AI: entry point.

    streamlit run app.py

Responsibilities:
1. Page config and branding.
2. Onboarding (V1 has no login, see components/onboarding.py): name, goal,
   experience, readiness assessment → recommended path → generated Student ID
   (MLA-YYYY-NNNN). Returning learners enter their Student ID.
3. Navigation: the six learning pages are only registered after onboarding.
"""

from __future__ import annotations

import streamlit as st

from components import session
from components.onboarding import onboarding_page

st.set_page_config(page_title="ML Mentor AI", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")
st.logo("assets/logo.svg")


def switch_learner_page() -> None:
    session.end_session()
    st.rerun()


if session.is_onboarded():
    pages = {
        "Learn": [
            st.Page("pages/1_Home.py", title="Home", icon="🏠", default=True),
            st.Page("pages/2_Learning_Paths.py", title="Learning Paths", icon="🗺️"),
            st.Page("pages/3_AI_Instructor.py", title="AI Instructor", icon="🧑‍🏫"),
        ],
        "Practice": [
            st.Page("pages/4_Dataset_Lab.py", title="Dataset Lab", icon="🧪"),
            st.Page("pages/5_Notebook_Review.py", title="Notebook Review", icon="📝"),
        ],
        "Me": [
            st.Page("pages/6_My_Progress.py", title="My Progress", icon="📈"),
            st.Page(switch_learner_page, title="Switch learner", icon="🔄", url_path="switch"),
        ],
    }
    with st.sidebar:
        st.markdown(f"**{st.session_state['student_name']}**")
        st.caption(f"{st.session_state.get('level', '')} · 🎯 {st.session_state.get('goal', '')}")
        st.caption("Student ID (keep it safe)")
        st.code(st.session_state["student_id"], language=None)
else:
    pages = [st.Page(onboarding_page, title="Welcome", icon="🎓", default=True)]

st.navigation(pages).run()

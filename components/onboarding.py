"""Onboarding wizard (V1, no login).

New learner:   1 About you, 2 Readiness assessment, 3 Your results, 4 Your Student ID
Returning:     enter Student ID (MLA-YYYY-NNNN) → resume

Wizard state lives in st.session_state["onboarding"] until the profile is
created; then components.session.start_session() takes over.
"""

from __future__ import annotations

from typing import Any, Callable

import plotly.graph_objects as go
import streamlit as st

from components import session
from components import theme_manager as tm
from components.ui import chart, page_header, service_notices
from database import models
from services import curriculum_manager as cm
from services import readiness_assessment as ra

LEVEL_HELP = {
    "Beginner": "New to Python or programming",
    "Intermediate": "Comfortable with Python and pandas",
    "Advanced": "Have trained ML models before",
}
STEPS = ["About you", "Readiness check", "Your results", "Your Student ID"]


def _state() -> dict[str, Any]:
    return st.session_state.setdefault("onboarding", {"step": 1, "answers": {}})


def _go(step: int) -> None:
    _state()["step"] = step


# ---------------------------------------------------------------------------
# Reusable pieces (also used by My Progress, retake assessment)
# ---------------------------------------------------------------------------

def assessment_form(key: str, on_submit: Callable[[dict[str, str | None]], None],
                    previous: dict[str, str | None] | None = None) -> None:
    """The 12-question readiness check, grouped by skill."""
    previous = previous or {}
    with st.form(f"assessment_{key}"):
        st.caption("12 quick questions, about 5 minutes. Pick **\"I don't know yet\"** rather than "
                   "guessing: it helps us place you correctly.")
        answers: dict[str, str | None] = {}
        for skill, label in ra.SKILLS.items():
            st.markdown(f"#### {label}")
            for i, q in enumerate(ra.QUESTIONS_BY_SKILL[skill], start=1):
                if q.code:
                    st.code(q.code, language="python")
                options = list(q.options) + [ra.DONT_KNOW]
                prev = previous.get(q.id)
                answers[q.id] = st.radio(
                    f"**{i}.** {q.prompt}", options, key=f"{key}_{q.id}",
                    index=options.index(prev) if prev in options else None)
        submitted = st.form_submit_button("See my results", type="primary", width="stretch")
    if submitted:
        missing = [q for q in ra.QUESTIONS if answers.get(q.id) is None]
        if missing:
            st.error(f"Please answer all questions ({len(missing)} left). "
                     "Choose \"I don't know yet\" if you're unsure.")
        else:
            on_submit(answers)


def skills_chart(skills: dict[str, int]) -> go.Figure:
    """Plotly bar chart of the three readiness skill scores (success >=75, accent >=50, warning <50)."""
    t = tm.current_theme()
    labels = [ra.SKILLS[k] for k in skills]
    values = list(skills.values())
    colors = [t.success if v >= 75 else t.accent if v >= 50 else t.warning for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v}%" for v in values], textposition="outside",
                           cliponaxis=False))
    fig.update_layout(xaxis={"range": [0, 110], "title": "Score (%)"}, height=200,
                      margin={"l": 0, "r": 10, "t": 10, "b": 0},
                      yaxis={"autorange": "reversed"})
    return fig


def result_summary(result: dict[str, Any], key: str) -> None:
    """Render assessment results: skills chart, recommended path, placement level and reasons."""
    left, right = st.columns([1.1, 1])
    with left:
        chart(skills_chart(result["skills"]), key=f"skills_{key}")
        st.caption("Green: strong (75% and above). Blue: ready (50% and above). "
                   "Amber: build this first (below 50%).")
    with right:
        path = cm.get_path(result["recommended_path"])
        st.html("<div class='mm-label'>Recommended path</div>")
        st.markdown(f"### {path['title']}")
        st.markdown(f"**Starting level:** {result['level']}  \n"
                    f"<span class='mm-muted'>You said {result['experience']}; the check suggests "
                    f"{result['measured_level']}.</span>", unsafe_allow_html=True)
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")


# ---------------------------------------------------------------------------
# Wizard steps
# ---------------------------------------------------------------------------

def _progress_header(step: int) -> None:
    st.progress(step / len(STEPS), text=f"Step {step} of {len(STEPS)}: {STEPS[step - 1]}")


def _step_about() -> None:
    s = _state()
    with st.form("about"):
        st.markdown("#### About you")
        name = st.text_input("What should we call you?", value=s.get("name", ""),
                             placeholder="e.g. Amina Otieno")
        goals = list(cm.GOALS)
        goal = st.selectbox("What's your learning goal?", goals,
                            index=goals.index(s["goal"]) if s.get("goal") in goals else 2)
        experience = st.radio("How would you describe your experience?", ra.LEVELS,
                              index=ra.LEVELS.index(s.get("experience", "Beginner")),
                              captions=[LEVEL_HELP[lv] for lv in ra.LEVELS])
        nxt = st.form_submit_button("Continue to readiness check", type="primary", width="stretch")
    if nxt:
        try:
            s["name"] = models.clean_display_name(name)
        except ValueError as exc:
            st.error(str(exc))
            return
        s.update(goal=goal, experience=experience)
        _go(2)
        st.rerun()


def _step_assessment() -> None:
    s = _state()
    st.markdown(f"#### Readiness check for {s['name'].split()[0]}")

    def submit(answers: dict[str, str | None]) -> None:
        """Score the answers, store the result in the wizard state and move to the results step."""
        s["answers"] = answers
        s["result"] = ra.assess(answers, s["experience"], s["goal"])
        s["chosen_path"] = s["result"]["recommended_path"]
        _go(3)
        st.rerun()

    assessment_form("onboarding", submit, s.get("answers"))
    st.button("Back", on_click=_go, args=(1,))


def _step_results() -> None:
    s = _state()
    result = s["result"]
    st.markdown(f"#### Your learning plan, {s['name'].split()[0]}")
    result_summary(result, "onboarding")
    paths = list(cm.load_paths())
    chosen = st.selectbox(
        "Start with", paths, index=paths.index(s.get("chosen_path", result["recommended_path"])),
        format_func=lambda p: cm.get_path(p)['title']
                              + ("  (recommended)" if p == result["recommended_path"] else ""))
    s["chosen_path"] = chosen
    c1, c2 = st.columns([1, 2])
    c1.button("Retake check", on_click=_go, args=(2,), width="stretch")
    if c2.button("Create my Student ID", type="primary", width="stretch"):
        with session.db_guard():
            profile = models.create_profile(
                s["name"], s["goal"], result["level"], learning_path=chosen,
                recommended_path=result["recommended_path"], readiness=result)
        s["profile"] = profile
        _go(4)
        st.rerun()


def _step_student_id() -> None:
    s = _state()
    profile = s["profile"]
    st.markdown(f"#### Welcome to ML Mentor AI, {profile['student_name'].split()[0]}")
    st.markdown("This is your **Student ID**. You'll need it to continue on another day or device.")
    st.code(profile["student_id"], language=None)
    st.warning("**Save it now.** Write it down or take a screenshot. There are no passwords in this "
               "version, so your Student ID is how you return to your progress.")
    saved = st.checkbox("I've saved my Student ID")
    if st.button("Start learning", type="primary", width="stretch", disabled=not saved):
        session.start_session(profile)
        path = cm.get_path(profile["learning_path"])
        st.session_state["flash"] = (f"You're set up. Your first path is **{path['title']}**. "
                                     f"Your Student ID is `{profile['student_id']}`.")
        st.rerun()


def _returning() -> None:
    with st.form("resume"):
        raw = st.text_input("Your Student ID", placeholder="MLA-2026-0001")
        go_btn = st.form_submit_button("Continue learning", type="primary", width="stretch")
    if go_btn:
        try:
            sid = models.normalize_student_id(raw)
        except ValueError as exc:
            st.error(str(exc))
            return
        with session.db_guard():
            profile = models.get_profile(sid)
        if not profile:
            st.error("We couldn't find that Student ID. Check for typos, or start as a new learner.")
            return
        session.start_session(profile)
        st.session_state["flash"] = (f"Welcome back, {profile['student_name'].split()[0]}. "
                                     "Your progress has been restored.")
        st.rerun()
    st.caption("Lost your ID? Ask your instructor. They can look it up in Supabase by your name.")


def onboarding_page() -> None:
    """Welcome page: new-learner wizard or resume with an existing Student ID."""
    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        page_header("ML Mentor AI", "Your personal AI machine learning instructor. "
                    "Learn, build, get feedback, become an ML engineer.", eyebrow="AfriCDSA")
        service_notices()
        step = _state()["step"]
        if step > 1:  # mid-wizard: keep the learner focused
            _progress_header(step)
            {2: _step_assessment, 3: _step_results, 4: _step_student_id}[step]()
            return
        new_tab, back_tab = st.tabs(["I'm new here", "I have a Student ID"])
        with new_tab:
            _progress_header(1)
            _step_about()
        with back_tab:
            _returning()
        st.caption("No account or password needed. Please don't enter sensitive personal information.")

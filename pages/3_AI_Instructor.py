"""AI Instructor: Socratic chat tutor that always knows the learner's current
learning path, module and lesson, and keeps its answers aligned to that lesson.

The lesson focus defaults to the learner's current lesson (in progress, or next
up in their active path). Conversation memory lives in
st.session_state["chats"], one thread per lesson, for the whole session.
"""

import streamlit as st

from components.session import db_guard, require_learner
from components.ui import hero, open_lesson, service_notices
from services import ai_instructor
from services import curriculum_manager as cm
from services import progress_tracker as pt
from services.prompts import QUICK_PROMPTS

learner = require_learner()
sid = learner["student_id"]
with db_guard():
    summary = pt.get_summary(sid)
completed = summary["completed_ids"]
st.session_state.setdefault("chats", {})

# --- Which lesson are we on? -------------------------------------------------
lessons = cm.all_lessons()
lesson_ids = [l["id"] for l in lessons]
requested = st.session_state.pop("instructor_lesson", None)
if requested in lesson_ids:
    st.session_state["instructor_ctx"] = requested
if st.session_state.get("instructor_ctx") not in lesson_ids:
    current = pt.recommended_lesson(sid, learner["learning_path"], summary) or lessons[0]
    st.session_state["instructor_ctx"] = current["id"]


def _label(lesson_id: str) -> str:
    l = cm.get_lesson(lesson_id)
    mark = "✅ " if lesson_id in completed else ("🟡 " if lesson_id in summary["in_progress_ids"] else "")
    return f"{mark}{l['path_title']} › M{l['module_number']} {l['module_title']} › {l['title']}"


with st.sidebar:
    st.markdown("### 📍 Lesson focus")
    lesson_id = st.selectbox("Current lesson", lesson_ids, format_func=_label,
                             key="instructor_ctx", label_visibility="collapsed")
    if st.button("🗑️ Clear this conversation", width="stretch"):
        st.session_state["chats"].pop(lesson_id, None)
        st.rerun()
    st.caption("Each lesson has its own conversation for this session.")

lesson = cm.get_lesson(lesson_id)
ctx = ai_instructor.lesson_context(lesson, completed)

hero("🧑‍🏫 AI Instructor",
     "I'll ask before I tell. Think out loud, make guesses, and we'll build understanding together.")
service_notices(ai=True)

with st.container(border=True):
    a, b = st.columns([4, 1])
    a.markdown(
        f"<span class='mm-pill'>{ctx['path_title']} · {ctx['path_progress']}</span>"
        f"<span class='mm-pill'>Module {ctx['module_number']}/{ctx['module_count']}: "
        f"{ctx['module_title']}</span>"
        f"<span class='mm-pill'>Lesson {ctx['lesson_number']}/{ctx['lesson_count']} · "
        f"{ctx['lesson_status']}</span>", unsafe_allow_html=True)
    a.markdown(f"**{lesson['title']}**: {lesson['objective']}")
    if b.button("Open lesson", width="stretch"):
        open_lesson(lesson)

history: list[dict[str, str]] = st.session_state["chats"].setdefault(lesson_id, [])
if not history:
    history.append({"role": "assistant",
                    "content": ai_instructor.welcome_message(lesson, learner, completed)})

for msg in history:
    with st.chat_message(msg["role"], avatar="🧑‍🏫" if msg["role"] == "assistant" else "🧑‍🎓"):
        st.markdown(msg["content"])

pending = None
if len(history) <= 2:
    cols = st.columns(len(QUICK_PROMPTS))
    for col, (label, text) in zip(cols, QUICK_PROMPTS.items()):
        if col.button(label, width="stretch"):
            pending = text

prompt = st.chat_input(f"Ask about {lesson['title']}, answer Mentor's question, or paste your code…") or pending

if prompt:
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar="🧑‍🏫"):
        reply = st.write_stream(ai_instructor.stream_reply(history, lesson, learner, completed))
    history.append({"role": "assistant",
                    "content": reply if isinstance(reply, str) else "".join(map(str, reply))})
    st.rerun()

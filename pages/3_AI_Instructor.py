"""AI Instructor: Socratic chat tutor that always knows the learner's current
learning path, module and lesson, and keeps its answers aligned to that lesson.

When a dataset is active (Dataset Workspace, "Learn using this dataset"), the
instructor becomes the AI Dataset Mentor: it receives the dataset profile,
column names and sample rows, follows the 8-step Dataset Journey and teaches
the current lesson with the learner's own columns.

Conversation memory lives in st.session_state["chats"], one thread per
(lesson, dataset) pair, for the whole session.
"""

import streamlit as st

from components import ui
from components.decision_journal_ui import recap_list
from components.errors import render_ai_notice
from components.session import db_guard, require_learner
from database import models
from services import ai_instructor
from services import curriculum_manager as cm
from services import dataset_mentor as dm
from services import progress_tracker as pt
from services.prompts import QUICK_PROMPTS

DATASET_PROMPTS = {
    "Guide me through this step": "Guide me through this step of the journey using my dataset.",
    "Apply this lesson to my data": "Show me how this lesson applies to my dataset's columns.",
    "Give me code to run": "Give me a short piece of code to run on my dataset for this step.",
    "Next step": "I've finished this step. What should I look at next?",
}

learner = require_learner()
sid = learner["student_id"]
with db_guard():
    summary = pt.get_summary(sid)
completed = summary["completed_ids"]
st.session_state.setdefault("chats", {})
active = st.session_state.get("active_dataset")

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
    status = ("completed" if lesson_id in completed
              else "in progress" if lesson_id in summary["in_progress_ids"] else "")
    suffix = f"  ({status})" if status else ""
    return f"{l['path_title']} / M{l['module_number']} {l['module_title']} / {l['title']}{suffix}"


ui.page_header("AI Instructor",
               "Dataset Mentor: teaching this lesson with your own data." if active else
               "Questions first, then explanations. Think out loud and make guesses.",
               eyebrow="Learn")
ui.service_notices(ai=True)

top_l, top_r1, top_r2 = st.columns([4, 1, 1], vertical_alignment="bottom")
lesson_id = top_l.selectbox("Lesson focus", lesson_ids, format_func=_label, key="instructor_ctx")
lesson = cm.get_lesson(lesson_id)
ctx = ai_instructor.lesson_context(lesson, completed)
if top_r1.button("Open lesson", width="stretch"):
    ui.open_lesson(lesson)
chat_key = f"{lesson_id}|{active['id'] if active else ''}"
if top_r2.button("Clear chat", width="stretch"):
    st.session_state["chats"].pop(chat_key, None)
    st.rerun()

st.html(f"<div class='mm-meta'>{ui.esc(ctx['path_title'])} ({ui.esc(ctx['path_progress'])}), "
        f"module {ctx['module_number']} of {ctx['module_count']}, lesson {ctx['lesson_number']} of "
        f"{ctx['lesson_count']}, {ui.esc(ctx['lesson_status'])}. {ui.esc(lesson['objective'])}</div>")

# --- Active dataset: journey stepper -----------------------------------------
dataset_ctx = None
if active:
    profile = active["profile"]
    with st.container(border=True):
        a, b = st.columns([5, 1], vertical_alignment="center")
        a.html(f"<div class='mm-label'>Active dataset</div>"
               f"<div><strong>{ui.esc(active['filename'])}</strong> "
               f"<span class='mm-meta'>{profile['rows']:,} rows, {profile['columns']} columns</span></div>")
        if b.button("Stop using dataset", type="tertiary"):
            st.session_state.pop("active_dataset", None)
            st.rerun()
        labels = [f"{i + 1}. {s.short}" for i, s in enumerate(dm.JOURNEY)]
        choice = st.segmented_control("Dataset Journey", labels, default=labels[active["stage"]],
                                      key=f"journey_{active['id']}", width="stretch")
        stage = labels.index(choice) if choice else active["stage"]
        if stage != active["stage"]:
            active["stage"] = stage
            with db_guard():
                models.set_upload_stage(sid, active["id"], stage)
        step = dm.step(stage)
        st.caption(f"Step {stage + 1} of {dm.STEP_COUNT}: {step.title}. {step.goal}")
        with db_guard():
            decisions = models.get_decisions(sid, active["id"])
        recaps = recap_list(decisions)
        with st.expander(f"Decision Journal ({len(recaps)} decision{'s' if len(recaps) != 1 else ''})"):
            if recaps:
                st.markdown("\n".join(f"- {r}" for r in recaps))
            else:
                st.caption("No decisions recorded yet. Your mentor will refer back to them once you do.")
            if st.button("Open Decision Journal", key="open_journal"):
                st.session_state["ws_open_upload"] = active["id"]
                st.switch_page("pages/7_Dataset_Workspace.py")
    dataset_ctx = {"profile": profile, "stage": active["stage"], "decisions": decisions}

# --- Conversation -------------------------------------------------------------
AVATARS = {"assistant": ":material/school:", "user": ":material/person:"}
history: list[dict[str, str]] = st.session_state["chats"].setdefault(chat_key, [])
if not history:
    history.append({"role": "assistant",
                    "content": ai_instructor.welcome_message(lesson, learner, completed, dataset_ctx)})

for msg in history:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])

# AI fallback: the last reply came from local guidance; offer a retry without reloading.
retry = False
last = history[-1] if history else None
if last and last.get("fallback") and len(history) >= 2 and history[-2]["role"] == "user":
    if render_ai_notice(last["error"], key=f"retry_{chat_key}_{len(history)}"):
        history.pop()  # drop the fallback reply; the learner's question stays
        retry = True


def respond(question_history: list[dict]) -> None:
    """Stream a reply for the conversation and store it (marked when it is a fallback)."""
    status: dict = {}
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        reply = st.write_stream(ai_instructor.stream_reply(question_history, lesson, learner, completed,
                                                           dataset_ctx, status=status))
    message = {"role": "assistant", "content": reply if isinstance(reply, str) else "".join(map(str, reply))}
    if status.get("error"):
        message.update(fallback=True, error=status["error"].as_dict())
    question_history.append(message)
    st.rerun()


if retry:
    respond(history)

pending = None
quick = DATASET_PROMPTS if active else QUICK_PROMPTS
if len(history) <= 2 or active:
    cols = st.columns(len(quick))
    for col, (label, text) in zip(cols, quick.items()):
        if col.button(label, width="stretch", key=f"quick_{label}"):
            pending = text

placeholder = (f"Ask about {active['filename']} or answer the question above" if active
               else f"Ask about {lesson['title']}, answer the question above, or paste your code")
prompt = st.chat_input(placeholder) or pending

if prompt:
    if pending == DATASET_PROMPTS["Next step"] and active and active["stage"] < dm.STEP_COUNT - 1:
        active["stage"] += 1
        with db_guard():
            models.set_upload_stage(sid, active["id"], active["stage"])
        st.session_state.pop(f"journey_{active['id']}", None)
        dataset_ctx = {"profile": active["profile"], "stage": active["stage"], "decisions": decisions}
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)
    respond(history)

"""Learning Paths: catalogue → path (modules) → lesson (I DO / WE DO / YOU DO / Reflect)."""

import streamlit as st

from components import session
from components.session import db_guard, require_learner
from components.ui import hero
from services import curriculum_manager as cm
from services import progress_tracker as pt

learner = require_learner()
sid = learner["student_id"]
with db_guard():
    summary = pt.get_summary(sid)
completed = summary["completed_ids"]
in_progress = summary["in_progress_ids"]
CONFIDENCE = ["😟 Lost", "🤔 Shaky", "🙂 Okay", "😀 Good", "🚀 Confident"]


def status_icon(lesson_id: str) -> str:
    if lesson_id in completed:
        return "✅"
    return "🟡" if lesson_id in in_progress else "⚪"


def go_catalogue() -> None:
    st.session_state.pop("lp_path", None)
    st.session_state.pop("lp_lesson", None)


def go_path(path_id: str) -> None:
    st.session_state["lp_path"] = path_id
    st.session_state.pop("lp_lesson", None)


def go_lesson(lesson_id: str) -> None:
    st.session_state["lp_lesson"] = lesson_id
    with db_guard():
        pt.start_lesson(sid, lesson_id)


# ---------------------------------------------------------------------------
# View 1: path cards
# ---------------------------------------------------------------------------
def render_catalogue() -> None:
    hero("🗺️ Learning Paths", "Pick a path. Every lesson follows I DO → WE DO → YOU DO → Reflect.")
    recommended = cm.path_for_goal(learner["goal"], learner["level"])
    paths = list(cm.load_paths().values())
    for start in range(0, len(paths), 3):
        cols = st.columns(3)
        for col, path in zip(cols, paths[start: start + 3]):
            stats = summary["paths"][path["id"]]
            is_active = learner["learning_path"] == path["id"]
            pills = [path["level"], f"⏱ ~{path['estimated_hours']} h", f"{len(path['modules'])} modules"]
            if is_active:
                pills.append("★ Active")
            if path["id"] == recommended and not is_active:
                pills.append("🎯 Fits your goal")
            with col.container(border=True):
                st.markdown(f"### {path['icon']} {path['title']}")
                st.markdown("".join(f"<span class='mm-pill'>{p}</span>" for p in pills),
                            unsafe_allow_html=True)
                st.write(path["description"])
                st.progress(stats["pct"] / 100,
                            text=f"{stats['completed']}/{stats['total']} lessons · {stats['pct']}%")
                b1, b2 = st.columns(2)
                b1.button("Open", key=f"open_{path['id']}", type="primary", width="stretch",
                          on_click=go_path, args=(path["id"],))
                if not is_active and b2.button("Set active", key=f"act_{path['id']}",
                                               width="stretch"):
                    session.set_learning_path(path["id"])
                    st.toast(f"{path['title']} is now your active path")
                    st.rerun()


# ---------------------------------------------------------------------------
# View 2: modules and lessons of one path
# ---------------------------------------------------------------------------
def render_path(path_id: str) -> None:
    path = cm.get_path(path_id)
    stats = summary["paths"][path_id]
    st.button("← All paths", on_click=go_catalogue)
    hero(f"{path['icon']} {path['title']}", path["description"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Progress", f"{stats['pct']}%")
    c2.metric("Lessons", f"{stats['completed']}/{stats['total']}")
    c3.metric("Estimated time", f"~{path['estimated_hours']} h")
    with st.container(border=True):
        st.markdown("**🎯 By the end of this path you will be able to:**")
        st.markdown("\n".join(f"- {o}" for o in path["outcomes"]))
    if learner["learning_path"] != path_id and st.button("★ Make this my active path"):
        session.set_learning_path(path_id)
        st.rerun()

    for m_idx, module in enumerate(path["modules"], start=1):
        ids = [l["id"] for l in module["lessons"]]
        done = sum(i in completed for i in ids)
        earlier_done = all(l["id"] in completed for m in path["modules"][: m_idx - 1]
                           for l in m["lessons"])
        with st.expander(f"Module {m_idx}: {module['module']}  ·  {done}/{len(ids)}",
                         expanded=done < len(ids) and earlier_done):
            for lesson in module["lessons"]:
                a, b = st.columns([5, 1])
                a.markdown(f"{status_icon(lesson['id'])} **{lesson['title']}**  \n"
                           f"<span class='mm-muted'>{lesson['objective']} "
                           f"· ~{lesson.get('duration_min', 30)} min</span>",
                           unsafe_allow_html=True)
                b.button("Open", key=f"lesson_{lesson['id']}", width="stretch",
                         on_click=go_lesson, args=(lesson["id"],))
            if module.get("outcomes"):
                st.caption("Outcomes: " + " · ".join(module["outcomes"]))
            if module.get("exercises"):
                st.markdown("**Module exercises**")
                for ex in module["exercises"]:
                    st.markdown(f"- {ex}")
            if module.get("resources"):
                st.markdown("**Resources**")
                for r in module["resources"]:
                    st.markdown(f"- [{r['title']}]({r['url']})")


# ---------------------------------------------------------------------------
# View 3: one lesson
# ---------------------------------------------------------------------------
def render_lesson(lesson_id: str) -> None:
    lesson = cm.get_lesson(lesson_id)
    if not lesson:
        go_catalogue()
        st.rerun()
    lessons = cm.path_lessons(lesson["path_id"])
    idx = next(i for i, l in enumerate(lessons) if l["id"] == lesson_id)

    st.button(f"← {lesson['path_title']}", on_click=go_path, args=(lesson["path_id"],))
    st.markdown(f"<span class='mm-pill'>Module {lesson['module_number']}: {lesson['module_title']}</span>"
                f"<span class='mm-pill'>Lesson {idx + 1} of {len(lessons)}</span>"
                f"<span class='mm-pill'>~{lesson.get('duration_min', 30)} min</span>",
                unsafe_allow_html=True)
    hero(f"{status_icon(lesson_id)} {lesson['title']}", f"🎯 {lesson['objective']}")

    t1, t2, t3, t4 = st.tabs(["1 · I DO: Explanation", "2 · WE DO: Guided Example",
                              "3 · YOU DO: Practice", "4 · Reflect"])
    with t1:
        st.markdown(lesson["explanation"])
    with t2:
        st.markdown("Read the code line by line. **Predict the output before you run it** "
                    "in your own notebook, then compare.")
        st.code(lesson["guided_example"], language="python")
    with t3:
        st.markdown(f"#### Your task\n{lesson['practice_task']}")
        st.caption("Tip: generate practice data in the Dataset Lab, then upload your notebook "
                   "to the Notebook Reviewer for feedback.")
        c1, c2 = st.columns(2)
        if c1.button("🧪 Open Dataset Lab", width="stretch"):
            st.switch_page("pages/4_Dataset_Lab.py")
        if c2.button("📝 Submit a notebook", width="stretch"):
            st.switch_page("pages/5_Notebook_Review.py")
    with t4:
        st.markdown(f"#### 💭 {lesson['reflection']}")
        prev = next((r for r in summary["progress_rows"] if r["lesson"] == lesson_id), None) or {}
        with st.form(f"complete_{lesson_id}"):
            reflection = st.text_area("Your reflection (saved to your learning journal)",
                                      value=prev.get("reflection") or "", height=120)
            confidence = st.select_slider(
                "How confident do you feel about this lesson?", options=[1, 2, 3, 4, 5],
                value=max(1, (prev.get("score") or 60) // 20),
                format_func=lambda v: CONFIDENCE[v - 1])
            done = st.form_submit_button("✅ Mark lesson complete", type="primary")
        if done:
            with db_guard():
                new_level = pt.complete_lesson(sid, lesson_id, confidence, reflection)
            st.toast("Lesson complete! 🎉")
            if new_level:
                session.set_level(new_level)
                st.balloons()
                st.toast(f"Level up! You are now {new_level}.")
            if confidence <= 2:
                st.session_state["lp_flash"] = ("Low confidence noted. Try this lesson with the "
                                                "AI Instructor before moving on.")
            if idx + 1 < len(lessons):
                go_lesson(lessons[idx + 1]["id"])
            st.rerun()

    st.divider()
    n1, n2, n3 = st.columns(3)
    if n1.button("🧑‍🏫 Learn this with the AI Instructor", type="primary", width="stretch"):
        st.session_state["instructor_lesson"] = lesson_id
        st.switch_page("pages/3_AI_Instructor.py")
    if idx > 0:
        n2.button("← Previous lesson", width="stretch", on_click=go_lesson,
                  args=(lessons[idx - 1]["id"],))
    if idx + 1 < len(lessons):
        n3.button("Next lesson →", width="stretch", on_click=go_lesson,
                  args=(lessons[idx + 1]["id"],))
    if lesson_id in completed and st.button("↩️ Mark as not complete", type="tertiary"):
        with db_guard():
            pt.reopen_lesson(sid, lesson_id)
        st.rerun()


flash = st.session_state.pop("lp_flash", None)
if flash:
    st.info(flash)

if st.session_state.get("lp_lesson"):
    render_lesson(st.session_state["lp_lesson"])
elif st.session_state.get("lp_path") and cm.get_path(st.session_state["lp_path"]):
    render_path(st.session_state["lp_path"])
else:
    render_catalogue()

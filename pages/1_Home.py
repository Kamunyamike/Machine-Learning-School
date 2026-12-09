"""Home: current path and lesson, continue learning, next step, recent activity, progress overview."""

import streamlit as st

from components import ui
from components.session import db_guard, require_learner
from services import curriculum_manager as cm
from services import home_feed as hf
from services import progress_tracker as pt

learner = require_learner()
sid = learner["student_id"]
with db_guard():
    summary = pt.get_summary(sid)
rec = pt.recommended_lesson(sid, learner["learning_path"], summary)

ui.page_header(f"Welcome back, {learner['student_name'].split()[0]}",
               f"Goal: {learner['goal']}", eyebrow=f"{learner['level']} learner")
flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)
ui.service_notices(ai=True)

# ---------------------------------------------------------------------------
# Current learning path and current lesson
# ---------------------------------------------------------------------------
path_id = learner["learning_path"] if cm.get_path(learner["learning_path"] or "") else None
left, right = st.columns([1, 1.35], gap="large")

with left:
    ui.section("Current learning path")
    if path_id:
        p = summary["paths"][path_id]
        modules = cm.path_progress(path_id, summary["completed_ids"])
        st.html(ui.card(
            p["title"], label=f"{p['pct']}% complete",
            body=(ui.progress_bar(p["pct"])
                  + f"<p class='mm-meta'>{p['completed']} of {p['total']} lessons, "
                    f"{modules['modules_completed']} of {modules['modules_total']} modules</p>"),
            body_is_html=True))
    else:
        st.html(ui.card("No path selected", "Choose a learning path to get a structured plan."))
    if st.button("Browse learning paths", width="stretch"):
        st.switch_page("pages/2_Learning_Paths.py")

with right:
    ui.section("Current lesson")
    with st.container(border=True):
        if rec:
            status = "In progress" if rec["id"] in summary["in_progress_ids"] else "Up next"
            st.html(f"<div class='mm-label'>{ui.esc(status)}, {ui.esc(rec['path_title'])}</div>"
                    f"<h3 style='margin:.25rem 0 .35rem'>{ui.esc(rec['title'])}</h3>"
                    f"<div class='mm-meta'>Module {rec['module_number']}: {ui.esc(rec['module_title'])}, "
                    f"about {rec.get('duration_min', 30)} min</div>"
                    f"<p style='margin:.6rem 0 0'>{ui.esc(rec['objective'])}</p>")
            b1, b2 = st.columns(2)
            if b1.button("Continue learning", type="primary", width="stretch"):
                ui.open_lesson(rec)
            if b2.button("Learn with the AI Instructor", width="stretch"):
                st.session_state["instructor_lesson"] = rec["id"]
                st.switch_page("pages/3_AI_Instructor.py")
        else:
            st.markdown("You have completed every lesson in the curriculum.")

# ---------------------------------------------------------------------------
# Recommended next step and recent activity
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1.35], gap="large")
with left:
    ui.section("Recommended next step")
    step = hf.next_step(summary, rec)
    with st.container(border=True):
        st.html(f"<h4 style='margin:0 0 .35rem'>{ui.esc(step['title'])}</h4>"
                f"<p class='mm-muted' style='margin:0'>{ui.esc(step['reason'])}</p>")
        if st.button(step["action"], key="next_step", width="stretch"):
            if step["page"] == "lesson" and rec:
                ui.open_lesson(rec)
            st.switch_page(hf.PAGE_PATHS[step["page"]])

with right:
    ui.section("Recent activity")
    feed = hf.recent_activity(summary)
    if feed:
        st.html(ui.item_list(((f"{i['kind']}: {i['text']}", ui.fmt_date(i["when"])) for i in feed)))
    else:
        st.caption("Nothing yet. Your lessons, datasets and reviews will appear here.")

# ---------------------------------------------------------------------------
# Progress overview
# ---------------------------------------------------------------------------
ui.section("Progress overview")
earned = [b for b in summary["badges"] if b["earned"]]
ui.render_cards([
    ui.stat_card("Overall completion", f"{summary['overall_pct']}%",
                 f"{summary['lessons_completed']} of {summary['lessons_total']} lessons",
                 pct=summary["overall_pct"]),
    ui.stat_card("Level", learner["level"], f"Goal: {learner['goal']}"),
    ui.stat_card("Notebook score",
                 f"{summary['avg_review_score']}" if summary["notebooks_reviewed"] else "None yet",
                 f"Average of {summary['notebooks_reviewed']} reviews" if summary["notebooks_reviewed"]
                 else "Submit a notebook for feedback"),
    ui.stat_card("Badges", f"{len(earned)} of {len(summary['badges'])}",
                 earned[-1]["name"] if earned else "Complete a lesson to earn the first"),
])
if st.button("View full progress", key="to_progress"):
    st.switch_page("pages/6_My_Progress.py")

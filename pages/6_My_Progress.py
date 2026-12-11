"""My Progress: stats, Plotly charts, skill badges, milestones, reflection journal."""

import streamlit as st

from components import session
from components.session import db_guard, require_learner
from components.onboarding import assessment_form, result_summary
from components import reasoning_dashboard, ui
from components.ui import fmt_date
from database import models
from services import curriculum_manager as cm
from services import progress_charts as charts
from services import progress_tracker as pt
from services import readiness_assessment as ra

learner = require_learner()
sid = learner["student_id"]
name = learner["student_name"]
with db_guard():
    s = pt.get_summary(sid)
    profile = models.get_profile(sid)

ui.page_header("My Progress",
               f"{name}, {learner['level']} learner. Goal: {learner['goal']}. "
               f"Learning since {fmt_date(profile['created_at'])}.", eyebrow=f"Progress  /  {sid}")

ui.render_cards([
    ui.stat_card("Completion", f"{s['overall_pct']}%",
                 f"{s['lessons_completed']} of {s['lessons_total']} lessons", pct=s["overall_pct"]),
    ui.stat_card("Datasets", s["datasets_generated"] + s["datasets_uploaded"],
                 f"{s['datasets_generated']} generated, {s['datasets_uploaded']} uploaded"),
    ui.stat_card("Notebook reviews", s["notebooks_reviewed"]),
    ui.stat_card("Best review score", f"{s['best_review_score']}" if s["notebooks_reviewed"] else "None yet"),
])

HINTS = {"activity": "Complete a lesson to see your learning timeline here.",
         "skills": "Skills appear here as you complete lessons.",
         "reviews": "Submit a notebook to track your review scores."}


def show(fig, key: str, hint: str) -> None:
    """Render a Plotly figure from services.progress_charts, or a hint when it is empty."""
    if fig is None:
        st.caption(hint)
    else:
        ui.chart(fig, key=key)


ui.section("Charts")
left, right = st.columns(2)
with left:
    show(charts.completion_by_path(s), "paths_chart", "")
with right:
    show(charts.activity_timeline(s), "activity_chart", HINTS["activity"])
left, right = st.columns(2)
with left:
    show(charts.skills_developed(s), "skills_chart", HINTS["skills"])
with right:
    show(charts.review_scores(s), "reviews_chart", HINTS["reviews"])
left, right = st.columns(2)
with left:
    show(charts.activity_mix(s), "activity_mix_chart", "")
with right:
    active = learner["learning_path"] or "machine_learning"
    show(charts.module_completion(cm.path_progress(active, s["completed_ids"])),
         "modules_chart", "")

# Reasoning growth across every Decision Journal and prediction, computed locally.
if s.get("decisions"):
    with db_guard():
        all_predictions = models.get_predictions(sid)
    reasoning_dashboard.render(s["decisions"], {u["id"]: u["profile"] for u in s.get("uploads", [])},
                               all_predictions)

earned = sum(b["earned"] for b in s["badges"])
ui.section(f"Skill badges: {earned} of {len(s['badges'])} earned")
half = (len(s["badges"]) + 1) // 2
for col, badges in zip(st.columns(2, gap="large"), (s["badges"][:half], s["badges"][half:])):
    col.html("<ul class='mm-list'>" + "".join(
        f"<li><span><span class='mm-dot {'done' if b['earned'] else ''}'></span>"
        f"<strong>{ui.esc(b['name'])}</strong></span>"
        f"<span class='mm-meta'>{ui.esc(b['description'])}</span></li>" for b in badges) + "</ul>")

left, right = st.columns(2, gap="large")
with left:
    ui.section("Milestones")
    st.html("<ul class='mm-list'>" + "".join(
        f"<li><span><span class='mm-dot {'done' if m['reached'] else ''}'></span>{ui.esc(m['label'])}</span>"
        f"<span class='mm-meta'>{'Reached' if m['reached'] else ''}</span></li>"
        for m in s["milestones"]) + "</ul>")
    nxt = next((m for m in s["milestones"] if not m["reached"]), None)
    if nxt:
        st.caption(f"{nxt['threshold'] - s['lessons_completed']} more lesson(s) to the next milestone.")
with right:
    ui.section("Reflection journal")
    reflections = [r for r in s["progress_rows"] if r.get("reflection")]
    if not reflections:
        st.caption("Your lesson reflections will be collected here.")
    for r in reversed(reflections[-10:]):
        lesson = cm.get_lesson(r["lesson"])
        with st.expander(f"{lesson['title'] if lesson else r['lesson']}  ({fmt_date(r['updated_at'])})"):
            st.write(r["reflection"])

ui.section("Learning readiness")
readiness = learner.get("readiness")
if readiness:
    st.caption(f"Assessment taken {fmt_date(readiness.get('taken_at'))}")
    result_summary(readiness, "progress")
    rec = readiness["recommended_path"]
    if learner["learning_path"] != rec and st.button(
            f"Switch my active path to {cm.get_path(rec)['title']}"):
        session.set_learning_path(rec)
        st.rerun()
else:
    st.caption("You haven't taken the readiness assessment yet.")
if not st.session_state.get("retaking"):
    if st.button("Retake the readiness assessment"):
        st.session_state["retaking"] = True
        st.rerun()
else:
    def _save(answers):
        result = ra.assess(answers, (readiness or {}).get("experience", learner["level"]),
                           learner["goal"])
        with db_guard():
            models.update_profile(sid, readiness=result, recommended_path=result["recommended_path"])
        st.session_state["retaking"] = False
        st.toast("Assessment saved. Your recommendation is updated.")
        st.rerun()
    assessment_form("retake", _save)
    if st.button("Cancel"):
        st.session_state["retaking"] = False
        st.rerun()

ui.section("Settings")
with st.expander("Learning goal and data"):
    goals = list(cm.GOALS)
    new_goal = st.selectbox("Learning goal", goals,
                            index=goals.index(learner["goal"]) if learner["goal"] in goals else 0)
    if new_goal != learner["goal"] and st.button("Save goal"):
        with db_guard():
            models.update_profile(sid, goal=new_goal)
        st.session_state["goal"] = new_goal
        st.toast("Goal updated")
        st.rerun()
    st.markdown("**Delete my data.** This permanently removes your profile, progress, reviews, "
                "datasets and stored files.")
    confirm = st.text_input(f"Type your Student ID ({sid}) to confirm", key="delete_confirm")
    if st.button("Delete everything", type="secondary", disabled=confirm.strip().upper() != sid):
        with db_guard():
            models.delete_profile(sid)
        session.end_session()
        st.rerun()

"""Home: personalised welcome, level, goal, completion, recent reviews, Continue Learning."""

import pandas as pd
import streamlit as st

from components.session import db_guard, require_learner
from components.ui import fmt_date, hero, open_lesson, service_notices
from services import curriculum_manager as cm
from services import progress_tracker as pt

learner = require_learner()
sid = learner["student_id"]
name = learner["student_name"]
with db_guard():
    summary = pt.get_summary(sid)

hero(f"Hello, {name.split()[0]} 👋", "Learn. Build. Get Feedback. Become an ML Engineer.")
flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)
service_notices(ai=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Learning level", learner["level"])
c2.metric("Overall completion", f"{summary['overall_pct']}%",
          help=f"{summary['lessons_completed']} of {summary['lessons_total']} lessons")
c3.metric("Lessons completed", summary["lessons_completed"])
c4.metric("Avg. notebook score",
          f"{summary['avg_review_score']}/100" if summary["notebooks_reviewed"] else "-")
st.markdown(f"🎯 **Your goal:** {learner['goal']}")

st.divider()
left, right = st.columns([1.4, 1])

with left:
    st.subheader("📍 Continue learning")
    path_id = learner["learning_path"]
    if path_id and cm.get_path(path_id):
        p = summary["paths"][path_id]
        st.markdown(f"**Active path:** {p['icon']} {p['title']}")
        st.progress(p["pct"] / 100, text=f"{p['completed']}/{p['total']} lessons · {p['pct']}%")

    rec = pt.recommended_lesson(sid, path_id, summary)
    if rec:
        status = "in progress" if rec["id"] in summary["in_progress_ids"] else "up next"
        with st.container(border=True):
            st.markdown(f"<span class='mm-pill'>{status}</span>"
                        f"<span class='mm-pill'>{rec['path_title']}</span>", unsafe_allow_html=True)
            st.markdown(f"### {rec['title']}")
            st.markdown(f"<span class='mm-muted'>Module {rec['module_number']}: "
                        f"{rec['module_title']} · ~{rec.get('duration_min', 30)} min</span>",
                        unsafe_allow_html=True)
            st.write(rec["objective"])
            b1, b2 = st.columns(2)
            if b1.button("▶️ Continue Learning", type="primary", width="stretch"):
                open_lesson(rec)
            if b2.button("🧑‍🏫 Learn it with the AI Instructor", width="stretch"):
                st.session_state["instructor_lesson"] = rec["id"]
                st.switch_page("pages/3_AI_Instructor.py")
    else:
        st.success("🎉 You've completed every lesson in the school. Incredible work!")

with right:
    st.subheader("📝 Recent reviews")
    reviews = summary["reviews"][:3]
    if reviews:
        st.dataframe(
            pd.DataFrame([{"Notebook": r["filename"], "Score": r["score"],
                           "Date": fmt_date(r["created_at"])} for r in reviews]),
            hide_index=True,
            column_config={"Score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%d")})
    else:
        st.caption("No notebook reviews yet. Upload a notebook to get instructor feedback.")
    if st.button("Review a notebook", width="stretch"):
        st.switch_page("pages/5_Notebook_Review.py")

    st.subheader("🏅 Latest badges")
    earned = [b for b in summary["badges"] if b["earned"]]
    if earned:
        st.markdown(" ".join(f"{b['icon']} **{b['name']}**" for b in earned[-4:]))
    else:
        st.caption("Complete your first lesson to earn the 🌱 First Step badge.")

st.divider()
st.subheader("Quick start")
q1, q2, q3 = st.columns(3)
with q1:
    st.markdown("**🗺️ Learning Paths**  \nStructured lessons: explanation, guided example, "
                "practice task and reflection.")
    if st.button("Browse paths", width="stretch"):
        st.switch_page("pages/2_Learning_Paths.py")
with q2:
    st.markdown("**🧪 Dataset Lab**  \nGenerate messy, realistic datasets from African contexts "
                "to practise cleaning and modelling.")
    if st.button("Generate a dataset", width="stretch"):
        st.switch_page("pages/4_Dataset_Lab.py")
with q3:
    st.markdown("**🧑‍🏫 AI Instructor**  \nAsk anything. Your instructor answers with questions "
                "first, then guides you step by step.")
    if st.button("Ask a question", width="stretch"):
        st.switch_page("pages/3_AI_Instructor.py")

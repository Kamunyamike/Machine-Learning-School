"""Dataset Workspace: the project roadmap and the Project Coach (predict, then compare).

roadmap_section() shows the learner's project from day one: title, target, difficulty,
estimated time, the seven-stage workflow with progress, recommended models and learning
outcomes. coach_section() runs the predict-then-compare challenges for each stage: the
learner commits to a choice, an expectation and a reason before any recommendation is
shown, then sees their prediction next to the mentor's choice and the actual result.
"""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from components import ui
from components.schema_guard import feature_notice
from components.session import db_guard
from database import models
from services import decision_journal as dj
from services import project_coach as pc
from services import project_roadmap as pr

STAGE_LABELS = {k: pr.STAGE_TITLES[k] for k in pc.STAGES}
CLOSENESS_CLASS = {pc.SPOT_ON: "pass", pc.CLOSE: "warn", pc.OFF: "fail"}
VERDICT_CLASS = {dj.APPROPRIATE: "pass", dj.CONSIDER: "warn", dj.RISKY: "fail"}
FLASH = "coach_flash"


def roadmap_section(road: pr.Roadmap) -> None:
    """The project roadmap card."""
    ui.section("Your project roadmap")
    target = (f"<code>{ui.esc(road.target)}</code>" + (" (suggested)" if road.target_is_suggestion else "")
              if road.target else "not chosen yet")
    steps = "".join(
        f"<span style='margin-right:1.1rem;white-space:nowrap'><span class='mm-dot "
        f"{'done' if s.status == pr.DONE else 'active' if s.status == pr.CURRENT else ''}'></span>"
        f"{'<strong>' if s.status == pr.CURRENT else ''}{i}. {ui.esc(s.title)}"
        f"{'</strong>' if s.status == pr.CURRENT else ''}</span>" for i, s in enumerate(road.stages, 1))
    st.html(
        f"<div style='font-size:1.25rem;font-weight:650;margin-bottom:.2rem'>{ui.esc(road.title)}</div>"
        f"<div class='mm-meta'>Target: {target} &nbsp;|&nbsp; {ui.esc(road.task.title())} &nbsp;|&nbsp; "
        f"Difficulty: <strong>{ui.esc(road.difficulty)}</strong> &nbsp;|&nbsp; Estimated time: "
        f"<strong>{ui.esc(road.time_label)}</strong></div>"
        f"<div class='mm-meta' style='margin-top:.2rem'>Why {ui.esc(road.difficulty.lower())}: "
        f"{ui.esc('; '.join(road.difficulty_reasons))}.</div>"
        f"<div style='margin:.8rem 0 .3rem'>{ui.progress_bar(road.progress)}</div>"
        f"<div class='mm-meta' style='margin-bottom:.4rem'>{steps}</div>")
    for note in road.notes:
        st.caption(note)
    current = next((s for s in road.stages if s.status == pr.CURRENT), None)
    left, mid, right = st.columns([1.3, 1, 1])
    with left:
        if current:
            st.html(f"<span class='mm-label'>Now: {ui.esc(current.title)}</span>"
                    f"<div style='margin:.3rem 0'>{ui.esc(current.goal)}</div><ul class='mm-list'>"
                    + "".join(f"<li>{ui.esc(t)}</li>" for t in current.tasks) + "</ul>")
        else:
            st.html("<span class='mm-label'>All stages complete</span><div>Your project is ready to publish "
                    "from the Portfolio Builder.</div>")
    mid.html("<span class='mm-label'>Recommended models</span><ul class='mm-list'>" + "".join(
        f"<li style='display:block'><strong>{ui.esc(m['name'])}</strong><div class='mm-meta'>{ui.esc(m['why'])}</div></li>"
        for m in road.models) + "</ul>")
    right.html("<span class='mm-label'>Learning outcomes</span><ul class='mm-list'>"
               + "".join(f"<li>{ui.esc(o)}</li>" for o in road.outcomes) + "</ul>")
    with st.expander("All stages and tasks"):
        for i, s in enumerate(road.stages, 1):
            st.markdown(f"**{i}. {s.title}** ({'done' if s.status == pr.DONE else f'about {s.minutes} min'}): "
                        f"{s.goal}\n" + "\n".join(f"- {t}" for t in s.tasks))


def comparison(p: dict[str, Any]) -> None:
    """Prediction vs mentor and data, from a stored stage_predictions row."""
    d = p.get("details") or {}
    closeness = d.get("closeness")
    verdict = d.get("your_verdict")
    left, right = st.columns(2)
    left.html(
        "<span class='mm-label'>Your prediction</span>"
        f"<div style='margin-top:.3rem'><strong>{ui.esc(p['predicted_choice'])}</strong>"
        + (f" <span class='mm-meta mm-status-{VERDICT_CLASS[verdict]}'>{ui.esc(dj.VERDICT_LABEL[verdict])}</span>"
           if verdict else "") + "</div>"
        + (f"<div class='mm-meta'>Expected: {ui.esc(p['expectation'])}</div>" if p.get("expectation") else "")
        + f"<div style='margin-top:.3rem'>{ui.esc(p['reason'])}</div>"
        + (f"<div class='mm-meta' style='margin-top:.3rem'>Mentor on your choice: {ui.esc(d['your_why'])}</div>"
           if d.get("your_why") and p.get("mentor_choice") != p["predicted_choice"] else "")
        + (f"<div class='mm-meta'>Reasoning score: {d['reason_score']}/100</div>" if d.get("reason_score") is not None else ""))
    right.html(
        "<span class='mm-label'>Mentor and your data</span>"
        + (f"<div style='margin-top:.3rem'><strong>{ui.esc(p['mentor_choice'])}</strong>"
           f"<div class='mm-meta'>Because {ui.esc(d.get('mentor_why', '').rstrip('.'))}.</div></div>"
           if p.get("mentor_choice") else "")
        + (f"<div style='margin-top:.3rem'>Actual: <strong>{ui.esc(p['actual'])}</strong>"
           + (f" <span class='mm-meta mm-status-{CLOSENESS_CLASS[closeness]}'>your estimate was {ui.esc(closeness)}</span>"
              if closeness else "") + "</div>" if p.get("actual") else "")
        + f"<div class='mm-meta' style='margin-top:.3rem'>{ui.esc(d.get('actual_text', ''))}</div>")
    if d.get("takeaway"):
        st.html(f"<div style='margin-top:.5rem'>{ui.esc(d['takeaway'])}</div>")


def _record_buttons(sid: str, ch: pc.Challenge, p: dict[str, Any], view: dict[str, Any],
                    decisions: list[dict[str, Any]], ensure_saved: Callable[[], int | None]) -> None:
    current = dj.latest(decisions).get((ch.decision_type, p.get("subject") or ""))
    if current and current["choice"] == p["predicted_choice"]:
        st.caption("Recorded in your Decision Journal.")
        return
    c1, c2 = st.columns(2)
    if c1.button(f"Record {p['predicted_choice']} in my journal", key=f"coach_rec_{p['id']}", width="stretch"):
        upload_id = ensure_saved()
        if upload_id is not None and len(p["reason"].strip()) >= 10:
            details = dj.make_details(ch.decision_type, p["subject"], p["predicted_choice"], view.get("df"),
                                      view["profile"], decisions)
            with db_guard():
                models.add_decision(sid, upload_id, ch.decision_type, p["subject"], p["predicted_choice"],
                                    p["reason"], details)
            st.session_state[FLASH] = f"Recorded {p['predicted_choice']} in your Decision Journal."
            st.rerun()
    if p.get("mentor_choice") and p["mentor_choice"] != p["predicted_choice"] and c2.button(
            "Change my choice in the journal", key=f"coach_change_{p['id']}", width="stretch"):
        label = dj.DECISION_TYPES[ch.decision_type].label
        st.session_state["dj_type"] = label
        if ch.has_subject:
            st.session_state[f"dj_subject_{ch.decision_type}"] = p["subject"]
        st.session_state[f"dj_choice_{ch.decision_type}_{p['subject']}"] = p["mentor_choice"]
        st.session_state[FLASH] = ("The Decision Journal form below now shows the mentor's choice. Write your "
                                   "own reason for changing your mind, then record it.")
        st.rerun()


def challenge(sid: str, ch: pc.Challenge, view: dict[str, Any], decisions: list[dict[str, Any]],
              predictions: list[dict[str, Any]], ensure_saved: Callable[[], int | None]) -> None:
    """One predict-then-compare challenge."""
    profile, df = view["profile"], view.get("df")
    with st.container(border=True):
        st.html(f"<strong>{ui.esc(ch.title)}</strong>")
        subjects = pc.subjects(ch.key, profile, decisions)
        if not subjects:
            st.caption("Nothing to decide here for your dataset.")
            return
        subject = (st.selectbox("Column", subjects, key=f"coach_subj_{ch.key}") if ch.has_subject else "")
        spec = pc.spec(ch.key, subject, profile, decisions, df)
        if "locked" in spec:
            st.caption(spec["locked"])
            return
        last = pc.latest(predictions).get((ch.key, subject or ""))
        again = st.session_state.get(f"coach_again_{ch.key}_{subject}")
        if last and not again:
            comparison(last)
            if ch.decision_type:
                _record_buttons(sid, ch, last, view, decisions, ensure_saved)
            if st.button("Predict again", key=f"coach_again_btn_{last['id']}"):
                st.session_state[f"coach_again_{ch.key}_{subject}"] = True
                st.rerun()
            return
        st.caption("Make your call before you see the mentor's view." + (f" {spec['note']}" if spec.get("note") else ""))
        with st.form(f"coach_form_{ch.key}_{subject}", border=False):
            choice = st.selectbox(f"Your call: {spec['question']}", spec["options"], index=None,
                                  placeholder="Your choice")
            if spec["expect_kind"] == "number":
                expect = st.number_input(spec["expect"] + (f" ({spec['unit']})" if spec.get("unit") else ""),
                                         value=None, min_value=0.0, step=1.0, placeholder="Your estimate")
            else:
                expect = st.selectbox(spec["expect"], spec["expect_options"], index=None, placeholder="Your estimate")
            reason = st.text_area("Why?", height=70, placeholder="Use what you know about the data.")
            sent = st.form_submit_button("Compare with the mentor", type="primary")
        if sent:
            if choice is None or expect is None or len(reason.strip()) < 10:
                st.warning("Make a choice, give your estimate and write a short reason first: committing to a "
                           "prediction is what makes the comparison useful.")
                return
            upload_id = ensure_saved()
            if upload_id is None:
                return
            result = pc.compare(ch.key, subject, choice, expect, reason, profile, decisions, df)
            with db_guard():
                models.add_prediction(sid, upload_id, pc.record_fields(result, reason.strip()))
            st.session_state.pop(f"coach_again_{ch.key}_{subject}", None)
            st.rerun()


def coach_section(sid: str, view: dict[str, Any], decisions: list[dict[str, Any]],
                  predictions: list[dict[str, Any]], road: pr.Roadmap,
                  ensure_saved: Callable[[], int | None]) -> None:
    """The Project Coach for the dataset shown in the Workspace."""
    ui.section("Project Coach: predict, then compare")
    st.caption("At each stage, decide first: what would you choose, what do you expect to happen, and why? "
               "Then compare your thinking with the mentor's and with what your data actually shows.")
    if not models.table_available(models.PREDICTIONS_TABLE):
        feature_notice(models.PREDICTIONS_TABLE)
        return
    flash = st.session_state.pop(FLASH, None)
    if flash:
        st.success(flash)
    summary = pc.summary(predictions)
    if summary["count"]:
        st.caption(f"{summary['count']} predictions so far"
                   + (f"; you agreed with the mentor {summary['agreement']}% of the time" if summary["agreement"] is not None else "")
                   + (f"; your estimates were close {summary['accuracy']}% of the time" if summary["accuracy"] is not None else "")
                   + ".")
    default = road.current if road.current in STAGE_LABELS else "evaluation"
    labels = list(STAGE_LABELS.values())
    picked = st.segmented_control("Stage", labels, default=STAGE_LABELS.get(default, labels[0]), key="coach_stage")
    stage = next((k for k, v in STAGE_LABELS.items() if v == picked), default)
    for ch in [c for c in pc.CHALLENGES if c.stage == stage]:
        challenge(sid, ch, view, decisions, predictions, ensure_saved)

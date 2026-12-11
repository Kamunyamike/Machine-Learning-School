"""Decision Journal section of the Dataset Workspace.

The learner records each major choice with their reason. After recording,
they see what happened (measured on their data) and the mentor's assessment;
they can add their own note on what happened after. The journal exports as
a documented notebook and a project report.
"""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from components import ui
from components.schema_guard import feature_notice
from components.session import db_guard
from database import models
from services import decision_exports as dx
from components import theme_manager as tm
from services import decision_journal as dj
from services import decision_timeline as tl
from services import notebook_builder as nbb
from services import reflection_scoring as rs

MIN_REASON = 10
DOT = {dj.APPROPRIATE: "pass", dj.CONSIDER: "warn", dj.RISKY: "fail"}
FLASH_KEY = "journal_flash"
IMPROVED_KEY = "journal_improved"


def _coverage(decisions: list[dict[str, Any]]) -> str:
    made = {t for t, _ in dj.latest(decisions)}
    items = "".join(
        f"<span style='margin-right:1.1rem;white-space:nowrap'><span class='mm-dot "
        f"{'done' if t in made else ''}'></span>{ui.esc(dj.DECISION_TYPES[t].label)}</span>" for t in dj.ORDER)
    return f"<div class='mm-meta' style='margin:.4rem 0 .8rem'>{items}</div>"


def _record_form(sid: str, view: dict[str, Any], decisions: list[dict[str, Any]],
                 ensure_saved: Callable[[], int | None]) -> None:
    profile = view["profile"]
    labels = {dj.DECISION_TYPES[t].label: t for t in dj.ORDER}
    c1, c2, c3 = st.columns([1.1, 1.1, 1.4])
    dtype = labels[c1.selectbox("Decision", list(labels), key="dj_type")]
    subjects = dj.subjects(dtype, profile, decisions)
    if subjects == []:
        c2.selectbox("About column", ["No column needs this"], disabled=True, key="dj_subject_none")
        st.caption("Your dataset has no column that needs this decision.")
        return
    subject = c2.selectbox("About column", subjects, key=f"dj_subject_{dtype}") if subjects != [""] else ""
    if subjects == [""]:
        c2.selectbox("About column", ["Whole dataset"], disabled=True, key=f"dj_whole_{dtype}")
    choices = dj.options(dtype, profile, subject, decisions)
    choice = c3.selectbox(dj.DECISION_TYPES[dtype].question, choices, key=f"dj_choice_{dtype}_{subject}")
    previous = dj.latest(decisions).get((dtype, subject or ""))
    if previous:
        st.caption(f"You already chose {previous['choice']} here. Recording again keeps both, so you can "
                   "reflect on how your thinking changed.")
    reason = st.text_area("Why did you choose this?", key=f"dj_reason_{dtype}_{subject}", height=80,
                          placeholder="Explain your reasoning in a sentence or two, using what you know "
                                      "about this column.")
    st.caption("After you record it you will see what happened on your data and the mentor's assessment.")
    if st.button("Record decision", type="primary"):
        if len(reason.strip()) < MIN_REASON:
            st.warning("Add a reason of at least a short sentence: explaining your choice is what makes "
                       "the journal useful.")
            return
        upload_id = ensure_saved()
        if upload_id is None:
            return
        details = dj.make_details(dtype, subject, choice, view.get("df"), profile, decisions)
        with db_guard():
            row = models.add_decision(sid, upload_id, dtype, subject, choice, reason, details)
        st.session_state[FLASH_KEY] = row["id"]
        st.session_state.pop(f"dj_reason_{dtype}_{subject}", None)
        st.rerun()


def _score_html(score: dict[str, Any], what: str) -> str:
    tip = (f" <span class='mm-meta'>To strengthen it: {ui.esc(score['prompt'])}</span>"
           if score["score"] < 80 else "")
    cls = "pass" if score["score"] >= 55 else ("warn" if score["score"] >= 30 else "fail")
    return (f"<div style='margin-top:.35rem'><span class='mm-label'>{what}</span> "
            f"<span class='mm-status-{cls}'>{score['score']}/100, {score['level']}</span>{tip}</div>")


def _entry(sid: str, d: dict[str, Any], decisions: list[dict[str, Any]], profile: dict[str, Any],
           highlight: bool) -> None:
    details = d.get("details") or {}
    a = details.get("assessment") or {}
    spec = dj.DECISION_TYPES[d["decision_type"]]
    subject = f": {d['subject']}" if d.get("subject") else ""
    prev = dj.revisions(decisions, d)
    options = dj.options(d["decision_type"], profile, d.get("subject") or "", decisions)
    scores = rs.score_decision(d, profile, options)
    history = details.get("reason_history") or []
    earlier = ", ".join(str(h["score"]) for h in history if h.get("score") is not None)
    with st.container(border=True):
        st.html(
            f"<div style='display:flex;justify-content:space-between;gap:1rem'>"
            f"<strong>{ui.esc(spec.label)}{ui.esc(subject)}</strong>"
            f"<span class='mm-meta mm-status-{DOT.get(a.get('verdict'), 'warn')}'>"
            f"<span class='mm-dot {DOT.get(a.get('verdict'), 'skip')}'></span>"
            f"{ui.esc(dj.VERDICT_LABEL.get(a.get('verdict'), ''))}</span></div>"
            f"<div style='margin-top:.4rem'><span class='mm-label'>Chose</span> {ui.esc(d['choice'])}"
            + (f" <span class='mm-meta'>(revised from {ui.esc(', '.join(prev))})</span>" if prev else "")
            + f"</div><div><span class='mm-label'>Why</span> {ui.esc(d['reason'])}</div>"
            f"<div><span class='mm-label'>What happened</span> {ui.esc(details.get('measured') or '')}</div>"
            + (f"<div><span class='mm-label'>My note</span> {ui.esc(d['outcome'])}</div>" if d.get("outcome") else "")
            + (f"<div class='mm-meta' style='margin-top:.35rem'>Mentor: {ui.esc(a['why'])}</div>" if a else "")
            + _score_html(scores["reason"], "Reasoning")
            + (f"<div class='mm-meta'>Earlier wording scored {ui.esc(earlier)}</div>" if earlier else "")
            + (_score_html(scores["outcome"], "Note") if scores["outcome"] else ""))
        c1, c2 = st.columns(2)
        with c1.expander("Improve my reasoning"):
            st.caption("Use the tip above. Your earlier wording is kept, so you can see your progress.")
            better = st.text_area("Reason", value=d["reason"], key=f"dj_better_{d['id']}", height=90)
            if st.button("Save improved reason", key=f"dj_better_save_{d['id']}"):
                new = rs.score_reason(better, d["decision_type"], d["choice"], profile, options,
                                      d.get("subject") or "")
                if better.strip() == d["reason"].strip():
                    st.caption("The reason is unchanged.")
                else:
                    with db_guard():
                        models.update_decision_reason(sid, d["id"], better, scores["reason"]["score"])
                    st.session_state[IMPROVED_KEY] = (scores["reason"]["score"], new["score"])
                    st.rerun()
        with c2.expander("Add what happened after" if not d.get("outcome") else "Edit my note",
                         expanded=highlight and not d.get("outcome")):
            st.caption(f"Reflect: {spec.reflection}")
            note = st.text_area("What did you observe after applying this?", value=d.get("outcome") or "",
                                key=f"dj_note_{d['id']}", height=90)
            if st.button("Save note", key=f"dj_save_{d['id']}"):
                with db_guard():
                    models.set_decision_outcome(sid, d["id"], note)
                st.rerun()


def _timeline_tab(decisions: list[dict[str, Any]], profile: dict[str, Any]) -> None:
    t = tm.current_theme()
    fig = tl.figure(decisions, {dj.APPROPRIATE: t.success, dj.CONSIDER: t.warning, dj.RISKY: t.error,
                                "line": t.muted}, profile)
    if fig is None:
        st.caption("Your decisions will appear here as you record them.")
        return
    st.caption("Each dot is a decision; diamonds are revisions. Hover for the choice, your reason and its "
               "reasoning score.")
    ui.chart(fig, key="dj_timeline")
    stories = tl.revision_stories(decisions)
    ui.section("How your decisions changed")
    if stories:
        st.markdown("\n".join(f"- {s}" for s in stories))
    else:
        st.caption("No revisions yet. Changing a decision after new evidence is part of good data science; "
                   "record the new choice and your reason, and it will show here.")


def _reasoning_tab(decisions: list[dict[str, Any]], profile: dict[str, Any], upload_id: int | None) -> None:
    summary = rs.summary(decisions, {upload_id: profile})
    if not summary["count"]:
        st.caption("Record a decision to see how well your reasons are argued.")
        return
    best = max(summary["by_criterion"], key=summary["by_criterion"].get)
    weakest = summary["weakest"]
    ui.render_cards([
        ui.stat_card("Reasoning quality", f"{summary['reason_avg']}/100", rs.level(summary["reason_avg"]),
                     pct=summary["reason_avg"]),
        ui.stat_card("Notes on what happened",
                     f"{summary['outcome_avg']}/100" if summary["outcome_avg"] is not None else "None yet",
                     f"{summary['outcomes_written']} of {summary['count']} written"),
        ui.stat_card("Strongest", rs.REASON_CRITERIA[best], f"{summary['by_criterion'][best]:.1f} of 3"),
        ui.stat_card("Focus next", summary["weakest_label"], f"{summary['by_criterion'][weakest]:.1f} of 3"),
    ])
    st.html("".join(
        f"<div style='margin:.5rem 0'><div class='mm-meta'>{ui.esc(label)}: {summary['by_criterion'][k]:.1f} "
        f"of 3</div>{ui.progress_bar(round(100 * summary['by_criterion'][k] / 3))}</div>"
        for k, label in rs.REASON_CRITERIA.items()))
    st.caption("Scores use a transparent rubric: evidence from your data, a reason with the right concept, an "
               "alternative you considered, and the consequence you expect. Each criterion is worth 0 to 3.")


def journal_section(sid: str, learner: dict[str, Any], view: dict[str, Any],
                    ensure_saved: Callable[[], int | None]) -> None:
    """The Decision Journal for the dataset shown in the Workspace."""
    ui.section("Decision Journal")
    st.caption("Record each major choice and why you made it. Your mentor refers back to these decisions, "
               "and they become your notebook documentation, project report and reflection material.")
    if not models.table_available(models.JOURNAL_TABLE):
        feature_notice(models.JOURNAL_TABLE)
        return
    decisions: list[dict[str, Any]] = []
    if view.get("upload_id") is not None:
        with db_guard():
            decisions = models.get_decisions(sid, view["upload_id"])
    st.html(_coverage(decisions))
    flash = st.session_state.pop(FLASH_KEY, None)
    new = next((d for d in decisions if d["id"] == flash), None)
    if new:
        a = (new.get("details") or {}).get("assessment") or {}
        score = rs.score_reason(new["reason"], new["decision_type"], new["choice"], view["profile"],
                                dj.options(new["decision_type"], view["profile"], new.get("subject") or "",
                                           decisions), new.get("subject") or "")
        st.success(f"Recorded. {(new.get('details') or {}).get('measured', '')}  \n"
                   f"{dj.recap_sentence(new).replace('Earlier you decided', 'You decided')}  \n"
                   f"Reasoning: {score['score']}/100 ({score['level']})."
                   + (f" To strengthen it: {score['prompt']}" if score["score"] < 80 else ""))
        if a.get("verdict") in (dj.CONSIDER, dj.RISKY):
            st.caption("Not sure? Ask your AI Instructor about this decision, or record a revised one.")
    improved = st.session_state.pop(IMPROVED_KEY, None)
    if improved:
        before, after = improved
        st.success(f"Reasoning updated: {before} to {after}/100." + (" Well argued." if after >= 80 else ""))
    _record_form(sid, view, decisions, ensure_saved)

    current = list(dj.latest(decisions).values())
    if not current:
        return
    tab_d, tab_t, tab_r = st.tabs([f"Decisions ({len(current)} current, {len(decisions)} recorded)",
                                   "Timeline", "Reasoning quality"])
    with tab_d:
        for d in sorted(current, key=lambda d: dx.PIPELINE_ORDER.index(d["decision_type"])):
            _entry(sid, d, decisions, view["profile"], highlight=new is not None and d["id"] == new["id"])
    with tab_t:
        _timeline_tab(decisions, view["profile"])
    with tab_r:
        _reasoning_tab(decisions, view["profile"], view.get("upload_id"))

    stem = view["filename"].rsplit(".", 1)[0]
    b1, b2, b3 = st.columns(3)
    b1.download_button("Download notebook (.ipynb)",
                       nbb.to_bytes_quick(view["profile"], decisions, learner, view["filename"]),
                       file_name=f"{stem}_project.ipynb", mime="application/x-ipynb+json", width="stretch")
    b2.download_button("Download report (.md)", dx.to_report(view["profile"], decisions, learner),
                       file_name=f"{stem}_report.md", mime="text/markdown", width="stretch")
    if b3.button("Build portfolio project", type="primary", width="stretch"):
        st.switch_page("pages/8_Portfolio.py")
    st.caption("The notebook documents every decision next to its code and runs end to end on your file. "
               "The Portfolio Builder runs it for you and packages a GitHub-ready project.")


def recap_list(decisions: list[dict[str, Any]]) -> list[str]:
    """Recap sentences of the current decisions (for the AI Instructor page)."""
    current = list(dj.latest(decisions).values())
    return [dj.recap_sentence(d) for d in current]

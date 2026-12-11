"""Portfolio Builder: the Project Rubric tab.

The learner rates their own project in each category first; only then are the
evidence-based scores shown next to their ratings, with the three changes that
would raise the score most. Self-assessment before feedback mirrors the
predict-then-compare approach of the Dataset Workspace.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from components import ui
from components.session import db_guard
from database import models
from services import project_rubric as rub

AGAIN_KEY = "rubric_rate_again"


def _self_assessment_form(sid: str, upload_id: int, ratings: dict[str, str]) -> None:
    st.caption("Rate your project first. For each category, read what strong work looks like and pick the level "
               "that matches yours. Then you will see the evidence-based score next to your rating.")
    with st.form("rubric_self"):
        picked: dict[str, str | None] = {}
        for key, (title, weight) in rub.CATEGORIES.items():
            st.html(f"<strong>{ui.esc(title)}</strong> <span class='mm-meta'>{weight}% of the score</span>"
                    f"<div class='mm-meta'>Strong: {ui.esc(rub.DESCRIPTORS[key])}</div>")
            picked[key] = st.radio(title, rub.LEVELS, index=rub.LEVELS.index(ratings[key]) if key in ratings else None,
                                   horizontal=True, key=f"rubric_{key}", label_visibility="collapsed")
        sent = st.form_submit_button("Save my ratings and show the rubric", type="primary",
                                     disabled=not models.table_available(models.PORTFOLIO_TABLE))
    if sent:
        if any(v is None for v in picked.values()):
            st.warning("Rate every category first.")
            return
        with db_guard():
            models.save_self_assessment(sid, upload_id, {k: v for k, v in picked.items() if v})
        st.session_state.pop(AGAIN_KEY, None)
        st.rerun()


def rubric_tab(sid: str, upload_id: int, result: dict[str, Any], ratings: dict[str, str]) -> None:
    """Self-assessment first, then the rubric with the comparison and areas for improvement."""
    if not ratings or st.session_state.get(AGAIN_KEY):
        _self_assessment_form(sid, upload_id, ratings)
        return
    ui.render_cards([ui.stat_card("Project score", f"{result['score']}/100", result["level"], pct=result["score"])]
                    + [ui.stat_card(c.title, f"{c.score}", f"{c.level}, {c.weight}% weight", pct=c.score)
                       for c in result["categories"][:3]])
    ui.render_cards([ui.stat_card(c.title, f"{c.score}", f"{c.level}, {c.weight}% weight", pct=c.score)
                     for c in result["categories"][3:]])
    ui.section("Your rating and the evidence")
    rows = rub.compare_self(result, ratings)
    st.html("<ul class='mm-list'>" + "".join(
        f"<li style='display:block'><strong>{ui.esc(r['category'])}</strong> <span class='mm-meta'>you: "
        f"{ui.esc(r['self'])}, evidence: {ui.esc(r['evidence'])} ({r['score']})</span>"
        f"<div class='mm-meta'>{ui.esc(r['note'])}</div></li>" for r in rows) + "</ul>")
    if result["improvements"]:
        ui.section("Areas for improvement")
        st.markdown("\n".join(f"{i}. **{x['category']}: {x['criterion'].lower()}.** {x['tip']} "
                              f"(up to +{x['points']:g} points)" for i, x in enumerate(result["improvements"], 1)))
    for cat in result["categories"]:
        with st.expander(f"{cat.title}: {cat.score}/100 ({cat.level})"):
            st.caption(f"Strong work: {rub.DESCRIPTORS[cat.key]}")
            st.html("<ul class='mm-list'>" + "".join(
                f"<li style='display:block'><span class='mm-dot {'done' if c.met else ''}'></span>{ui.esc(c.label)} "
                f"<span class='mm-meta'>{c.earned:.1f} of {c.possible:g}</span>"
                + ("" if c.met else f"<div class='mm-meta' style='margin-left:1.1rem'>{ui.esc(c.tip)}</div>")
                + "</li>" for c in cat.criteria) + "</ul>")
    c1, c2 = st.columns(2)
    c1.download_button("Download rubric report (.md)", rub.markdown(result, ratings), file_name="project_rubric.md",
                       mime="text/markdown", width="stretch")
    if c2.button("Rate myself again", width="stretch"):
        st.session_state[AGAIN_KEY] = True
        st.rerun()
    st.caption("Scores come from evidence in your Decision Journal, predictions and portfolio text, so every "
               "point can be traced. Wrong predictions never cost points: making them is what counts.")

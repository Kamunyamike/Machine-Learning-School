"""Settings > System Diagnostics: Provider Health (everyone) and AI Configuration (administrators only).

Provider Health is a read-only table of each provider: enabled, reachable, model, last
success and average latency, coloured green, yellow or red. It contains no secrets.

AI Configuration needs the ADMIN_PASSWORD secret (ANALYTICS_PASSWORD is accepted when
ADMIN_PASSWORD is not set). It shows the current mode, the active provider, the provider
priority, the cost status, lets an administrator switch the mode for this server, and runs
live provider tests (which send a few tokens to each enabled provider).
"""

from __future__ import annotations

import hmac
from datetime import datetime, timezone

import streamlit as st

from components.ui import esc, section
from database import diagnostics as dx
from services.ai_gateway import cost_tracker as ct
from services.ai_gateway import free_channels as fc
from services.ai_gateway import gateway
from services.ai_gateway import provider_factory as pf
from services.ai_gateway.health_monitor import monitor
from services.runtime_config import read_setting

UNLOCK_KEY = "ai_admin_unlocked"
TEST_KEY = "ai_provider_test"
COLOURS = {"green": "pass", "yellow": "warn", "red": "fail", "grey": "skip"}


def _ago(when: datetime | None) -> str:
    if not when:
        return "never"
    seconds = int((datetime.now(timezone.utc) - when).total_seconds())
    if seconds < 90:
        return f"{seconds} s ago"
    return f"{seconds // 60} min ago" if seconds < 5400 else f"{seconds // 3600} h ago"


def provider_health() -> None:
    """Read-only provider health table."""
    section("Provider health")
    state = gateway.mode()
    st.caption(f"Mode: {state.effective}" + (f" (configured {state.configured}: {state.reason})" if state.reason
                                             else "") + ". Status comes from live requests since the server "
               "started; diagnostics never send requests to a provider.")
    rows = []
    for h in gateway.provider_health():
        cls = COLOURS[h["state"]]
        reachable = ("yes" if h["reachable"] else "no") if h["reachable"] is not None else "not yet used"
        latency = f"{h['avg_latency_ms']} ms" if h["avg_latency_ms"] is not None else "n/a"
        note = ("needs " + ", ".join(h["missing"]) if h["missing"] else
                (f"paused {h['cooldown_s']} s after {h['last_category']}" if h["cooldown_s"] else
                 (("waiting: " + state.reason if state.reason and h["external"] else "in use") if h["in_use"]
                  else f"not used in {state.configured}")))
        rows.append(
            f"<li style='display:block'><div style='display:flex;justify-content:space-between;gap:1rem'>"
            f"<span><span class='mm-dot {cls}'></span><strong>{esc(h['name'])}</strong></span>"
            f"<span class='mm-meta mm-status-{cls}'>{'Enabled' if h['enabled'] else 'Not configured'}</span></div>"
            f"<div class='mm-meta' style='margin:.2rem 0 0 1.1rem'>Model: {esc(h['model'] or 'none')} | "
            f"Reachable: {reachable} | Last success: {_ago(h['last_success'])} | Average latency: {latency} | "
            f"{esc(note)}</div></li>")
    st.html("<ul class='mm-list'>" + "".join(rows) + "</ul>")
    st.caption("Last answer on this server: " + dx.describe_last_answer(gateway.last_answer))


def _admin_password() -> str:
    return read_setting("ADMIN_PASSWORD") or read_setting("ANALYTICS_PASSWORD")


def _unlocked() -> bool:
    password = _admin_password()
    if not password:
        st.caption("Set ADMIN_PASSWORD in the app secrets to open AI Configuration. Learners cannot see or change "
                   "provider settings.")
        return False
    if st.session_state.get(UNLOCK_KEY):
        return True
    entered = st.text_input("Administrator password", type="password", key="ai_admin_pw")
    if st.button("Open AI Configuration"):
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state[UNLOCK_KEY] = True
            st.rerun()
        st.error("That password is not correct.")
    return False


def _free_summary() -> str:
    """The FREE_ONLY order with each provider's state, and the optional channels."""
    parts = []
    for p in pf.chain(pf.FREE_ONLY):
        if not p.external:
            parts.append(p.name)
        elif p.enabled():
            parts.append(f"{p.name} ({p.model()})")
        elif p.key in pf.PILOT:
            parts.append(f"{p.name} (needs {', '.join(p.missing_config())})")
    configured = [fc.CHANNELS[s.key].name for s in fc.SPECS if s.key not in pf.PILOT and fc.CHANNELS[s.key].touched()]
    optional = ", ".join(configured) if configured else "none configured"
    note = ""
    if pf.provider("openrouter").enabled() and not pf.openrouter_is_free():
        note = " OpenRouter is left out because OPENROUTER_MODEL is not a free model (:free or openrouter/free)."
    return (f"FREE_ONLY order: {' > '.join(parts)}.{note} Optional extra channels (free_channels.py): {optional}. "
            "Free tiers may log or train on prompts: check each provider's terms.")


def ai_configuration() -> None:
    """Administrator-only: mode, active provider, priority, cost, mode switch and live tests."""
    section("AI Configuration")
    if not _unlocked():
        return
    state = gateway.mode()
    chain = pf.chain(state.effective)
    usable = [p for p in chain if not p.external or (p.enabled() and monitor.available(p.key))]
    active = usable[0].name if usable else "Offline Mentor"
    order = " > ".join(p.name + ("" if not p.external or monitor.available(p.key) else " (paused)")
                       for p in pf.chain(state.configured) if not p.external or p.enabled())
    if state.effective != state.configured:
        order += f" (now {state.effective}: {state.reason})"
    rate = ("free models count as 0 USD" if state.configured in (pf.FREE_ONLY, pf.OFFLINE_ONLY) else
            f"rate {ct.rate('openai'):g} USD per 1,000 tokens (AI_COST_PER_1K_TOKENS)")
    cost = ct.tracker.status()
    budget = "no limit set" if cost["budget"] is None else f"{cost['budget']:.2f} USD ({cost['pct']:g}% used)"
    level = {ct.OK: "pass", ct.NO_BUDGET: "skip", ct.WARNING: "warn", ct.EXHAUSTED: "fail"}[cost["level"]]
    st.html(
        "<ul class='mm-list'>"
        f"<li style='display:block'><strong>Provider mode</strong><div class='mm-meta'>Configured "
        f"{esc(state.configured)} (from {esc(state.source)}); effective {esc(state.effective)}"
        f"{esc(': ' + state.reason) if state.reason else ''}.</div></li>"
        f"<li style='display:block'><strong>Active provider</strong><div class='mm-meta'>{esc(active)} (next "
        f"request). Last answer: {esc(dx.describe_last_answer(gateway.last_answer))}</div></li>"
        f"<li style='display:block'><strong>Provider priority</strong><div class='mm-meta'>"
        f"{esc(order)}</div></li>"
        f"<li style='display:block'><strong>Cost status</strong><div class='mm-meta mm-status-{level}'>"
        f"Estimated {cost['spent']:.4f} USD this month; budget {esc(budget)}; {esc(rate)}.</div></li>"
        f"<li style='display:block'><strong>Free channels</strong><div class='mm-meta'>{esc(_free_summary())}"
        "</div></li></ul>")
    if cost["level"] == ct.WARNING:
        st.warning("Over 80% of MONTHLY_AI_BUDGET. At 100% the gateway switches to OFFLINE_ONLY automatically.")
    elif cost["level"] == ct.EXHAUSTED:
        st.error("MONTHLY_AI_BUDGET reached: running OFFLINE_ONLY until next month or a higher budget.")

    modes = list(pf.MODES)
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    choice = c1.selectbox("Mode for this server", modes, index=modes.index(state.configured), key="ai_mode_choice",
                          help="Takes effect immediately for every learner and lasts until the app restarts. To "
                               "make it permanent, set AI_PROVIDER_MODE in the app secrets.")
    if c2.button("Apply mode", disabled=choice == state.configured and state.source == "override"):
        pf.set_override(choice)
        monitor.clear_degraded()
        st.rerun()
    if c3.button("Use the secret", disabled=pf.override() is None,
                 help="Remove the override: AI_PROVIDER_MODE (or the FREE_ONLY default) applies again."):
        pf.set_override(None)
        st.rerun()

    st.caption("Test providers sends a 5-token request to each enabled provider (a fraction of a cent) and "
               "updates their health. Nothing is sent in normal diagnostics.")
    if st.button("Test providers"):
        with st.spinner("Contacting each enabled provider"):
            st.session_state[TEST_KEY] = [c for c in dx.check_ai(test_external=True)
                                          if c.name not in ("Provider mode", "Monthly budget")]
        monitor.clear_degraded()
    results = st.session_state.get(TEST_KEY)
    if results:
        from components.diagnostics_page import _rows

        st.html(_rows(results))

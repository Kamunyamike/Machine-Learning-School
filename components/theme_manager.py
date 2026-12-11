"""Theme system: Dark Blue (default) and Light, plus Focus Mode.

How it works
------------
* ``.streamlit/config.toml`` sets Dark Blue as Streamlit's native theme, so
  every built-in widget renders correctly in the default theme.
* ``apply()`` runs on every page and injects one stylesheet built from the
  active theme's design tokens (CSS variables). The stylesheet restyles
  Streamlit surfaces and widgets, so switching to Light needs no restart.
* The preference lives in ``st.session_state["theme"]`` and persists for the
  session. Focus Mode (``st.session_state["focus_mode"]``) hides the sidebar
  and widens the reading column.
* ``style_figure()`` gives every Plotly chart the same colours as the theme;
  charts are rendered with ``theme=None`` so Streamlit does not restyle them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

THEME_KEY = "theme"
FOCUS_KEY = "focus_mode"
DEFAULT_THEME = "dark_blue"


@dataclass(frozen=True)
class Theme:
    """Design tokens for one colour theme."""

    key: str
    label: str
    bg: str
    surface: str        # sidebar, secondary background
    card: str
    border: str
    accent: str
    accent_2: str
    accent_soft: str    # tinted background for selected / active states
    text: str
    muted: str
    success: str
    warning: str
    error: str
    input_bg: str
    code_bg: str
    is_dark: bool


THEMES: dict[str, Theme] = {
    "dark_blue": Theme(
        key="dark_blue", label="Dark Blue", bg="#0a192f", surface="#112240", card="#1b2a41",
        border="#233554", accent="#4f8cff", accent_2="#64b5f6", accent_soft="rgba(79,140,255,0.14)",
        text="#e6edf3", muted="#9aa4b2", success="#2ea043", warning="#d29922", error="#f85149",
        input_bg="#0f2038", code_bg="#0d1b30", is_dark=True),
    "light": Theme(
        key="light", label="Light", bg="#ffffff", surface="#f7f8fa", card="#f7f8fa",
        border="#e5e7eb", accent="#2563eb", accent_2="#3b82f6", accent_soft="rgba(37,99,235,0.08)",
        text="#111827", muted="#6b7280", success="#15803d", warning="#b45309", error="#dc2626",
        input_bg="#ffffff", code_bg="#f3f4f6", is_dark=False),
}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def current_theme() -> Theme:
    """The active theme (Dark Blue unless the learner chose otherwise this session)."""
    return THEMES.get(st.session_state.get(THEME_KEY, DEFAULT_THEME), THEMES[DEFAULT_THEME])


def set_theme(key: str) -> None:
    """Select a theme for the rest of the session."""
    if key not in THEMES:
        raise ValueError(f"Unknown theme: {key}")
    st.session_state[THEME_KEY] = key


def focus_mode() -> bool:
    """True when Focus Mode is on."""
    return bool(st.session_state.get(FOCUS_KEY, False))


def set_focus_mode(enabled: bool) -> None:
    """Turn Focus Mode on or off for the session."""
    st.session_state[FOCUS_KEY] = bool(enabled)


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

def _variables(t: Theme) -> str:
    return (f"--mm-bg:{t.bg};--mm-surface:{t.surface};--mm-card:{t.card};--mm-border:{t.border};"
            f"--mm-accent:{t.accent};--mm-accent-2:{t.accent_2};--mm-accent-soft:{t.accent_soft};"
            f"--mm-text:{t.text};--mm-muted:{t.muted};--mm-success:{t.success};"
            f"--mm-warning:{t.warning};--mm-error:{t.error};--mm-input:{t.input_bg};"
            f"--mm-code:{t.code_bg};")


_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"], button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
code, pre, kbd { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important; }

/* ---------- surfaces ---------- */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--mm-bg); color: var(--mm-text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: var(--mm-surface); border-right: 1px solid var(--mm-border); }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--mm-bg); }
.block-container { padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1180px; }

/* ---------- typography ---------- */
.stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, [data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] { color: var(--mm-text); }
h1, h2, h3, h4, h5, h6, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { color: var(--mm-text); letter-spacing: -0.015em; font-weight: 600; }
h1 { font-size: 1.85rem !important; } h2 { font-size: 1.35rem !important; } h3 { font-size: 1.1rem !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, small { color: var(--mm-muted) !important; }
a, a:visited { color: var(--mm-accent); text-decoration: none; }
a:hover { text-decoration: underline; }
[data-testid="stHeaderActionElements"] { display: none; }
hr { border-color: var(--mm-border) !important; margin: 1.6rem 0 !important; }

/* ---------- sidebar navigation ---------- */
[data-testid="stSidebarNav"] { padding-top: .5rem; }
[data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] * { color: var(--mm-muted) !important; font-size: .72rem !important; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
[data-testid="stSidebarNavLink"] { border-radius: 6px; padding-top: .2rem; padding-bottom: .2rem; }
[data-testid="stSidebarNavLink"] span { color: var(--mm-text) !important; font-size: .9rem; }
[data-testid="stSidebarNavLink"]:hover { background: var(--mm-accent-soft); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: var(--mm-accent-soft); }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: var(--mm-accent) !important; font-weight: 600; }
[data-testid="stSidebarNavSeparator"] { border-color: var(--mm-border); }

/* ---------- buttons ---------- */
.stButton button, .stDownloadButton button, .stFormSubmitButton button, [data-testid^="stBaseButton"] {
  border-radius: 6px; font-weight: 500; box-shadow: none !important; transition: background .12s, border-color .12s;
}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: var(--mm-card) !important; color: var(--mm-text) !important; border: 1px solid var(--mm-border) !important;
}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover { border-color: var(--mm-accent) !important; color: var(--mm-accent) !important; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--mm-accent) !important; border: 1px solid var(--mm-accent) !important; color: #ffffff !important;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { filter: brightness(1.08); }
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-primaryFormSubmit"] * { color: #ffffff !important; }
[data-testid="stBaseButton-tertiary"] { color: var(--mm-muted) !important; background: transparent !important; }
[data-testid="stBaseButton-tertiary"]:hover { color: var(--mm-accent) !important; }
.stButton button:disabled { opacity: .45; }

/* ---------- inputs ---------- */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"], [data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"], [data-testid="stChatInput"] > div {
  background: var(--mm-input) !important; border-color: var(--mm-border) !important; color: var(--mm-text) !important;
}
input, textarea { color: var(--mm-text) !important; -webkit-text-fill-color: var(--mm-text) !important; caret-color: var(--mm-accent); }
input::placeholder, textarea::placeholder { color: var(--mm-muted) !important; -webkit-text-fill-color: var(--mm-muted) !important; }
[data-baseweb="select"] span, [data-baseweb="select"] div { color: var(--mm-text); }
[data-baseweb="select"] svg, [data-testid="stNumberInput"] button svg { fill: var(--mm-muted); color: var(--mm-muted); }
[data-testid="stNumberInput"] button { background: var(--mm-input) !important; border-color: var(--mm-border) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] { background: var(--mm-card) !important; border: 1px solid var(--mm-border); }
[data-baseweb="popover"] li, [role="option"] { color: var(--mm-text) !important; background: transparent; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--mm-accent-soft) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--mm-card) !important; border: 1px dashed var(--mm-border) !important; border-radius: 8px; }
[data-testid="stFileUploaderDropzone"] * { color: var(--mm-muted); }
[data-testid="stFileUploaderFile"] * { color: var(--mm-text); }
[data-baseweb="radio"] div, [data-baseweb="checkbox"] div { border-color: var(--mm-muted); }
[data-testid="stRadio"] label p, [data-testid="stCheckbox"] label p { color: var(--mm-text); }

/* ---------- containers ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-color: var(--mm-border) !important; }
[data-testid="stVerticalBlock"] { border-color: var(--mm-border) !important; }
label:has(input[role="switch"]) > div:not([data-testid]) { background: var(--mm-muted) !important; opacity: .85; }
label:has(input[role="switch"]:checked) > div:not([data-testid]) { background: var(--mm-accent) !important; }
label:has(input[role="switch"]) > div:not([data-testid]) > div { background: #ffffff !important; }
[data-testid="stExpander"] details { border: 1px solid var(--mm-border) !important; border-radius: 8px; background: transparent; }
[data-testid="stExpander"] summary { color: var(--mm-text) !important; }
[data-testid="stExpander"] summary:hover { color: var(--mm-accent) !important; }
[data-testid="stForm"] { border: 1px solid var(--mm-border) !important; border-radius: 10px; padding: 1.25rem 1.25rem .75rem; }
[data-baseweb="tab-list"] { gap: 1.25rem; border-bottom: 1px solid var(--mm-border); }
[data-baseweb="tab"] { background: transparent !important; padding-left: 0; padding-right: 0; }
[data-baseweb="tab"] p { color: var(--mm-muted); font-weight: 500; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--mm-text); }
[data-baseweb="tab-highlight"] { background: var(--mm-accent) !important; }
[data-baseweb="tab-border"] { display: none; }

/* ---------- feedback ---------- */
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius: 8px; border: 1px solid var(--mm-border); background: var(--mm-card) !important; }
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p { color: var(--mm-text) !important; }
[data-testid="stAlertContentInfo"] { border-left: 3px solid var(--mm-accent); padding-left: .75rem; }
[data-testid="stAlertContentWarning"] { border-left: 3px solid var(--mm-warning); padding-left: .75rem; }
[data-testid="stAlertContentError"] { border-left: 3px solid var(--mm-error); padding-left: .75rem; }
[data-testid="stAlertContentSuccess"] { border-left: 3px solid var(--mm-success); padding-left: .75rem; }
[data-testid="stAlert"] svg, [data-testid="stAlertContainer"] svg { display: none; }
[data-testid="stToast"] { background: var(--mm-card) !important; border: 1px solid var(--mm-border); color: var(--mm-text); }
[data-testid="stProgress"] > div > div { background: var(--mm-border) !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background: var(--mm-accent) !important; }
[data-testid="stProgress"] p { color: var(--mm-muted) !important; font-size: .82rem; }
[data-testid="stMetricLabel"] p { color: var(--mm-muted) !important; font-size: .8rem; font-weight: 500; }
[data-testid="stMetricValue"] { color: var(--mm-text); font-weight: 600; font-size: 1.6rem; }

/* ---------- code & chat ---------- */
[data-testid="stCode"] pre, .stCode pre, pre { background: var(--mm-code) !important; border: 1px solid var(--mm-border); border-radius: 8px; }
[data-testid="stCode"] code, pre code { color: var(--mm-text); }
:not(pre) > code { background: var(--mm-accent-soft) !important; color: var(--mm-text) !important; border-radius: 4px; padding: .05rem .3rem; }
[data-testid="stChatMessage"] { background: transparent; padding: .9rem 0; border-bottom: 1px solid var(--mm-border); border-radius: 0; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] { background: var(--mm-accent-soft) !important; color: var(--mm-accent) !important; border-radius: 6px; }
[data-testid="stChatInput"] textarea { background: var(--mm-input) !important; }
[data-testid="stButtonGroup"] button { background: var(--mm-card) !important; border-color: var(--mm-border) !important; color: var(--mm-text) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind$="Active"] { background: var(--mm-accent-soft) !important; border-color: var(--mm-accent) !important; color: var(--mm-accent) !important; }

/* ---------- ML Mentor components ---------- */
.mm-eyebrow { color: var(--mm-muted); font-size: .75rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; margin-bottom: .35rem; }
.mm-title { font-size: 1.85rem; font-weight: 650; letter-spacing: -0.02em; color: var(--mm-text); margin: 0; line-height: 1.2; }
.mm-subtitle { color: var(--mm-muted); font-size: 1rem; margin: .45rem 0 1.6rem; max-width: 760px; line-height: 1.55; }
.mm-section { font-size: .78rem; font-weight: 600; color: var(--mm-muted); text-transform: uppercase; letter-spacing: .08em; margin: 1.8rem 0 .7rem; }
.mm-card { background: var(--mm-card); border: 1px solid var(--mm-border); border-radius: 10px; padding: 1.1rem 1.25rem; height: 100%; }
.mm-card h4 { margin: .15rem 0 .35rem; font-size: 1.05rem; font-weight: 600; color: var(--mm-text); }
.mm-card p { color: var(--mm-muted); margin: 0; font-size: .92rem; line-height: 1.5; }
.mm-label { color: var(--mm-muted); font-size: .75rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.mm-value { color: var(--mm-text); font-size: 1.6rem; font-weight: 600; letter-spacing: -0.02em; margin-top: .2rem; }
.mm-meta { color: var(--mm-muted); font-size: .85rem; }
.mm-muted { color: var(--mm-muted); }
.mm-accent { color: var(--mm-accent); }
.mm-bar { height: 4px; background: var(--mm-border); border-radius: 2px; overflow: hidden; margin: .7rem 0 .35rem; }
.mm-bar > span { display: block; height: 100%; background: var(--mm-accent); }
.mm-list { list-style: none; padding: 0 !important; margin: 0 !important; }
.mm-list li { margin: 0 !important; }
.mm-list li { display: flex; justify-content: space-between; gap: 1rem; padding: .6rem 0; border-bottom: 1px solid var(--mm-border); color: var(--mm-text); font-size: .92rem; }
.mm-list li:last-child { border-bottom: none; }
.mm-list li span.mm-meta { white-space: nowrap; }
.mm-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: .55rem; vertical-align: middle; background: var(--mm-border); }
.mm-dot.done { background: var(--mm-success); } .mm-dot.active { background: var(--mm-accent); }
.mm-dot.pass { background: var(--mm-success); } .mm-dot.fail { background: var(--mm-error); } .mm-dot.warn { background: var(--mm-warning); } .mm-dot.skip { background: var(--mm-muted); opacity: .5; }
.mm-health { border-left: 3px solid var(--mm-success); } .mm-health.bad { border-left-color: var(--mm-error); }
.mm-status-pass { color: var(--mm-success) !important; } .mm-status-fail { color: var(--mm-error) !important; } .mm-status-warn { color: var(--mm-warning) !important; }
.mm-table-wrap { overflow: auto; max-height: 460px; border: 1px solid var(--mm-border); border-radius: 8px; }
table.mm-table { border-collapse: collapse; width: 100%; font-size: .85rem; }
table.mm-table th { position: sticky; top: 0; background: var(--mm-surface); color: var(--mm-muted); font-weight: 600; text-align: left; padding: .5rem .75rem; border-bottom: 1px solid var(--mm-border); white-space: nowrap; }
table.mm-table td { padding: .45rem .75rem; border-bottom: 1px solid var(--mm-border); color: var(--mm-text); white-space: nowrap; }
table.mm-table tr:last-child td { border-bottom: none; }
table.mm-table td.num { text-align: right; font-variant-numeric: tabular-nums; }
table.mm-table td.null { color: var(--mm-muted); font-style: italic; }
.mm-score { font-size: 3rem; font-weight: 650; line-height: 1; color: var(--mm-text); letter-spacing: -0.03em; }
.mm-score small { font-size: 1.1rem; color: var(--mm-muted); font-weight: 500; }
.mm-check { color: var(--mm-success); } .mm-miss { color: var(--mm-muted); }
.mm-id { font-family: 'JetBrains Mono', monospace; font-size: .85rem; color: var(--mm-text); background: var(--mm-accent-soft); padding: .15rem .45rem; border-radius: 4px; }
.mm-sidebar-user { border-top: 1px solid var(--mm-border); padding-top: .9rem; margin-top: .4rem; }
.mm-sidebar-user .name { font-weight: 600; color: var(--mm-text); font-size: .9rem; }
"""

_FOCUS_CSS = """
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
.block-container { max-width: 1440px !important; padding-left: 3rem; padding-right: 3rem; }
[data-testid="stHeader"] { display: none; }
"""


def stylesheet(theme: Theme, focus: bool = False) -> str:
    """The complete CSS for a theme (and Focus Mode, if on)."""
    return f":root, .stApp {{{_variables(theme)} color-scheme: {'dark' if theme.is_dark else 'light'};}}\n" \
           + _BASE_CSS + (_FOCUS_CSS if focus else "")


def apply() -> Theme:
    """Inject the active theme's stylesheet. Call once per page run (app.py does)."""
    theme = current_theme()
    st.html(f"<style>{stylesheet(theme, focus_mode())}</style>")
    return theme


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_colors(theme: Theme | None = None) -> list[str]:
    """Categorical colour order for charts in the active theme."""
    t = theme or current_theme()
    return [t.accent, t.accent_2, t.success, t.warning, t.muted, t.error]


def _recolor_traces(fig: Any, palette: list[str]) -> None:
    """Map each distinct fixed trace colour (in order of appearance) onto the theme palette."""
    mapping: dict[str, str] = {}
    for trace in fig.data:
        for attr in ("marker", "line"):
            obj = getattr(trace, attr, None)
            color = getattr(obj, "color", None) if obj is not None else None
            if isinstance(color, str):
                if color not in mapping:
                    mapping[color] = palette[len(mapping) % len(palette)]
                obj.color = mapping[color]


def style_figure(fig: Any, theme: Theme | None = None) -> Any:
    """Restyle a Plotly figure to match the theme (transparent background, theme text and grid)."""
    t = theme or current_theme()
    fig.update_layout(
        template="plotly_dark" if t.is_dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, system-ui, sans-serif", "color": t.text, "size": 12},
        title={"font": {"size": 14, "color": t.text}, "x": 0, "xanchor": "left"},
        colorway=chart_colors(t),
        legend={"font": {"color": t.muted}},
        hoverlabel={"bgcolor": t.card, "bordercolor": t.border, "font": {"color": t.text}},
    )
    fig.update_xaxes(gridcolor=t.border, linecolor=t.border, zerolinecolor=t.border,
                     tickfont={"color": t.muted}, title_font={"color": t.muted})
    fig.update_yaxes(gridcolor=t.border, linecolor=t.border, zerolinecolor=t.border,
                     tickfont={"color": t.muted}, title_font={"color": t.muted})
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    if not meta.get("keep_colors"):  # semantic colours (e.g. pass/warn/fail) are kept as given
        _recolor_traces(fig, chart_colors(t))
    if getattr(fig.layout, "polar", None) is not None:
        fig.update_polars(bgcolor="rgba(0,0,0,0)",
                          radialaxis={"gridcolor": t.border, "linecolor": t.border, "tickfont": {"color": t.muted}},
                          angularaxis={"gridcolor": t.border, "linecolor": t.border, "tickfont": {"color": t.text}})
    return fig

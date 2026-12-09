"""UI standards: theme tokens, chart styling, and no emojis anywhere a learner can see."""

from __future__ import annotations

import re
from pathlib import Path

import plotly.express as px
import pandas as pd
import pytest

from components import theme_manager as tm

ROOT = Path(__file__).resolve().parent.parent

# Pictographs, dingbats, symbols and variation selectors. Arrows and box-drawing
# characters (used in code comments and docs) are allowed.
EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿■-◿"
    "★☆✔✖️‍]")
UI_SOURCES = (["app.py"] + [str(p.relative_to(ROOT)) for p in (ROOT / "pages").glob("*.py")]
              + [str(p.relative_to(ROOT)) for p in (ROOT / "components").glob("*.py")]
              + [str(p.relative_to(ROOT)) for p in (ROOT / "services").glob("*.py")]
              + ["curriculum/machine_learning.json", "README.md", "DEPLOYMENT.md",
                 "docs/ARCHITECTURE.md", "docs/TROUBLESHOOTING.md"])


@pytest.mark.parametrize("path", UI_SOURCES)
def test_no_emojis(path: str) -> None:
    hits = [(n, line.strip()[:80]) for n, line in
            enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), start=1)
            if EMOJI.search(line)]
    assert not hits, f"emojis in {path}: {hits}"


def test_dark_blue_and_light_palettes_match_the_spec() -> None:
    d, l = tm.THEMES["dark_blue"], tm.THEMES["light"]
    assert (d.bg, d.surface, d.card, d.accent, d.accent_2, d.text, d.muted) == (
        "#0a192f", "#112240", "#1b2a41", "#4f8cff", "#64b5f6", "#e6edf3", "#9aa4b2")
    assert (d.success, d.warning, d.error) == ("#2ea043", "#d29922", "#f85149")
    assert (l.bg, l.card, l.accent, l.text) == ("#ffffff", "#f7f8fa", "#2563eb", "#111827")
    assert d.is_dark and not l.is_dark


def test_default_theme_and_focus_state(monkeypatch) -> None:
    state: dict = {}
    monkeypatch.setattr(tm.st, "session_state", state)
    assert tm.current_theme().key == "dark_blue" and tm.focus_mode() is False
    tm.set_theme("light")
    tm.set_focus_mode(True)
    assert tm.current_theme().key == "light" and tm.focus_mode() is True
    with pytest.raises(ValueError):
        tm.set_theme("neon")


def test_stylesheet_has_no_gradients_and_hides_sidebar_in_focus_mode() -> None:
    for theme in tm.THEMES.values():
        css = tm.stylesheet(theme, focus=False)
        assert "gradient" not in css and f"--mm-accent:{theme.accent}" in css
        assert '[data-testid="stSidebar"] { display: none' not in css.replace("\n", " ")
    focus = tm.stylesheet(tm.THEMES["dark_blue"], focus=True)
    assert "stSidebar" in focus and "display: none" in focus


def test_style_figure_maps_colours_to_the_theme() -> None:
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    for theme in tm.THEMES.values():
        fig = tm.style_figure(px.bar(df, x="x", y="y", color_discrete_sequence=["#123456"]), theme)
        assert fig.data[0].marker.color == theme.accent
        assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
        assert fig.layout.font.color == theme.text

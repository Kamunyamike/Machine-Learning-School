"""Learning loop: reflection scoring, decision timeline, reason revisions, portfolio storage and analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from database import models
from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import decision_journal as dj
from services import decision_timeline as tl
from services import portfolio_analysis as pa
from services import reflection_scoring as rs


@pytest.fixture(scope="module")
def wash() -> tuple[pd.DataFrame, dict, bytes]:
    ds = dg.generate_dataset("WASH", "Intermediate", 800, seed=11)
    data = dg.to_csv_bytes(ds)
    df = dp.read_dataset("wash.csv", data)
    return df, dp.profile_dataset(df, "wash.csv"), data


def _d(i: int, t: str, subject: str, choice: str, reason: str, minute: int, df, p, prior: list,
       outcome: str = "") -> dict:
    d = {"id": i, "upload_id": 1, "decision_type": t, "subject": subject, "choice": choice, "reason": reason,
         "outcome": outcome, "details": dj.make_details(t, subject, choice, df, p, prior),
         "created_at": f"2026-12-11T10:{minute:02d}:00+00:00"}
    prior.append(d)
    return d


# ---------------------------------------------------------------------------
# Reflection scoring
# ---------------------------------------------------------------------------

def test_weak_reason_scores_low_and_gets_a_concrete_prompt(wash) -> None:
    _, p, _ = wash
    r = rs.score_reason("It is simpler.", "encoding", "One-hot encoding", p,
                        ["One-hot encoding", "Ordinal encoding"], "water_source")
    assert r["score"] <= 25 and r["level"] == "Emerging"
    assert r["prompt"] and set(r["criteria"]) == {"evidence", "reasoning", "alternatives", "consequence"}


def test_strong_reason_scores_high(wash) -> None:
    _, p, _ = wash
    text = ("water_source has 5 categories with no natural order, so one-hot encoding avoids implying a ranking; "
            "I rejected ordinal encoding because it would invent an order, and I expect the model to treat "
            "each source separately, which I will check in the test accuracy.")
    r = rs.score_reason(text, "encoding", "One-hot encoding", p, ["One-hot encoding", "Ordinal encoding"])
    assert r["score"] >= 80 and r["level"] == "Strong"


def test_short_reasons_are_capped() -> None:
    assert rs.score_reason("because 9% missing so median")["score"] <= 25


def test_outcome_scoring_rewards_numbers_comparison_and_next_step() -> None:
    weak = rs.score_outcome("It was fine.")
    strong = rs.score_outcome("Accuracy 0.87 equals the baseline of 0.87, which means the model never predicts "
                              "a case because the classes are imbalanced; next I will try class weights.")
    assert weak["score"] < 30 < 70 <= strong["score"]
    assert weak["weakest"] in weak["criteria"]


def test_summary_tracks_the_trend_and_weakest_area(wash) -> None:
    df, p, _ = wash
    D: list = []
    _d(1, "target", "", "child_diarrhoea_2wks", "it is the outcome", 1, df, p, D)
    _d(2, "model", "", "Random Forest", "Random Forest handles non-linear effects, so it should beat logistic "
       "regression; I expect better recall and will compare with the baseline accuracy of 87%.", 5, df, p, D)
    s = rs.summary(D, {1: p})
    assert s["count"] == 2 and [t["type"] for t in s["trend"]] == ["target", "model"]
    assert s["trend"][0]["score"] < s["trend"][1]["score"]
    assert s["weakest"] in rs.REASON_CRITERIA and rs.summary([], {}) == {"count": 0}


# ---------------------------------------------------------------------------
# Decision timeline
# ---------------------------------------------------------------------------

def test_timeline_events_revisions_and_figure(wash) -> None:
    df, p, _ = wash
    D: list = []
    _d(1, "target", "", "child_diarrhoea_2wks", "the outcome we care about", 0, df, p, D)
    _d(2, "encoding", "water_source", "Ordinal encoding", "simple", 3, df, p, D)
    _d(3, "encoding", "water_source", "One-hot encoding", "no natural order", 10, df, p, D)
    ev = tl.events(D, p)
    assert [e["choice"] for e in ev] == ["child_diarrhoea_2wks", "Ordinal encoding", "One-hot encoding"]
    stories = tl.revision_stories(D)
    assert len(stories) == 1 and "Ordinal encoding, then One-hot encoding (7 minutes later)" in stories[0]
    fig = tl.figure(D, {dj.APPROPRIATE: "#2fb67c", dj.CONSIDER: "#e0a43b", dj.RISKY: "#e5484d",
                        "line": "#8a94a6"}, p)
    assert fig.layout.meta["keep_colors"] and len(fig.data) >= 1
    assert "One-hot encoding" in tl.markdown(D)


def test_timeline_handles_an_empty_journal() -> None:
    assert tl.events([]) == [] and tl.revision_stories([]) == [] and tl.figure([], {}) is None


# ---------------------------------------------------------------------------
# Persistence: reason revisions and portfolio
# ---------------------------------------------------------------------------

@pytest.fixture
def upload(wash) -> tuple[str, int]:
    _, p, data = wash
    sid = models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]
    return sid, models.save_upload(sid, "wash.csv", "csv", p, data)["id"]


def test_reason_revisions_keep_history(upload) -> None:
    sid, uid = upload
    row = models.add_decision(sid, uid, "model", "", "Random Forest", "it is popular")
    updated = models.update_decision_reason(sid, row["id"], "It captures non-linear effects; I will compare "
                                                            "it with the baseline.", score=70)
    assert updated["reason"].startswith("It captures")
    history = updated["details"]["reason_history"]
    assert history[0]["reason"] == "it is popular" and updated["details"]["reason_score"] == 70
    other = models.create_profile("Brian Kiprop", "Become an ML Engineer")["student_id"]
    assert models.update_decision_reason(other, row["id"], "a long enough reason") is None


def test_portfolio_save_and_get(upload) -> None:
    sid, uid = upload
    assert models.get_portfolio(sid, uid) is None
    models.save_portfolio(sid, uid, {"title": "Water and health", "what_i_learned": "Baselines matter."})
    models.save_portfolio(sid, uid, {"title": "Water sources and child health"})       # upsert
    row = models.get_portfolio(sid, uid)
    assert row["title"] == "Water sources and child health" and row["what_i_learned"] == "Baselines matter."
    with pytest.raises(ValueError):
        models.save_portfolio(sid, uid, {"grade": "A"})


def test_portfolio_table_missing_degrades(upload) -> None:
    sid, uid = upload
    models.set_unavailable_tables(["portfolio_projects"])
    assert models.get_portfolio(sid, uid) is None
    with pytest.raises(models.DatabaseError, match="Portfolio Builder is not set up yet"):
        models.save_portfolio(sid, uid, {"title": "x"})


# ---------------------------------------------------------------------------
# Portfolio analysis
# ---------------------------------------------------------------------------

def test_analysis_builders(wash) -> None:
    df, p, _ = wash
    D: list = []
    _d(1, "target", "", "child_diarrhoea_2wks", "outcome", 0, df, p, D)
    _d(2, "duplicates", "", "Drop duplicates by ID column", "duplicates inflate counts", 1, df, p, D)
    _d(3, "model", "", "Random Forest", "non-linear", 2, df, p, D, outcome="Accuracy 0.87, same as baseline.")
    assert len(pa.data_dictionary(p)) == p["columns"]
    log = pa.cleaning_log(p, D)
    assert log["steps"] and log["steps"][0]["Step"].startswith("Duplicate")
    res = pa.model_results(D)
    assert res["model"]["choice"] == "Random Forest" and "0.87" in res["result"]
    obs = pa.observations(df, p, "child_diarrhoea_2wks", "classification")
    assert obs and "imbalanced" in obs[0] and not any("e+0" in o for o in obs)


@pytest.mark.parametrize("value, text", [(1470.0, "1,470"), (0.1234, "0.123"), (12.5, "12.5"), (3.0, "3")])
def test_fmt_number(value, text) -> None:
    assert pa.fmt_number(value) == text

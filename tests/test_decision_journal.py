"""Decision Journal: options, measured outcomes, assessments, mentor recall, persistence, exports."""

from __future__ import annotations

import nbformat
import numpy as np
import pandas as pd
import pytest

from database import models
from services import ai_instructor
from services import curriculum_manager as cm
from services import dataset_generator as dg
from services import dataset_mentor as dm
from services import dataset_profiler as dp
from services import decision_exports as dx
from services import notebook_builder as nbb
from services import decision_journal as dj
from services import fallback_mentor
from services import home_feed as hf
from services import progress_tracker as pt
from services.ai_errors import AIErrorInfo


@pytest.fixture(scope="module")
def wash() -> tuple[pd.DataFrame, dict, bytes]:
    ds = dg.generate_dataset("WASH", "Advanced", 600, seed=5)
    data = dg.to_csv_bytes(ds)
    df = dp.read_dataset("wash.csv", data)
    return df, dp.profile_dataset(df, "wash.csv"), data


def _entry(decisions: list, t: str, subject: str, choice: str, df, profile, reason: str = "my reason") -> dict:
    d = {"id": len(decisions) + 1, "decision_type": t, "subject": subject, "choice": choice, "reason": reason,
         "outcome": "", "upload_id": 1, "details": dj.make_details(t, subject, choice, df, profile, decisions),
         "created_at": f"2026-12-11T10:{len(decisions):02d}:00"}
    decisions.append(d)
    return d


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

def test_subjects_and_options(wash) -> None:
    df, p, _ = wash
    D: list = []
    assert dj.subjects("missing_values", p, D) == [c["name"] for c in p["column_profiles"] if c["missing"]]
    target = dj.options("target", p, "", D)[0]
    assert target == "child_diarrhoea_2wks"
    _entry(D, "target", "", target, df, p)
    assert target not in dj.subjects("encoding", p, D) and "water_source" in dj.subjects("encoding", p, D)
    assert "Fill with the median" in dj.options("missing_values", p, "minutes_to_water_round_trip", D)
    assert "Fill with 'Unknown'" in dj.options("missing_values", p, "water_treatment", D)
    assert "Logistic Regression" in dj.options("model", p, "", D)            # classification target
    assert dj.subjects("duplicates", p, D) == [""]


# ---------------------------------------------------------------------------
# What happened after (measured on the data)
# ---------------------------------------------------------------------------

def test_measured_outcomes(wash) -> None:
    df, p, _ = wash
    D: list = []
    t = _entry(D, "target", "", "child_diarrhoea_2wks", df, p)
    assert t["details"]["measured"].startswith("Classification target with 2 classes")
    dup = _entry(D, "duplicates", "", "Drop duplicates by ID column", df, p)
    removed = len(df) - len(df.drop_duplicates(subset=["household_id"]))
    assert f"({removed:,} removed" in dup["details"]["measured"]
    col = "minutes_to_water_round_trip"
    drop = _entry(D, "missing_values", col, "Drop rows with missing values", df, p)
    assert f"{int(df[col].isna().sum()):,} removed" in drop["details"]["measured"]
    enc = _entry(D, "encoding", "water_source", "One-hot encoding", df, p)
    assert f"{df['water_source'].nunique() - 1} indicator columns" in enc["details"]["measured"]
    model = _entry(D, "model", "", "Random Forest", df, p)
    share = df["child_diarrhoea_2wks"].astype(str).value_counts(normalize=True).iloc[0]
    assert f"{share:.1%} accuracy" in model["details"]["measured"]
    assert "Measured when the file" in dj.measure("duplicates", "", "Drop exact duplicates", None, p, D)


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("t, subject, choice, verdict, fragment", [
    ("encoding", "water_source", "One-hot encoding", dj.APPROPRIATE, "nominal"),
    ("encoding", "water_source", "Ordinal encoding", dj.RISKY, "invent an order"),
    ("missing_values", "water_treatment", "Fill with the mean", dj.RISKY, "not numeric"),
    ("missing_values", "water_treatment", "Fill with 'Unknown'", dj.APPROPRIATE, "categorical"),
    ("target", "", "household_id", dj.RISKY, "identifier"),
    ("model", "", "Linear Regression", dj.RISKY, "classifier"),
    ("duplicates", "", "Keep duplicates", dj.CONSIDER, "inflate"),
])
def test_assessment(wash, t, subject, choice, verdict, fragment) -> None:
    _, p, _ = wash
    D = [{"id": 1, "decision_type": "target", "subject": "", "choice": "child_diarrhoea_2wks", "reason": "r",
          "created_at": "2026-12-11T09:00"}]
    a = dj.assess(t, subject, choice, p, D if t != "target" else [])
    assert a["verdict"] == verdict and fragment in a["why"]


def test_ordinal_column_is_recognised() -> None:
    df = pd.DataFrame({"education": ["primary", "secondary", "tertiary", "none"] * 30,
                       "y": [0, 1] * 60})
    p = dp.profile_dataset(df, "x.csv")
    assert dj.assess("encoding", "education", "Ordinal encoding", p, [])["verdict"] == dj.APPROPRIATE
    assert dj.assess("encoding", "education", "One-hot encoding", p, [])["verdict"] == dj.CONSIDER


def test_scaling_is_judged_against_the_chosen_model(wash) -> None:
    df, p, _ = wash
    D: list = []
    _entry(D, "model", "", "Logistic Regression", df, p)
    assert dj.assess("scaling", "", "No scaling", p, D)["verdict"] == dj.RISKY
    _entry(D, "model", "", "Random Forest", df, p)
    assert dj.assess("scaling", "", "No scaling", p, D)["verdict"] == dj.APPROPRIATE


# ---------------------------------------------------------------------------
# Mentor refers back to earlier decisions
# ---------------------------------------------------------------------------

def test_recap_sentence_matches_the_requested_style(wash) -> None:
    df, p, _ = wash
    d = _entry([], "encoding", "water_source", "One-hot encoding", df, p)
    assert dj.recap_sentence(d).startswith(
        "Earlier you decided to use One-hot encoding on `water_source`. That choice was appropriate because "
        "water_source is nominal")


def test_latest_and_revisions(wash) -> None:
    df, p, _ = wash
    D: list = []
    _entry(D, "encoding", "water_source", "Ordinal encoding", df, p)
    second = _entry(D, "encoding", "water_source", "One-hot encoding", df, p)
    assert dj.latest(D)[("encoding", "water_source")]["choice"] == "One-hot encoding"
    assert dj.revisions(D, second) == ["Ordinal encoding"]
    assert second["details"]["previous_choice"] == "Ordinal encoding"
    assert "Revised from: Ordinal encoding" in dj.journal_context(D)


def test_system_prompt_carries_the_journal(wash) -> None:
    df, p, _ = wash
    D: list = []
    _entry(D, "encoding", "water_source", "One-hot encoding", df, p, reason="no natural order")
    prompt = ai_instructor.build_system_prompt(cm.get_lesson("ml-03-02"),
                                               dataset={"profile": p, "stage": 5, "decisions": D})
    assert "DECISION JOURNAL" in prompt and "One-hot encoding. Why: no natural order" in prompt
    assert "Earlier you decided to use One-Hot Encoding on water_source" in prompt   # the style rule
    empty = ai_instructor.build_system_prompt(cm.get_lesson("ml-03-02"), dataset={"profile": p, "stage": 0})
    assert "DECISION JOURNAL: empty" in empty


def test_welcome_recalls_the_latest_decision(wash) -> None:
    df, p, _ = wash
    D: list = []
    _entry(D, "target", "", "child_diarrhoea_2wks", df, p)
    msg = dm.welcome_message(p, 1, cm.get_lesson("ml-03-02"), {"student_name": "Amina"}, D)
    assert "Your Decision Journal has 1 decision. Earlier you decided to use `child_diarrhoea_2wks`" in msg


def test_fallback_mentor_recalls_decisions(wash) -> None:
    df, p, _ = wash
    D: list = []
    _entry(D, "encoding", "water_source", "One-hot encoding", df, p)
    info = AIErrorInfo(provider="OpenAI", model="gpt-4o-mini", exc_type="RateLimitError",
                       category="rate_limited", title="Rate limit exceeded", retryable=True)
    reply = fallback_mentor.fallback_reply("Was my choice for water_source right?", cm.get_lesson("ml-03-02"),
                                           info, {"profile": p, "stage": 5, "decisions": D})
    assert "### Your decisions so far" in reply and "Earlier you decided to use One-hot encoding" in reply


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

@pytest.fixture
def saved(wash) -> tuple[str, int]:
    _, p, data = wash
    sid = models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]
    return sid, models.save_upload(sid, "wash.csv", "csv", p, data)["id"]


def test_record_read_and_note(saved, wash) -> None:
    sid, upload_id = saved
    df, p, _ = wash
    details = dj.make_details("encoding", "water_source", "One-hot encoding", df, p, [])
    row = models.add_decision(sid, upload_id, "encoding", "water_source", "One-hot encoding", "nominal", details)
    assert models.get_decisions(sid, upload_id)[0]["details"]["assessment"]["verdict"] == dj.APPROPRIATE
    assert models.set_decision_outcome(sid, row["id"], "Accuracy went up")["outcome"] == "Accuracy went up"
    other = models.create_profile("Brian Kiprop", "Become an ML Engineer")["student_id"]
    assert models.set_decision_outcome(other, row["id"], "x") is None          # scoped to the owner
    with pytest.raises(ValueError):
        models.add_decision(sid, upload_id, "model", "", "Random Forest", "   ")  # a reason is required


def test_missing_journal_table_degrades(saved) -> None:
    sid, upload_id = saved
    models.set_unavailable_tables(["decision_journal"])
    assert models.get_decisions(sid) == []
    with pytest.raises(models.DatabaseError, match="Decision Journal is not set up yet"):
        models.add_decision(sid, upload_id, "model", "", "Random Forest", "a good first model")


def test_summary_badge_and_home_feed(saved, wash) -> None:
    sid, upload_id = saved
    for t in dj.ORDER:
        models.add_decision(sid, upload_id, t, "", "x", "because it fits the data")
    summary = pt.get_summary(sid)
    assert summary["decisions_recorded"] == 6
    assert {b["id"]: b["earned"] for b in summary["badges"]}["decision_maker"]
    assert any(i["kind"] == "Decision" and "(wash.csv)" in i["text"] for i in hf.recent_activity(summary, 20))


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

def _full_journal(df, p) -> list:
    D: list = []
    _entry(D, "target", "", "child_diarrhoea_2wks", df, p)
    _entry(D, "duplicates", "", "Drop duplicates by ID column", df, p)
    _entry(D, "missing_values", "minutes_to_water_round_trip", "Fill with the median", df, p)
    _entry(D, "missing_values", "water_treatment", "Fill with 'Unknown'", df, p)
    _entry(D, "encoding", "water_source", "Ordinal encoding", df, p)
    _entry(D, "encoding", "water_source", "One-hot encoding", df, p)
    _entry(D, "scaling", "", "RobustScaler", df, p)
    _entry(D, "model", "", "Logistic Regression", df, p)
    return D


def test_notebook_documents_every_decision(wash) -> None:
    df, p, _ = wash
    built = nbb.build(nbb.ProjectInput(p, _full_journal(df, p), "wash.csv", learner={"student_name": "Amina"}))
    nbformat.validate(built.notebook)
    md = "\n".join(c.source for c in built.notebook.cells if c.cell_type == "markdown")
    for text in ("> **Decision: Encoding choice (`water_source`): One-hot encoding**", "> *Why:* my reason",
                 "> *What happened:*", "> *Assessment:*", "## 9. Reflections", "Ordinal encoding, then One-hot"):
        assert text in md


def test_notebook_runs_end_to_end(wash, tmp_path) -> None:
    pytest.importorskip("sklearn")
    df, p, data = wash
    built = nbb.build(nbb.ProjectInput(p, _full_journal(df, p), "wash.csv", "csv", data), execute=True)
    assert built.run.complete and built.run.error is None
    out = "\n".join(o.get("text", "") for c in built.notebook.cells if c.cell_type == "code" for o in c.outputs)
    assert "Baseline accuracy:" in out and "Model accuracy:" in out
    assert built.run.namespace["X_train"].select_dtypes(exclude=np.number).empty


def test_report(wash) -> None:
    df, p, _ = wash
    report = dx.to_report(p, _full_journal(df, p), {"student_name": "Amina", "student_id": "MLA-2026-0001"})
    assert report.startswith("# Project report: wash.csv")
    assert "| Step | Decision | Choice | Assessment |" in report and "Target: **child_diarrhoea_2wks**" in report
    assert "## Open issues" in report and "## Reflection questions" in report
    assert "decisions have no note on what happened after" in report

"""Project Coach: roadmap, predict-then-compare, rubric, reasoning analytics, storage, publishing, release check."""

from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from database import models
from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import decision_journal as dj
from services import notebook_builder as nbb
from services import portfolio as pf
from services import portfolio_publish as pp
from services import project_coach as pc
from services import project_roadmap as pr
from services import project_rubric as rub
from services import reasoning_analytics as ra

GOOD = ("water_source has 9% missing and 5 categories, so I chose this over the alternative; I expect it keeps "
        "rows and will check the test score against the baseline.")


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, dict, bytes]:
    ds = dg.generate_dataset("WASH", "Intermediate", 700, seed=7)
    raw = dg.to_csv_bytes(ds)
    df = dp.read_dataset("wash.csv", raw)
    return df, dp.profile_dataset(df, "wash.csv"), raw


def _add(D: list, t: str, s: str, c: str, df, p, reason: str = GOOD, outcome: str = "") -> dict:
    d = {"id": len(D) + 1, "upload_id": 1, "decision_type": t, "subject": s, "choice": c, "reason": reason,
         "outcome": outcome, "details": dj.make_details(t, s, c, df, p, D),
         "created_at": f"2026-12-11T10:{len(D):02d}:00+00:00"}
    D.append(d)
    return d


def _full(df, p) -> list:
    D: list = []
    _add(D, "target", "", "child_diarrhoea_2wks", df, p)
    for s in dj.subjects("missing_values", p, D):
        _add(D, "missing_values", s, dj.options("missing_values", p, s, D)[0], df, p)
    _add(D, "duplicates", "", "Drop exact duplicates", df, p)
    for s in dj.subjects("encoding", p, D):
        _add(D, "encoding", s, "One-hot encoding", df, p)
    _add(D, "scaling", "", "No scaling", df, p)
    _add(D, "model", "", "Random Forest", df, p,
         outcome="Accuracy 0.87 equals the baseline of 0.87, so the model adds nothing yet; next I will try class weights.")
    return D


# ---------------------------------------------------------------------------
# Roadmap
# ---------------------------------------------------------------------------

def test_roadmap_from_upload(data) -> None:
    _, p, _ = data
    r = pr.roadmap(p)
    assert r.title == "Predict child diarrhoea (2 weeks)" and r.target_is_suggestion
    assert r.task == "classification" and r.difficulty in ("Beginner", "Intermediate", "Advanced")
    assert [s.title for s in r.stages] == list(pr.STAGE_TITLES.values())
    assert r.current == "understanding" and r.progress == 0 and r.time_label.startswith("About")
    assert [m["name"] for m in r.models] == ["Logistic Regression", "Random Forest"]
    assert "Model interpretation" in r.outcomes and any("Classification metrics" in o for o in r.outcomes)
    assert any("missing values" in t for t in r.stages[1].tasks)


def test_roadmap_progress_follows_the_work(data) -> None:
    df, p, _ = data
    D = _full(df, p)
    r = pr.roadmap(p, D, [], {"problem_statement": "x", "what_i_learned": "y"})
    status = {s.key: s.status for s in r.stages}
    assert status["understanding"] == status["cleaning"] == status["features"] == status["modeling"] == pr.DONE
    assert status["evaluation"] == pr.DONE and status["eda"] == pr.CURRENT and not r.target_is_suggestion


def test_regression_roadmap_and_titles() -> None:
    ds = dg.generate_dataset("Livelihoods", "Beginner", 400, seed=2)
    p = dp.profile_dataset(ds.df, "l.csv")
    r = pr.roadmap(p)
    assert r.title == "Predict monthly income (KES)" and r.task == "regression"
    assert r.models[0]["name"] == "Linear Regression" and any("Regression metrics" in o for o in r.outcomes)
    assert pr.humanize("readmitted_30d") == "readmitted (30 days)"


# ---------------------------------------------------------------------------
# Predict, then compare
# ---------------------------------------------------------------------------

def test_challenges_lock_until_the_target_is_chosen(data) -> None:
    df, p, _ = data
    assert "locked" in pc.spec("eda_groups", "setting", p, [], df)
    assert "locked" in pc.spec("model", "", p, [], df)
    assert "locked" in pc.spec("duplicates", "", p, [], None)            # needs the file


def test_compare_against_mentor_and_data(data) -> None:
    df, p, _ = data
    D: list = []
    r = pc.compare("target", "", "child_diarrhoea_2wks", pc.TASKS[0], GOOD, p, D, df)
    assert r["matched"] and r["closeness"] == pc.SPOT_ON
    _add(D, "target", "", "child_diarrhoea_2wks", df, p)
    dup = int(df.duplicated().sum())
    r = pc.compare("duplicates", "", "Drop exact duplicates", float(dup), GOOD, p, D, df)
    assert r["actual"] == f"{dup:,} rows" and r["closeness"] == pc.SPOT_ON
    r = pc.compare("encoding", "water_source", "Ordinal encoding", 4.0, "simpler", p, D, df)
    assert not r["matched"] and r["mentor"] == "One-hot encoding" and r["your_verdict"] == dj.RISKY
    assert "What would have to be true" in r["takeaway"] and r["reason_score"]["score"] < 30
    subject = pc.subjects("eda_groups", p, D)[0]
    spec = pc.spec("eda_groups", subject, p, D, df)
    r = pc.compare("eda_groups", subject, spec["options"][0], 13.0, GOOD, p, D, df)
    assert r["mentor"] in spec["options"] and "overall" in r["actual_text"]
    base = df["child_diarrhoea_2wks"].astype(str).value_counts(normalize=True).iloc[0] * 100
    r = pc.compare("model", "", "Random Forest", round(base), GOOD, p, D, df)
    assert r["closeness"] == pc.SPOT_ON and "most common class" in r["actual_text"]


def test_evaluation_prediction_is_checked_later(data) -> None:
    df, p, _ = data
    D = _full(df, p)
    r = pc.compare("evaluation", "", pc.EVAL_OPTIONS[0], 78.0, GOOD, p, D, None)
    assert r["actual"] == "" and r["matched"] is None
    row = pc.record_fields(r, GOOD)
    verdict, matched, details = pc.evaluation_result(
        row, {"accuracy": 0.87, "baseline_accuracy": 0.87, "balanced_accuracy": 0.5}, "classification")
    assert verdict == pc.EVAL_OPTIONS[1] and not matched and details["closeness"] == pc.CLOSE


def test_scaling_mentor_prefers_robust_with_outliers(data) -> None:
    df, p, _ = data
    D: list = []
    _add(D, "target", "", "child_diarrhoea_2wks", df, p)
    assert dj.assess("scaling", "", "MinMaxScaler", p, D)["verdict"] == dj.CONSIDER
    assert pc.compare("scaling", "", "MinMaxScaler", "x", GOOD, p, D, df)["mentor"] == "RobustScaler"


# ---------------------------------------------------------------------------
# Rubric and analytics
# ---------------------------------------------------------------------------

def test_rubric_weights_and_evidence(data) -> None:
    df, p, _ = data
    assert sum(w for _, w in rub.CATEGORIES.values()) == 100
    empty = rub.evaluate(p, [], [], None)
    assert empty["score"] == 0 or empty["score"] < 15
    D = _full(df, p)
    preds = [{"challenge": c} for c in ("target", "eda_groups", "eda_driver", "evaluation")]
    folio = {"problem_statement": "Which household water and sanitation factors are linked to child diarrhoea "
                                  "in rural Kenya?", "key_findings": "Households using unprotected wells have a 22% "
                                  "rate of child_diarrhoea_2wks against 13% overall, the largest gap in the data.",
             "limitations": "The data is cross-sectional, so these are associations and not causes.",
             "next_steps": "Use class weights and tune the threshold to improve recall.",
             "what_i_learned": "Accuracy hid a model that never predicts a case; balanced accuracy showed it."}
    full = rub.evaluate(p, D, preds, folio)
    assert full["score"] >= 75 and full["level"] in ("Proficient", "Strong")
    assert len(empty["improvements"]) == 3 and empty["improvements"][0]["points"] >= empty["improvements"][-1]["points"]
    rows = rub.compare_self(full, {"modeling": "Beginning", "eda": "Strong"})
    assert {r["category"] for r in rows} == {"Modeling", "EDA"}
    assert "Areas for improvement" in rub.markdown(empty)


def test_reasoning_growth_answers_the_three_questions(data) -> None:
    df, p, _ = data
    D: list = []
    for reason in ("it is simple", "because it is easy", GOOD, GOOD, GOOD, GOOD):
        _add(D, "encoding", "water_source", "Ordinal encoding" if reason != GOOD else "One-hot encoding", df, p, reason)
    D[-1]["details"]["reason_history"] = [{"reason": "x", "score": 10}]
    g = ra.growth(D, {1: p}, [])
    assert g["trend"]["verdict"] == ra.IMPROVING and g["trend"]["change"] > 0
    assert g["most_revised"]["label"] == "Encoding choice" and g["most_revised"]["choice_changes"] == 1
    assert g["rewrite_gain"] > 0 and g["weakest"] in g["reason_criteria"]
    questions = [q for q, _ in ra.answers(g)]
    assert questions == ["Is my reasoning improving?", "Which reasoning category is weakest?",
                         "Which decisions do I revise most?"]
    assert ra.growth(D[:2], {1: p})["trend"]["verdict"] == ra.TOO_FEW


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

@pytest.fixture
def upload(data) -> tuple[str, int]:
    _, p, raw = data
    sid = models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]
    return sid, models.save_upload(sid, "wash.csv", "csv", p, raw)["id"]


def test_predictions_and_self_assessment_storage(upload, data) -> None:
    df, p, _ = data
    sid, uid = upload
    r = pc.compare("target", "", "child_diarrhoea_2wks", pc.TASKS[0], GOOD, p, [], df)
    row = models.add_prediction(sid, uid, pc.record_fields(r, GOOD))
    assert row["matched"] is True and row["details"]["closeness"] == pc.SPOT_ON and row["created_at"]
    assert models.get_predictions(sid, uid)[0]["challenge"] == "target"
    done = models.set_prediction_result(sid, row["id"], "Clearly better than the baseline", False, {"closeness": "off"})
    assert done["actual"].startswith("Clearly") and done["matched"] is False
    with pytest.raises(ValueError):
        models.add_prediction(sid, uid, {"stage": "eda", "challenge": "x", "grade": "A"})
    models.save_portfolio(sid, uid, {"title": "Water and health"})
    models.save_self_assessment(sid, uid, {"modeling": "Proficient"})
    folio = models.get_portfolio(sid, uid)
    assert folio["self_assessment"] == {"modeling": "Proficient"} and folio["title"] == "Water and health"
    with pytest.raises(ValueError):
        models.save_self_assessment(sid, uid, {"modeling": "Excellent"})


def test_missing_predictions_table_degrades(upload) -> None:
    sid, uid = upload
    models.set_unavailable_tables(["stage_predictions"])
    assert models.get_predictions(sid) == []
    with pytest.raises(models.DatabaseError, match="Project Coach is not set up yet"):
        models.add_prediction(sid, uid, {"stage": "eda", "challenge": "eda_groups"})


# ---------------------------------------------------------------------------
# Publishing and release verification
# ---------------------------------------------------------------------------

def _zip_with(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, body in files.items():
            z.writestr(f"proj/{name}", body)
    return buf.getvalue()


def test_publish_check_finds_problems() -> None:
    checks = {c.label: c for c in pp.publish_check(_zip_with({
        "README.md": "# T\n\n## Data\n\n## Results\n\nSee ![f](figures/missing.png) and TODO.\n",
        "requirements.txt": "pandas\n"}))}
    assert not checks["Links and figures resolve"].ok and "figures/missing.png" in checks["Links and figures resolve"].detail
    assert not checks["No empty sections"].ok and "Data" in checks["No empty sections"].detail
    assert not checks["No placeholder text"].ok and not checks[".gitignore present"].ok
    assert not checks["Notebook runs cleanly"].ok and not checks["Project report included"].ok
    assert pp.empty_sections("# A\n## B\n### C\ntext\n## D\n") == ["D"]


def test_exported_project_is_publishable(data) -> None:
    pytest.importorskip("sklearn")
    df, p, raw = data
    project = nbb.ProjectInput(p, _full(df, p), "wash.csv", "csv", raw, {"student_name": "Amina Otieno"}, {})
    built = nbb.build(project, execute=True)
    for include in (False, True):
        z = pf.repository(project, built, include, [], rub.markdown(rub.evaluate(p, project.decisions, [], {})))
        assert all(c.ok for c in pp.publish_check(z)), [c for c in pp.publish_check(z) if not c.ok]
        names = zipfile.ZipFile(io.BytesIO(z)).namelist()
        assert any(n.endswith("reports/project_report.md") for n in names)
        assert any(n.endswith("reports/project_rubric.md") for n in names)
    metrics = pf.model_metrics(built, "classification")
    assert 0 <= metrics["accuracy"] <= 1 and 0 <= metrics["baseline_accuracy"] <= 1
    report = pp.project_report(project, built, [])
    for heading in ("## 1. Summary", "## 2. Project plan", "## 4. Method", "## 6. Results", "## 9. Reflection"):
        assert heading in report


def test_release_check_in_demo_mode(monkeypatch) -> None:
    pytest.importorskip("sklearn")
    from database import diagnostics as dx
    from services import release_check

    monkeypatch.setenv("AI_PROVIDER_MODE", "OFFLINE_ONLY")
    checks = release_check.run()
    assert [c.name for c in checks] == ["1. Migrations applied", "2. Database health", "3. Portfolio Builder data",
                                        "4. Notebook export", "5. Project ZIP export", "6. AI providers"]
    assert checks[5].status == dx.PASS and "OFFLINE_ONLY" in checks[5].detail
    assert [c.status for c in checks[:3]] == [dx.SKIP] * 3
    assert checks[3].status == dx.PASS and checks[4].status == dx.PASS, [c.detail for c in checks]

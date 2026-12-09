"""Dataset Workspace: profiler, AI Dataset Mentor, persistence and the Home feed."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from database import models
from services import ai_instructor
from services import curriculum_manager as cm
from services import dataset_generator as dg
from services import dataset_mentor as dm
from services import dataset_profiler as dp
from services import home_feed as hf
from services import progress_tracker as pt


@pytest.fixture()
def survey() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "household_id": [f"HH{i:04d}" for i in range(n)],
        "water_source": rng.choice(["Borehole", "Piped", "River", "borehole "], n),
        "distance_km": rng.gamma(2, 1.5, n).round(2),
        "income_kes": [f"{v:,.0f}" for v in rng.normal(15000, 4000, n)],
        "survey_date": pd.date_range("2026-01-01", periods=n).astype(str),
        "household_size": rng.integers(1, 10, n).astype(float),
        "diarrhoea_case": rng.choice(["Yes", "No"], n),
    })
    df.loc[:19, "household_size"] = np.nan
    df.loc[5, "distance_km"] = 250.0
    return pd.concat([df, df.head(3)], ignore_index=True)


@pytest.fixture()
def profile(survey: pd.DataFrame) -> dict:
    return dp.profile_dataset(survey, "household_survey.csv")


@pytest.fixture()
def student() -> str:
    return models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

def test_reads_csv_excel_and_parquet(survey: pd.DataFrame) -> None:
    csv = survey.to_csv(index=False).encode()
    xlsx, parquet = io.BytesIO(), io.BytesIO()
    survey.to_excel(xlsx, index=False)
    survey.to_parquet(parquet)
    for name, data in [("a.csv", csv), ("a.xlsx", xlsx.getvalue()), ("a.parquet", parquet.getvalue())]:
        assert dp.read_dataset(name, data).shape == survey.shape


def test_semicolon_and_latin1_csv() -> None:
    df = dp.read_dataset("s.csv", "name;value\nCaf\xe9;1\nNa\xefrobi;2\n".encode("latin-1"))
    assert df.columns.tolist() == ["name", "value"] and df.shape == (2, 2)


@pytest.mark.parametrize("name, data, message", [
    ("notes.docx", b"x", "CSV, Excel"),
    ("empty.csv", b"", "empty"),
    ("huge.csv", b"a" * (dp.MAX_BYTES + 1), "25 MB"),
    ("bad.parquet", b"not parquet", "Could not read"),
])
def test_bad_files_raise_friendly_errors(name: str, data: bytes, message: str) -> None:
    with pytest.raises(dp.DatasetError, match=message):
        dp.read_dataset(name, data)


def test_column_kinds(profile: dict) -> None:
    kinds = {c["name"]: c["kind"] for c in profile["column_profiles"]}
    assert kinds == {"household_id": "identifier", "water_source": "categorical",
                     "distance_km": "numeric", "income_kes": "numeric_text",
                     "survey_date": "datetime", "household_size": "numeric",
                     "diarrhoea_case": "boolean"}


def test_profile_facts_and_warnings(profile: dict) -> None:
    assert (profile["rows"], profile["columns"], profile["duplicate_rows"]) == (203, 7, 3)
    size = next(c for c in profile["column_profiles"] if c["name"] == "household_size")
    assert size["missing"] == 23 and size["stats"]["min"] >= 1
    distance = next(c for c in profile["column_profiles"] if c["name"] == "distance_km")
    assert distance["outliers"] >= 1 and distance["stats"]["max"] == 250.0
    notes = " ".join(profile["warnings"])
    assert "3 duplicate rows" in notes and "income_kes: numbers stored as text" in notes
    assert "water_source: inconsistent category labels" in notes
    assert profile["target_candidates"][0] == {
        "column": "diarrhoea_case", "task": "classification", "reason": "name suggests an outcome"}
    assert len(profile["sample_rows"]) == dp.SAMPLE_ROWS
    json.dumps(profile)  # stored as jsonb


def test_target_detection_on_every_lab_domain() -> None:
    for domain in dg.DOMAINS:
        ds = dg.generate_dataset(domain, "Advanced", 300, seed=2)
        p = dp.profile_dataset(dp.read_dataset("x.csv", dg.to_csv_bytes(ds)), "x.csv")
        assert p["target_candidates"][0]["column"] == ds.template.target, domain


def test_prompt_context_has_columns_samples_and_is_bounded(profile: dict) -> None:
    text = dp.to_prompt_context(profile)
    for name in ("water_source", "distance_km", "diarrhoea_case", "Sample rows", "Likely target"):
        assert name in text
    assert len(dp.to_prompt_context(profile, max_chars=300)) < 360


def test_load_code() -> None:
    assert dp.load_code("my data.xlsx") == "df = pd.read_excel('my data.xlsx')"
    assert dp.load_code("a.parquet") == "df = pd.read_parquet('a.parquet')"


# ---------------------------------------------------------------------------
# AI Dataset Mentor
# ---------------------------------------------------------------------------

def test_journey_has_eight_steps_in_order() -> None:
    assert [s.key for s in dm.JOURNEY] == ["columns", "dtypes", "missing", "distributions",
                                          "outliers", "features", "model", "evaluation"]
    assert dm.step(-3).key == "columns" and dm.step(99).key == "evaluation"


def test_lesson_bridge_uses_real_columns(profile: dict) -> None:
    assert "`water_source`" in dm.lesson_bridge(profile, cm.get_lesson("ml-03-02"))  # One-Hot Encoding
    assert "`household_size` (11.3% missing)" in dm.lesson_bridge(profile, cm.get_lesson("ml-02-01"))
    assert "`diarrhoea_case` (classification)" in dm.lesson_bridge(profile, cm.get_lesson("ml-10-01"))


def test_welcome_opens_with_the_required_line(profile: dict) -> None:
    msg = dm.welcome_message(profile, 0, cm.get_lesson("ml-03-02"), {"student_name": "Amina Otieno"})
    assert "Let's explore your dataset together." in msg
    assert "household_survey.csv" in msg and "One-Hot Encoding" in msg and "step 1" in msg


@pytest.mark.parametrize("stage", range(8))
def test_offline_reply_is_specific_to_the_dataset(profile: dict, stage: int) -> None:
    reply = dm.offline_reply("help", profile, stage, cm.get_lesson("ml-03-02"))
    assert f"Step {stage + 1} of 8" in reply and "pd.read_csv('household_survey.csv')" in reply
    code = reply.split("```python\n")[1].split("```")[0]
    compile(code, "<offline>", "exec")


def test_instructor_prompt_carries_dataset_context(monkeypatch, profile: dict) -> None:
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"))])])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(ai_instructor, "get_client", lambda: fake)
    lesson = cm.get_lesson("ml-03-02")
    "".join(ai_instructor.stream_reply([{"role": "user", "content": "go"}], lesson, None, set(),
                                       {"profile": profile, "stage": 5}))
    system = calls[0]["messages"][0]["content"]
    assert "One-Hot Encoding" in system and "LEARNER'S DATASET" in system
    assert "step 6 of 8: Feature engineering" in system and "water_source" in system
    assert "Do not use emojis" in system


def test_instructor_without_dataset_is_unchanged() -> None:
    lesson = cm.get_lesson("ml-03-02")
    assert "LEARNER'S DATASET" not in ai_instructor.build_system_prompt(lesson)
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "x"}], lesson,
                                               dataset=None))
    assert "Offline mode: guidance generated from your dataset" not in reply


def test_offline_instructor_uses_dataset_mentor(profile: dict) -> None:
    reply = "".join(ai_instructor.stream_reply([{"role": "user", "content": "x"}],
                                               cm.get_lesson("ml-03-02"), None, set(),
                                               {"profile": profile, "stage": 2}))
    assert "Step 3 of 8: Missing values" in reply and "household_size" in reply


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def test_upload_round_trip_and_stage(student: str, profile: dict) -> None:
    row = models.save_upload(student, "household_survey.csv", "csv", profile, b"a,b\n1,2\n")
    assert row["journey_stage"] == 0 and row["storage_path"].startswith(f"{student}/")
    assert models.download_file(models.BUCKET_WORKSPACE, row["storage_path"]) == b"a,b\n1,2\n"
    assert models.set_upload_stage(student, row["id"], 4)["journey_stage"] == 4
    assert models.get_uploads(student)[0]["profile"]["rows"] == profile["rows"]
    with pytest.raises(ValueError):
        models.set_upload_stage(student, row["id"], 8)
    with pytest.raises(ValueError):
        models.save_upload(student, "x.json", "json", profile)


def test_stage_update_is_scoped_to_the_owner(student: str, profile: dict) -> None:
    row = models.save_upload(student, "a.csv", "csv", profile)
    other = models.create_profile("Brian Kiprop", "Become an ML Engineer")["student_id"]
    assert models.set_upload_stage(other, row["id"], 3) is None
    assert models.get_uploads(student)[0]["journey_stage"] == 0


def test_delete_profile_removes_uploads_and_files(student: str, profile: dict, memory_db) -> None:
    row = models.save_upload(student, "a.csv", "csv", profile, b"x")
    models.delete_profile(student)
    assert models.get_uploads(student) == []
    assert row["storage_path"] not in memory_db.objects.get(models.BUCKET_WORKSPACE, {})


# ---------------------------------------------------------------------------
# Home feed and badges
# ---------------------------------------------------------------------------

def test_recent_activity_merges_all_sources_newest_first(student: str, profile: dict) -> None:
    pt.complete_lesson(student, "py-01-01", 4)
    models.save_dataset(student, "WASH", "Beginner", 500, "wash.csv")
    models.save_upload(student, "household_survey.csv", "csv", profile)
    models.save_review(student, "nb.ipynb", 72, {"score": 72})
    feed = hf.recent_activity(pt.get_summary(student))
    assert {i["kind"] for i in feed} == {"Lesson", "Dataset Lab", "Workspace", "Review"}
    assert [i["when"] for i in feed] == sorted((i["when"] for i in feed), reverse=True)


def test_next_step_rules(student: str, profile: dict) -> None:
    rec = pt.recommended_lesson(student, "python_foundations")
    assert hf.next_step(pt.get_summary(student), rec)["page"] == "lesson"
    for lid in ("py-01-01", "py-01-02", "py-02-01"):
        pt.complete_lesson(student, lid, 4)
    assert hf.next_step(pt.get_summary(student), rec)["page"] == "review"
    row = models.save_upload(student, "s.csv", "csv", profile)
    step = hf.next_step(pt.get_summary(student), rec)
    assert step["page"] == "workspace" and "step 1 of 8" in step["reason"]
    models.set_upload_stage(student, row["id"], 7)
    models.save_review(student, "nb.ipynb", 40, {"score": 40})
    assert hf.next_step(pt.get_summary(student), rec)["page"] == "review"
    assert set(hf.PAGE_PATHS) >= {"lesson", "review", "workspace"}


def test_workspace_badges(student: str, profile: dict) -> None:
    row = models.save_upload(student, "s.csv", "csv", profile)
    badges = {b["id"]: b["earned"] for b in pt.get_summary(student)["badges"]}
    assert badges["own_data"] and not badges["full_journey"]
    models.set_upload_stage(student, row["id"], 7)
    assert {b["id"]: b["earned"] for b in pt.get_summary(student)["badges"]}["full_journey"]

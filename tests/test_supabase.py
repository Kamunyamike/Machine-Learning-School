"""Tests for the Supabase data layer (database/models.py + supabase_client.py).

Three levels:
1. Behaviour: every models.* function against the in-memory backend, which
   mirrors the constraints in database/schema.sql.
2. Wire format: the REAL supabase-py SDK with a mocked HTTP transport, to check
   the exact PostgREST / Storage requests that models.* sends.
3. Live (opt-in): set RUN_LIVE_SUPABASE_TESTS=1 plus SUPABASE_URL and
   SUPABASE_KEY to round-trip against a real project. It cleans up after itself.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote, urlparse

import httpx
import pytest

from database import models, supabase_client
from database.memory_client import MemoryClient

ID_FORMAT = re.compile(r"^MLA-\d{4}-\d{4,}$")


# ---------------------------------------------------------------------------
# 1. Behaviour (in-memory backend)
# ---------------------------------------------------------------------------

class TestStudentIds:
    def test_format_student_id(self):
        assert models.format_student_id(2026, 1) == "MLA-2026-0001"
        assert models.format_student_id(2026, 42) == "MLA-2026-0042"
        assert models.format_student_id(2026, 12345) == "MLA-2026-12345"

    @pytest.mark.parametrize("raw", ["MLA-2026-0001", "mla-2026-0001", " MLA 2026 0001 ",
                                     "MLA20260001", "mla2026-1", "MLA-2026-001"])
    def test_normalize_accepts_loose_input(self, raw):
        assert models.normalize_student_id(raw) == "MLA-2026-0001"

    @pytest.mark.parametrize("bad", ["", "MLA-26-0001", "ABC-2026-0001", "MLA-2026-0000",
                                     "MLA-2026-K7QP", "Amina Otieno", "MLA-2026-"])
    def test_normalize_rejects_bad_ids(self, bad):
        with pytest.raises(ValueError, match="MLA-2026-0001"):
            models.normalize_student_id(bad)

    def test_storage_keys_use_student_id(self):
        key = models.storage_key("MLA-2026-0001", "my notebook (final).ipynb")
        assert key.startswith("MLA-2026-0001/") and key.endswith("_my_notebook_final_.ipynb")
        with pytest.raises(ValueError):
            models.storage_key("Amina Otieno", "x.csv")


class TestDisplayNames:
    @pytest.mark.parametrize("raw,expected", [
        ("  Amina   Otieno ", "Amina Otieno"), ("O'Brien-Wanjiru", "O'Brien-Wanjiru"),
        ("Zoë Ndlovu", "Zoë Ndlovu"), ("amina otieno", "Amina Otieno"),
        ("KWAME o'brien", "KWAME o'brien"),
    ])
    def test_clean_display_name(self, raw, expected):
        assert models.clean_display_name(raw) == expected

    @pytest.mark.parametrize("bad", ["", "A", "x" * 61, "Robert'); DROP TABLE--", "user_1", "50 Cent"])
    def test_invalid_names_rejected(self, bad):
        with pytest.raises(ValueError):
            models.clean_display_name(bad)


class TestProfiles:
    def test_create_assigns_sequential_student_ids(self, learner, sid):
        year = datetime.now(timezone.utc).year
        assert sid == f"MLA-{year}-0001"
        second = models.create_profile("Kwame Mensah", "Analyse and visualise data")
        third = models.create_profile("Zoë Ndlovu", "Understand deep learning")
        assert [second["student_id"], third["student_id"]] == [f"MLA-{year}-0002", f"MLA-{year}-0003"]
        assert learner["student_name"] == "Amina Otieno" and learner["level"] == "Beginner"
        assert models.get_profile(sid)["id"] == learner["id"]
        assert models.get_profile(sid.lower().replace("-", ""))["id"] == learner["id"]
        assert models.get_profile(f"MLA-{year}-0999") is None

    def test_same_name_different_learners(self, learner):
        twin = models.create_profile("Amina Otieno", "Understand deep learning")
        assert twin["student_id"] != learner["student_id"]

    def test_readiness_is_stored(self):
        readiness = {"skills": {"python": 75}, "recommended_path": "data_analysis"}
        p = models.create_profile("Kwame Mensah", "Analyse and visualise data", "Intermediate",
                                  "data_analysis", "data_analysis", readiness)
        stored = models.get_profile(p["student_id"])
        assert stored["readiness"] == readiness and stored["recommended_path"] == "data_analysis"

    @pytest.mark.parametrize("kwargs", [{"goal": ""}, {"goal": "x", "level": "Wizard"}])
    def test_create_validation(self, kwargs):
        with pytest.raises(ValueError):
            models.create_profile("Valid Name", **kwargs)

    def test_bad_id_rejected_by_check_constraint(self, memory_db):
        with pytest.raises(Exception, match="check constraint"):
            memory_db.table("users_profile").insert(
                {"student_id": "MLA-26-XX", "student_name": "Bad", "goal": "x"}).execute()

    def test_update_profile(self, sid):
        updated = models.update_profile(sid, level="Intermediate", learning_path="machine_learning",
                                        student_name="amina wanjiru", student_id="MLA-2026-9999")
        assert updated["level"] == "Intermediate" and updated["learning_path"] == "machine_learning"
        assert updated["student_name"] == "Amina Wanjiru"
        assert updated["student_id"] == sid  # the id itself can never be changed
        with pytest.raises(ValueError):
            models.update_profile(sid, level="Grandmaster")


class TestProgress:
    def test_upsert_keeps_one_row_and_unsent_fields(self, sid):
        models.upsert_progress(sid, "machine_learning", "ml-01-01", "in_progress")
        models.upsert_progress(sid, "machine_learning", "ml-01-01", "completed", 80, "Useful")
        models.upsert_progress(sid, "machine_learning", "ml-01-01", "completed")
        rows = models.get_progress(sid)
        assert len(rows) == 1 and rows[0]["student_id"] == sid
        assert rows[0]["status"] == "completed"
        assert rows[0]["score"] == 80 and rows[0]["reflection"] == "Useful"

    def test_score_clamped_and_status_validated(self, sid):
        assert models.upsert_progress(sid, "p", "l", "completed", score=250)["score"] == 100
        with pytest.raises(ValueError):
            models.upsert_progress(sid, "p", "l", "done")

    def test_progress_requires_existing_student(self):
        with pytest.raises(models.DatabaseError):
            models.upsert_progress("MLA-2026-9999", "p", "l", "completed")

    def test_namesakes_are_isolated(self, learner, sid):
        twin = models.create_profile("Amina Otieno", "x")["student_id"]
        models.upsert_progress(twin, "p", "l1", "completed")
        assert models.get_progress(sid) == []
        assert len(models.get_progress(twin)) == 1


class TestReviewsAndDatasets:
    def test_save_review_uploads_files(self, sid):
        report = {"score": 84, "rubric": {"coding": 90}, "strengths": ["Clear"]}
        row = models.save_review(sid, "loan model.ipynb", 84, report,
                                 notebook_bytes=b'{"cells": []}', report_text="# Report")
        assert row["student_id"] == sid
        assert row["notebook_path"].startswith(f"{sid}/")
        assert row["report_path"].endswith("_loan_model_review.md")
        assert models.download_file(models.BUCKET_NOTEBOOKS, row["notebook_path"]) == b'{"cells": []}'
        assert models.download_file(models.BUCKET_REPORTS, row["report_path"]) == b"# Report"
        assert models.get_reviews(sid)[0]["feedback"] == report

    def test_reviews_newest_first_and_limit(self, sid):
        for i, score in enumerate([50, 250, 70]):
            models.save_review(sid, f"nb{i}.ipynb", score, {})
        reviews = models.get_reviews(sid)
        assert [r["filename"] for r in reviews] == ["nb2.ipynb", "nb1.ipynb", "nb0.ipynb"]
        assert reviews[1]["score"] == 100
        assert len(models.get_reviews(sid, limit=2)) == 2

    def test_save_dataset_uploads_csv(self, sid):
        row = models.save_dataset(sid, "WASH", "Beginner", 500, "wash_beginner_500.csv", b"a,b\n1,2\n")
        assert row["rows"] == 500 and row["dataset_name"] == "wash_beginner_500.csv"
        assert row["storage_path"].startswith(f"{sid}/")
        assert models.download_file(models.BUCKET_DATASETS, row["storage_path"]) == b"a,b\n1,2\n"
        assert models.get_datasets(sid)[0]["domain"] == "WASH"

    def test_unknown_bucket_rejected(self):
        with pytest.raises(ValueError):
            models.download_file("secrets", "x")

    def test_delete_profile_cascades_and_removes_files(self, sid, memory_db):
        models.upsert_progress(sid, "p", "l", "completed")
        models.save_review(sid, "a.ipynb", 70, {}, b"{}", "r")
        models.save_dataset(sid, "Retail", "Advanced", 100, "r.csv", b"x")
        models.delete_profile(sid)
        assert models.get_profile(sid) is None
        assert models.get_progress(sid) == [] and models.get_reviews(sid) == []
        assert models.get_datasets(sid) == []
        assert all(not objs for objs in memory_db.objects.values())


class TestErrorsAndConfig:
    def test_backend_failures_become_database_error(self):
        class Broken:
            def table(self, *_):
                raise httpx.ConnectError("no route to host")

        supabase_client.set_client_override(Broken())
        with pytest.raises(models.DatabaseError, match=r"get_progress\(\) failed") as err:
            models.get_progress("MLA-2026-0001")
        assert err.value.operation == "get_progress()"
        assert err.value.info.exc_type == "ConnectError" and err.value.info.category == "connection"

    def test_demo_mode_when_no_secrets(self, monkeypatch):
        supabase_client.set_client_override(None)
        monkeypatch.delenv("SUPABASE_URL", raising=False)
        monkeypatch.delenv("SUPABASE_KEY", raising=False)
        assert supabase_client.get_config() is None
        assert supabase_client.is_demo_mode()

    @pytest.mark.parametrize("url,key,expected", [
        ("https://abc.supabase.co", "sb_secret_x", True),
        ("https://your-project.supabase.co", "sb_secret_x", False),
        ("https://abc.supabase.co", "", False),
    ])
    def test_config_from_env(self, monkeypatch, url, key, expected):
        monkeypatch.setenv("SUPABASE_URL", url)
        monkeypatch.setenv("SUPABASE_KEY", key)
        assert (supabase_client.get_config() is not None) is expected


# ---------------------------------------------------------------------------
# 2. Wire format: the real supabase-py SDK with a mocked HTTP transport
# ---------------------------------------------------------------------------

@pytest.fixture
def real_sdk():
    """A genuine supabase.Client whose HTTP calls are captured instead of sent."""
    from supabase import ClientOptions, create_client

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if "/storage/v1/" in request.url.path:
            return httpx.Response(200, json={"Key": "x", "Id": "1"})
        body = json.loads(request.content) if request.content else {}
        row = {"id": 1, "created_at": "2026-12-09T10:00:00+00:00", **(body if isinstance(body, dict) else {})}
        return httpx.Response(200, json=[row])

    client = create_client("https://demo-ref.supabase.co", "sb_secret_test",
                           options=ClientOptions(httpx_client=httpx.Client(
                               transport=httpx.MockTransport(handler))))
    supabase_client.set_client_override(client)
    yield calls
    supabase_client.set_client_override(None)


def _query(req: httpx.Request) -> dict[str, list[str]]:
    return parse_qs(urlparse(str(req.url)).query)


def test_sdk_profile_lookup_by_student_id(real_sdk):
    models.get_profile("mla 2026 0001")
    req = real_sdk[0]
    assert req.method == "GET" and req.url.path == "/rest/v1/users_profile"
    assert _query(req)["student_id"] == ["eq.MLA-2026-0001"]
    assert req.headers["apikey"] == "sb_secret_test"


def test_sdk_create_profile_lets_database_assign_id(real_sdk):
    models.create_profile("Amina Otieno", "Build machine learning models")
    assert len(real_sdk) == 1  # one round trip: no client-side ID guessing
    insert = real_sdk[0]
    assert insert.method == "POST" and insert.url.path == "/rest/v1/users_profile"
    body = json.loads(insert.content)
    assert "student_id" not in body  # allocated by allocate_student_id() column default
    assert body["student_name"] == "Amina Otieno"
    assert "return=representation" in insert.headers["prefer"]


def test_sdk_progress_upsert_uses_on_conflict(real_sdk):
    models.upsert_progress("MLA-2026-0001", "machine_learning", "ml-02-01", "completed", 80)
    req = real_sdk[0]
    assert req.method == "POST" and req.url.path == "/rest/v1/progress"
    assert _query(req)["on_conflict"] == ["student_id,lesson"]
    assert "resolution=merge-duplicates" in req.headers["prefer"]
    body = json.loads(req.content)
    assert body["student_id"] == "MLA-2026-0001" and body["score"] == 80
    assert "reflection" not in body  # unsent fields stay untouched


def test_sdk_review_uploads_to_private_buckets_then_inserts(real_sdk):
    models.save_review("MLA-2026-0001", "loan.ipynb", 84, {"score": 84},
                       notebook_bytes=b"{}", report_text="# r")
    nb_up, report_up, insert = real_sdk
    assert unquote(nb_up.url.path).startswith("/storage/v1/object/notebooks/MLA-2026-0001/")
    assert nb_up.headers["x-upsert"] == "true"
    assert unquote(report_up.url.path).startswith("/storage/v1/object/reports/MLA-2026-0001/")
    assert insert.url.path == "/rest/v1/notebook_reviews"
    body = json.loads(insert.content)
    assert body["feedback"] == {"score": 84} and body["student_id"] == "MLA-2026-0001"


def test_sdk_reviews_ordered_newest_first(real_sdk):
    models.get_reviews("MLA-2026-0001", limit=3)
    q = _query(real_sdk[0])
    assert q["order"] == ["created_at.desc"] and q["student_id"] == ["eq.MLA-2026-0001"]
    assert q["limit"] == ["3"]


def test_sdk_dataset_download(real_sdk):
    models.download_file(models.BUCKET_DATASETS, "MLA-2026-0001/x.csv")
    req = real_sdk[0]
    assert req.method == "GET"
    assert unquote(req.url.path).endswith("/object/datasets/MLA-2026-0001/x.csv")


# ---------------------------------------------------------------------------
# 3. Live round-trip against a real Supabase project (opt-in)
# ---------------------------------------------------------------------------

live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_SUPABASE_TESTS") != "1"
    or not os.environ.get("SUPABASE_URL") or not os.environ.get("SUPABASE_KEY"),
    reason="set RUN_LIVE_SUPABASE_TESTS=1, SUPABASE_URL and SUPABASE_KEY to run live tests")


@live
def test_live_round_trip():
    supabase_client.set_client_override(None)
    sid = models.create_profile("Pytest Learner", "Build machine learning models")["student_id"]
    try:
        models.upsert_progress(sid, "machine_learning", "ml-01-01", "completed", 80, "live")
        review = models.save_review(sid, "live.ipynb", 77, {"ok": True}, b"{}", "# live")
        dataset = models.save_dataset(sid, "Finance", "Beginner", 100, "live.csv", b"a\n1\n")
        assert models.get_progress(sid)[0]["score"] == 80
        assert models.get_reviews(sid)[0]["feedback"] == {"ok": True}
        assert models.download_file(models.BUCKET_REPORTS, review["report_path"]) == b"# live"
        assert models.download_file(models.BUCKET_DATASETS, dataset["storage_path"]) == b"a\n1\n"
    finally:
        models.delete_profile(sid)
    assert models.get_profile(sid) is None


def test_memory_client_is_isolated_per_test(memory_db):
    assert isinstance(memory_db, MemoryClient) and memory_db.tables == {}

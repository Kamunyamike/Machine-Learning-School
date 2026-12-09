"""System diagnostics and error reporting, against the real supabase-py SDK.

Each scenario fakes what Supabase actually returns (PostgREST and Storage
JSON errors) through an httpx MockTransport, so the classification is tested
on the genuine exception types the SDK raises.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Callable

import httpx
import pytest

from database import diagnostics as dx
from database import models
from database import supabase_client as sc
from database.errors import describe

URL = "https://abcdefghijklmnop.supabase.co"
NOW = "2026-12-09T10:00:00+00:00"


def _bucket(name: str) -> dict:
    return {"id": name, "name": name, "owner": "", "public": False, "created_at": NOW,
            "updated_at": NOW, "file_size_limit": None, "allowed_mime_types": None}


def healthy(request: httpx.Request) -> httpx.Response:
    """A correctly configured project."""
    path = request.url.path
    if path.endswith("/rpc/health_check"):
        return httpx.Response(200, json=1)
    if path == "/storage/v1/bucket":
        return httpx.Response(200, json=[_bucket(b) for b in models.BUCKETS])
    if path.startswith("/storage/v1/object/list/"):
        return httpx.Response(200, json=[])
    if request.method == "POST" and path.endswith("/users_profile"):
        return httpx.Response(400, json={"code": "23514", "details": None, "hint": None, "message":
                              'new row for relation "users_profile" violates check constraint '
                              '"users_profile_student_id_check"'})
    return httpx.Response(200, json=[])


def without(tables: set[str] = frozenset(), buckets: set[str] = frozenset(), rpc: bool = True,
            base: Callable = healthy) -> Callable:
    """Healthy, except for the given missing tables, buckets or health_check function."""
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        name = path.rsplit("/", 1)[-1]
        if path.startswith("/rest/v1/") and name in tables:
            return httpx.Response(404, json={"code": "PGRST205", "details": None, "hint": None,
                                  "message": f"Could not find the table 'public.{name}' in the schema cache"})
        if not rpc and path.endswith("/rpc/health_check"):
            return httpx.Response(404, json={"code": "PGRST202", "details": "", "hint": None, "message":
                                  "Could not find the function public.health_check without parameters "
                                  "in the schema cache"})
        if path == "/storage/v1/bucket":
            return httpx.Response(200, json=[_bucket(b) for b in models.BUCKETS if b not in buckets])
        return base(request)
    return handler


def invalid_key(request: httpx.Request) -> httpx.Response:
    return httpx.Response(401, json={"message": "Invalid API key",
                                     "hint": "Double check your Supabase `anon` or `service_role` API key."})


def rls_blocked(request: httpx.Request) -> httpx.Response:
    if request.method == "POST" and request.url.path.endswith("/users_profile"):
        return httpx.Response(401, json={"code": "42501", "details": None, "hint": None, "message":
                              'new row violates row-level security policy for table "users_profile"'})
    return healthy(request)


def unreachable(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("[Errno -2] Name or service not known")


def _jwt(claims: dict) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")  # noqa: E731
    return f"{enc({'alg': 'HS256', 'typ': 'JWT'})}.{enc(claims)}.signature"


@pytest.fixture
def project(monkeypatch):
    """Install a real SDK client whose HTTP goes to ``handler``; returns a setter."""
    def use(handler: Callable, key: str = "sb_secret_abc123", url: str = URL) -> None:
        monkeypatch.setenv("SUPABASE_URL", url)
        monkeypatch.setenv("SUPABASE_KEY", key)
        sc.set_client_override(sc.create_supabase_client(URL, "sb_secret_abc123",
                                                         transport=httpx.MockTransport(handler)))

    yield use
    sc.set_client_override(None)


def _status(report: dx.Report, group: str, name: str) -> str:
    return next(c.status for c in report.checks if c.group == group and c.name == name)


# ---------------------------------------------------------------------------
# Full runs
# ---------------------------------------------------------------------------

def test_healthy_project_passes_everything(project) -> None:
    project(healthy)
    report = dx.run_all(include_openai=False)
    assert report.ok, report.as_text()
    assert {c.status for c in report.checks} == {dx.PASS}
    assert {c.name for c in report.group("Tables")} == set(models.TABLES)
    assert {c.name for c in report.group("Storage")} == set(models.BUCKETS)
    assert "SELECT 1 returned 1" in report.as_text()


def test_schema_not_run_names_every_missing_table(project) -> None:
    project(without(tables=set(models.TABLES), rpc=False))
    report = dx.run_all(include_openai=False)
    assert not report.ok
    assert _status(report, "Supabase", "Connection test (SELECT 1)") == dx.WARN
    missing = [c.name for c in report.group("Tables") if c.status == dx.FAIL]
    assert missing == list(models.TABLES)
    assert "Missing: table public.uploaded_datasets does not exist." in report.as_text()
    assert "schema.sql" in report.failures()[-1].fix


def test_old_schema_reports_only_the_new_table(project) -> None:
    project(without(tables={"uploaded_datasets"}, buckets={"workspace"}))
    report = dx.run_all(include_openai=False)
    assert [c.name for c in report.failures()] == ["uploaded_datasets", "workspace"]


def test_invalid_key(project) -> None:
    project(invalid_key)
    report = dx.run_all(include_openai=False)
    conn = next(c for c in report.checks if c.name == "Connection test (SELECT 1)")
    assert conn.status == dx.FAIL and "rejected SUPABASE_KEY" in conn.detail
    assert all(c.status == dx.SKIP for c in report.group("Tables"))


def test_rls_blocks_the_anon_key(project) -> None:
    project(rls_blocked)
    check = next(c for c in dx.run_all(include_openai=False).checks if c.name == "Write permission (RLS)")
    assert check.status == dx.FAIL and "publishable or anon key" in check.detail


def test_unreachable_url(project) -> None:
    project(unreachable)
    conn = next(c for c in dx.run_all(include_openai=False).checks if c.name == "Connection test (SELECT 1)")
    assert conn.status == dx.FAIL and "ConnectError" in conn.detail and "paused" in conn.detail


def test_missing_credentials(monkeypatch) -> None:
    sc.set_client_override(None)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    report = dx.run_all(include_openai=False)
    assert report.checks[0].status == dx.FAIL and dx.CREDENTIALS_MISSING in report.checks[0].detail
    assert all(c.status == dx.SKIP for c in report.checks[1:])


# ---------------------------------------------------------------------------
# Credential validation (no network)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("url, key, fragment", [
    (URL, "sb_publishable_abc", "publishable key"),
    (URL, _jwt({"role": "anon", "ref": "abcdefghijklmnop"}), "anon key"),
    (URL, _jwt({"role": "service_role", "ref": "zzzzzzzzzzzzzzzz"}), "different Supabase project"),
    (URL + "/rest/v1", "sb_secret_x", "must not include a path"),
    ("http://abc.supabase.co", "sb_secret_x", "https://"),
    (URL, "", "SUPABASE_KEY is missing"),
    ("https://your-project.supabase.co", "sb_secret_x", "placeholder"),
])
def test_credential_problems(monkeypatch, url: str, key: str, fragment: str) -> None:
    monkeypatch.setenv("SUPABASE_URL", url)
    monkeypatch.setenv("SUPABASE_KEY", key)
    assert fragment in " ".join(sc.credential_status()["problems"])


@pytest.mark.parametrize("key, kind", [
    ("sb_secret_abc", "secret"), ("sb_publishable_abc", "publishable"),
    (_jwt({"role": "service_role"}), "service_role"), (_jwt({"role": "anon"}), "anon"), ("xyz", "unknown")])
def test_key_type(key: str, kind: str) -> None:
    assert sc.key_type(key) == kind


def test_good_credentials_have_no_problems(monkeypatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", URL + "/")
    monkeypatch.setenv("SUPABASE_KEY", _jwt({"role": "service_role", "ref": "abcdefghijklmnop"}))
    status = sc.credential_status()
    assert status["problems"] == [] and status["key_type"] == "service_role"
    assert status["url_host"] == "abcdefghijklmnop.supabase.co"


# ---------------------------------------------------------------------------
# Error reporting from models
# ---------------------------------------------------------------------------

def test_database_error_names_operation_type_and_missing_table(project) -> None:
    project(without(tables={"progress"}))
    with pytest.raises(models.DatabaseError) as err:
        models.get_progress("MLA-2026-0001")
    exc = err.value
    assert exc.operation == "get_progress()"
    assert exc.info.exc_type == "APIError" and exc.info.code == "PGRST205"
    assert exc.info.missing == "progress" and exc.info.category == "missing_table"
    assert "get_progress() failed" in str(exc) and "'progress'" in str(exc)


def test_missing_feature_table_degrades_instead_of_failing(project) -> None:
    project(without(tables={"uploaded_datasets"}))
    assert models.get_uploads("MLA-2026-0001") == []          # Home and My Progress keep working
    assert not models.table_available("uploaded_datasets")    # ...and the feature is switched off
    with pytest.raises(models.DatabaseError) as err:
        models.save_upload("MLA-2026-0001", "a.csv", "csv", {"rows": 1, "columns": 1})
    assert err.value.operation == "save_upload()" and err.value.info.missing == "uploaded_datasets"
    assert "Dataset Workspace is not set up yet" in str(err.value)
    with pytest.raises(models.DatabaseError):
        models.set_upload_stage("MLA-2026-0001", 1, 2)


def test_database_error_for_invalid_key(project) -> None:
    project(invalid_key)
    with pytest.raises(models.DatabaseError) as err:
        models.get_profile("MLA-2026-0001")
    info = err.value.info
    assert info.category == "auth" and info.status == "401" and info.reason == "Unauthorized"
    assert info.summary() == "APIError [HTTP 401 Unauthorized]: Invalid API key"


def test_forbidden_shows_status_and_reason(project) -> None:
    project(lambda r: httpx.Response(403, json={"message": "permission denied for schema public",
                                                "code": "42501"}))
    with pytest.raises(models.DatabaseError) as err:
        models.get_progress("MLA-2026-0001")
    assert err.value.info.summary() == ("APIError [42501 HTTP 403 Forbidden]: "
                                        "permission denied for schema public")
    assert err.value.info.category == "permission"


def test_storage_bucket_not_found_is_described() -> None:
    from storage3.exceptions import StorageApiError

    info = describe(StorageApiError("Bucket not found", "Bucket not found", 404))
    assert info.category == "missing_bucket" and "schema.sql" in info.fix


def test_summary_format() -> None:
    from postgrest.exceptions import APIError

    info = describe(APIError({"code": "PGRST205", "message": "Could not find the table 'public.progress' "
                              "in the schema cache"}))
    assert info.summary().startswith("APIError [PGRST205]: Could not find the table")
    assert info.missing == "progress"


# ---------------------------------------------------------------------------
# OpenAI and debug mode
# ---------------------------------------------------------------------------

def test_openai_check(monkeypatch) -> None:
    from services import openai_client

    monkeypatch.setattr(openai_client, "get_api_key", lambda: None)
    assert dx.check_openai().status == dx.FAIL
    fake = SimpleNamespace(with_options=lambda **_: SimpleNamespace(
        models=SimpleNamespace(retrieve=lambda m: {"id": m})))
    monkeypatch.setattr(openai_client, "get_api_key", lambda: "sk-test")
    monkeypatch.setattr(openai_client, "get_client", lambda: fake)
    assert dx.check_openai().status == dx.PASS

    class Unauthorized(Exception):
        status_code = 401

    def boom(_):
        raise Unauthorized("Incorrect API key provided")

    fake_bad = SimpleNamespace(with_options=lambda **_: SimpleNamespace(models=SimpleNamespace(retrieve=boom)))
    monkeypatch.setattr(openai_client, "get_client", lambda: fake_bad)
    check = dx.check_openai()
    assert check.status == dx.FAIL and "HTTP 401" in check.detail and "invalid" in check.fix


@pytest.mark.parametrize("value, expected", [("true", True), ("1", True), ("TRUE", True),
                                             ("false", False), ("", False)])
def test_debug_mode(monkeypatch, value: str, expected: bool) -> None:
    from components import errors

    monkeypatch.setenv("DEBUG_MODE", value)
    assert errors.debug_mode() is expected


def test_report_text_contains_no_secrets(project) -> None:
    project(healthy, key="sb_secret_TOPSECRETVALUE")
    text = dx.run_all(include_openai=False).as_text()
    assert "TOPSECRETVALUE" not in text and "abcdefghijklmnop.supabase.co" in text

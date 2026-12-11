"""Schema Consistency Check (schema.sql vs code) and the startup schema guard."""

from __future__ import annotations

import re

import httpx
import pytest

from database import models
from database import schema_consistency as scc
from database import supabase_client as sc

SQL = scc.SCHEMA.read_text(encoding="utf-8")


def _drop_table(sql: str, table: str) -> str:
    return re.sub(rf"create table if not exists public\.{table} \(.*?\n\);", "", sql, flags=re.DOTALL)


# ---------------------------------------------------------------------------
# Static consistency: schema.sql vs models.py / diagnostics.py / memory_client.py
# ---------------------------------------------------------------------------

def test_repository_schema_and_code_are_consistent() -> None:
    assert scc.check() == [], scc.report()


def test_schema_parser_reads_exact_columns() -> None:
    schema = scc.parse_schema(SQL)
    assert set(schema.tables) == set(models.TABLES) | set(models.INFRA_TABLES)
    assert schema.tables["progress"] == {"id", "student_id", "path", "lesson", "status", "score",
                                         "reflection", "updated_at"}
    assert schema.tables["generated_datasets"] == {"id", "student_id", "domain", "difficulty", "rows",
                                                   "dataset_name", "storage_path", "created_at"}
    assert schema.functions == {"allocate_student_id", "health_check"}
    assert schema.buckets == set(models.BUCKETS)


def test_code_scanner_finds_tables_and_columns() -> None:
    core = scc.scan_code(scc.ROOT / "database" / "models.py")
    workspace = scc.scan_code(scc.ROOT / "database" / "workspace_store.py")
    assert set(core.tables) == {"users_profile", "progress", "notebook_reviews", "generated_datasets"}
    assert set(workspace.tables) == {"uploaded_datasets", "decision_journal", "portfolio_projects"}
    usage = scc.CodeUsage(columns={**core.columns, **workspace.columns})
    assert ("progress", "reflection") in usage.columns          # row["reflection"] = ...
    assert ("uploaded_datasets", "journey_stage") in usage.columns   # via the UPLOADS_TABLE constant


def test_detects_a_table_missing_from_schema() -> None:
    problems = scc.check(_drop_table(SQL, "uploaded_datasets"))
    assert any("'uploaded_datasets' is in models.TABLES but not created" in p for p in problems)
    assert any("Code uses table 'uploaded_datasets'" in p for p in problems)


def test_detects_a_renamed_column() -> None:
    problems = scc.check(SQL.replace("journey_stage integer", "journey_step integer"))
    assert any("column 'uploaded_datasets.journey_stage'" in p for p in problems)


def test_detects_a_table_not_registered_in_models() -> None:
    extra = SQL + "\ncreate table if not exists public.lesson_quizzes (\n    id bigint primary key\n);\n"
    assert any("'lesson_quizzes' is created in schema.sql but missing from models.TABLES" in p
               for p in scc.check(extra))


def test_detects_missing_function_and_bucket() -> None:
    sql = re.sub(r"create or replace function public\.health_check\(\).*?\$\$;", "", SQL, flags=re.DOTALL)
    sql = sql.replace("('workspace', 'workspace', false)", "('other', 'other', false)")
    problems = scc.check(sql)
    assert any("calls function 'health_check'" in p for p in problems)
    assert any("Bucket 'workspace' is in models.BUCKETS but not created" in p for p in problems)
    assert any("Bucket 'other' is created in schema.sql" in p for p in problems)


def test_cli_exit_codes(capsys) -> None:
    assert scc.main() == 0
    assert "OK: schema.sql and the code agree" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Startup schema guard (live database)
# ---------------------------------------------------------------------------

def _project(monkeypatch, missing: set[str]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        if name in missing:
            return httpx.Response(404, json={"code": "PGRST205", "details": None, "hint": None, "message":
                                  f"Could not find the table 'public.{name}' in the schema cache"})
        return httpx.Response(200, json=[])

    monkeypatch.setenv("SUPABASE_URL", "https://abcdefghijklmnop.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "sb_secret_abc")
    sc.set_client_override(sc.create_supabase_client("https://abcdefghijklmnop.supabase.co",
                                                     "sb_secret_abc", transport=httpx.MockTransport(handler)))


@pytest.fixture
def guard():
    from components import schema_guard

    schema_guard.clear_cache()
    yield schema_guard
    schema_guard.clear_cache()
    sc.set_client_override(None)


def test_guard_passes_a_complete_schema(monkeypatch, guard) -> None:
    _project(monkeypatch, set())
    assert guard.check() == {"required_missing": [], "feature_missing": [], "error": None}
    assert models.table_available("uploaded_datasets")


def test_guard_reports_missing_required_tables(monkeypatch, guard) -> None:
    _project(monkeypatch, {"progress", "generated_datasets"})
    result = guard.check()
    assert result["required_missing"] == ["progress", "generated_datasets"]


def test_guard_disables_only_the_feature_when_its_table_is_missing(monkeypatch, guard) -> None:
    _project(monkeypatch, {"uploaded_datasets"})
    result = guard.check()
    assert result["required_missing"] == [] and result["feature_missing"] == ["uploaded_datasets"]
    assert not models.table_available("uploaded_datasets")
    assert models.get_uploads("MLA-2026-0001") == []


def test_guard_skips_demo_mode(monkeypatch, guard) -> None:
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    sc.set_client_override(None)
    assert guard.check()["required_missing"] == []


def test_guard_reports_connection_errors_without_blocking(monkeypatch, guard) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://abcdefghijklmnop.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "sb_secret_abc")
    sc.set_client_override(sc.create_supabase_client(
        "https://abcdefghijklmnop.supabase.co", "sb_secret_abc",
        transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"message": "Invalid API key"}))))
    result = guard.check()
    assert result["required_missing"] == [] and "Invalid API key" in result["error"]


def test_guard_disables_only_the_journal_when_its_table_is_missing(monkeypatch, guard) -> None:
    _project(monkeypatch, {"decision_journal"})
    result = guard.check()
    assert result["required_missing"] == [] and result["feature_missing"] == ["decision_journal"]
    assert models.table_available("uploaded_datasets") and not models.table_available("decision_journal")


def test_detects_timestamp_columns_the_demo_store_does_not_fill(monkeypatch) -> None:
    from database import memory_client

    monkeypatch.setattr(memory_client, "UPDATED_AT_TABLES", ("users_profile", "progress"))
    problems = scc.check()
    assert any("'uploaded_datasets' has updated_at in schema.sql but memory_client.py does not fill it" in p
               for p in problems)


def test_demo_store_fills_timestamps_like_postgres(memory_db) -> None:
    sid = models.create_profile("Amina Otieno", "Become an ML Engineer")["student_id"]
    upload = models.save_upload(sid, "a.csv", "csv", {"rows": 1, "columns": 1})
    decision = models.add_decision(sid, upload["id"], "model", "", "Random Forest", "a strong first model")
    for row in (upload, decision):
        assert row["created_at"] and row["updated_at"]

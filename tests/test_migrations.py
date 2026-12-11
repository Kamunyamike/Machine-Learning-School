"""Database migrations: rules, generated schema.sql, pending detection, and (optionally) real Postgres.

The real-Postgres test runs when MLM_TEST_PSQL holds psql connection options,
e.g. MLM_TEST_PSQL="-h /tmp/pg -p 5433 -U postgres". It creates throwaway
databases, so never point it at a production server.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from database import migrator

GOOD = """begin;
create table if not exists public.thing (id int);
insert into public.schema_migrations (version, name) values ({v}, '{n}')
on conflict (version) do nothing;
commit;
"""


def _write(directory: Path, name: str, sql: str) -> None:
    (directory / name).write_text(sql, encoding="utf-8")


def test_repository_migrations_follow_the_rules() -> None:
    assert migrator.lint() == []
    assert [m.version for m in migrator.discover()] == list(range(1, migrator.latest_version() + 1))
    assert migrator.latest_version() >= 4


def test_schema_sql_is_generated_from_migrations() -> None:
    assert migrator.schema_is_current(), "run: python -m database.migrator build"
    schema = migrator.SCHEMA_FILE.read_text(encoding="utf-8")
    assert "GENERATED FILE, do not edit" in schema
    for m in migrator.discover():
        assert f"-- >>> {m.path.name}" in schema


def test_lint_catches_rule_violations(tmp_path: Path) -> None:
    _write(tmp_path, "migration_001_ok.sql", GOOD.format(v=1, n="ok"))
    _write(tmp_path, "migration_003_gap.sql", GOOD.format(v=3, n="gap"))
    _write(tmp_path, "add_column.sql", GOOD.format(v=9, n="x"))
    _write(tmp_path, "migration_004_destructive.sql",
           "begin;\ndrop table public.progress;\ninsert into public.schema_migrations (version, name) "
           "values (4, 'destructive') on conflict (version) do nothing;\ncommit;\n")
    _write(tmp_path, "migration_005_unrecorded.sql", "begin;\ncreate table public.t (id int);\ncommit;\n")
    problems = "\n".join(migrator.lint(tmp_path))
    assert "add_column.sql: name must be" in problems
    assert "contiguous" in problems
    assert "'drop table' would remove learner data" in problems
    assert "migration_005_unrecorded.sql: must record itself" in problems
    assert "use 'create table if not exists'" in problems


def test_comments_do_not_trigger_the_data_rule(tmp_path: Path) -> None:
    _write(tmp_path, "migration_001_ok.sql", "-- never drop table here\n" + GOOD.format(v=1, n="ok"))
    assert migrator.lint(tmp_path) == []


def test_pending() -> None:
    latest = migrator.latest_version()
    assert [m.version for m in migrator.pending(None)] == list(range(1, latest + 1))
    assert [m.version for m in migrator.pending([1, 2])] == list(range(3, latest + 1))
    assert migrator.pending(range(1, latest + 1)) == []
    sql = migrator.pending_sql([1, 2, 3])
    assert "migration_004_portfolio_projects.sql" in sql and "migration_003" not in sql
    assert "Nothing to do" in migrator.pending_sql(range(1, latest + 1))


def test_applied_versions_reads_the_tracking_table(memory_db) -> None:
    memory_db.table("schema_migrations").insert({"version": 2, "name": "b"}).execute()
    memory_db.table("schema_migrations").insert({"version": 1, "name": "a"}).execute()
    assert migrator.applied_versions(memory_db) == [1, 2]


def test_cli(capsys) -> None:
    assert migrator.main(["check"]) == 0
    assert "schema.sql is current" in capsys.readouterr().out
    assert migrator.main(["pending", "--applied", "1,2,3"]) == 0
    assert "portfolio_projects" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Optional: real Postgres
# ---------------------------------------------------------------------------

PSQL_OPTS = os.environ.get("MLM_TEST_PSQL")
STORAGE_STUB = ("create schema if not exists storage;\n"
                "create table if not exists storage.buckets (id text primary key, name text, public boolean);\n")


def _psql(db: str, sql: str) -> str:
    cmd = ["psql", *shlex.split(PSQL_OPTS or ""), "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-At", "-c", sql]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def _psql_file(db: str, path: Path) -> None:
    cmd = ["psql", *shlex.split(PSQL_OPTS or ""), "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-f", str(path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


@pytest.mark.skipif(not PSQL_OPTS or not shutil.which("psql"), reason="set MLM_TEST_PSQL to run")
def test_upgrade_preserves_learner_data_on_postgres(tmp_path: Path) -> None:
    db = f"mlm_test_{uuid.uuid4().hex[:8]}"
    _psql("postgres", f"create database {db}")
    try:
        _psql(db, STORAGE_STUB)
        # An "existing project": only the first two migrations, with learner data.
        for m in migrator.discover()[:2]:
            _psql_file(db, m.path)
        _psql(db, "insert into public.users_profile (student_name, goal) values ('Amina Otieno', 'ML')")
        _psql(db, "insert into public.uploaded_datasets (student_id, filename, file_format, rows, columns, "
                  "profile, journey_stage) select student_id, 'wash.csv', 'csv', 10, 3, '{}', 5 "
                  "from public.users_profile")
        before = _psql(db, "select student_id || ':' || journey_stage from public.uploaded_datasets")
        for _ in range(2):  # apply everything, twice: idempotent
            for m in migrator.discover():
                _psql_file(db, m.path)
        assert _psql(db, "select student_id || ':' || journey_stage from public.uploaded_datasets") == before
        versions = _psql(db, "select string_agg(version::text, ',' order by version) from public.schema_migrations")
        assert versions == ",".join(str(m.version) for m in migrator.discover())
        assert _psql(db, "insert into public.users_profile (student_name, goal) values ('B. K.', 'x') "
                         "returning student_id").endswith("0002")
        schema_db = f"{db}_fresh"
        _psql("postgres", f"create database {schema_db}")
        try:
            _psql(schema_db, STORAGE_STUB)
            _psql_file(schema_db, migrator.SCHEMA_FILE)
            _psql_file(schema_db, migrator.SCHEMA_FILE)
            assert _psql(schema_db, "select count(*) from public.schema_migrations") == str(migrator.latest_version())
        finally:
            _psql("postgres", f"drop database {schema_db}")
    finally:
        _psql("postgres", f"drop database {db}")


@pytest.mark.skipif(not PSQL_OPTS or not shutil.which("psql"), reason="set MLM_TEST_PSQL to run")
def test_every_release_upgrades_to_the_latest_with_its_data(tmp_path: Path) -> None:
    """From each earlier release (1..N-1 applied, with learner data), the pending migrations upgrade cleanly."""
    seed = {
        1: "insert into public.users_profile (student_name, goal) values ('Amina Otieno', 'ML')",
        2: ("insert into public.uploaded_datasets (student_id, filename, file_format, rows, columns, profile) "
            "select student_id, 'wash.csv', 'csv', 10, 3, '{}' from public.users_profile limit 1"),
        3: ("insert into public.decision_journal (student_id, upload_id, decision_type, choice, reason) "
            "select student_id, id, 'model', 'Random Forest', 'non-linear' from public.uploaded_datasets limit 1"),
        4: ("insert into public.portfolio_projects (student_id, upload_id, title) "
            "select student_id, id, 'My project' from public.uploaded_datasets limit 1"),
        6: ("insert into public.project_events (student_id, project_key, event) "
            "select student_id, student_id || ':wash.csv:10x3', 'dataset_uploaded' from public.users_profile limit 1"),
        5: ("insert into public.stage_predictions (student_id, upload_id, stage, challenge, predicted_choice) "
            "select student_id, id, 'cleaning', 'duplicates', 'Drop exact duplicates' from public.uploaded_datasets limit 1"),
    }
    migrations = migrator.discover()
    for release in range(1, len(migrations)):
        db = f"mlm_rel{release}_{uuid.uuid4().hex[:6]}"
        _psql("postgres", f"create database {db}")
        try:
            _psql(db, STORAGE_STUB)
            for m in migrations[:release]:
                _psql_file(db, m.path)
                if m.version in seed:
                    _psql(db, seed[m.version])
            snapshot = _psql(db, "select count(*) || ':' || min(student_id) from public.users_profile")
            applied = {int(v) for v in _psql(db, "select string_agg(version::text, ',') from public.schema_migrations").split(",")}
            for m in migrator.pending(applied):
                _psql_file(db, m.path)
            assert _psql(db, "select count(*) || ':' || min(student_id) from public.users_profile") == snapshot
            assert _psql(db, "select count(*) from public.schema_migrations") == str(len(migrations))
            if release >= 4:  # the new column has its default on rows that existed before
                assert _psql(db, "select self_assessment::text from public.portfolio_projects") == "{}"
                assert _psql(db, "select title from public.portfolio_projects") == "My project"
            if release >= 3:
                assert _psql(db, "select choice from public.decision_journal") == "Random Forest"
        finally:
            _psql("postgres", f"drop database {db}")


@pytest.mark.skipif(not PSQL_OPTS or not shutil.which("psql"), reason="set MLM_TEST_PSQL to run")
def test_predictions_cascade_with_their_dataset() -> None:
    db = f"mlm_cascade_{uuid.uuid4().hex[:6]}"
    _psql("postgres", f"create database {db}")
    try:
        _psql(db, STORAGE_STUB)
        _psql_file(db, migrator.SCHEMA_FILE)
        _psql(db, "insert into public.users_profile (student_name, goal) values ('Amina Otieno', 'ML')")
        _psql(db, "insert into public.uploaded_datasets (student_id, filename, file_format, rows, columns, profile) "
                  "select student_id, 'a.csv', 'csv', 1, 1, '{}' from public.users_profile")
        _psql(db, "insert into public.stage_predictions (student_id, upload_id, stage, challenge) "
                  "select student_id, id, 'eda', 'eda_groups' from public.uploaded_datasets")
        _psql(db, "delete from public.uploaded_datasets")
        assert _psql(db, "select count(*) from public.stage_predictions") == "0"
    finally:
        _psql("postgres", f"drop database {db}")

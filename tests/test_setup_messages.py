"""Every setup message guides administrators through migrations, never schema recreation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from components import schema_guard
from database import core, migrator, models
from database.errors import describe

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = "Apply pending migration(s) in System Diagnostics."
APP_CODE = [p for d in ("app.py", "components", "pages", "services", "database")
            for p in ([ROOT / d] if d.endswith(".py") else (ROOT / d).glob("*.py"))
            if p.name not in ("migrator.py", "schema_consistency.py")]
OLD_ADVICE = re.compile(r"(re-?run|paste|run)[^\n]{0,60}schema\.sql", re.IGNORECASE)


def test_every_table_function_and_bucket_has_a_creating_migration() -> None:
    for table in models.TABLES + models.INFRA_TABLES:
        assert migrator.created_by("table", table), table
    for fn in ("allocate_student_id", "health_check"):
        assert migrator.created_by("function", fn), fn
    for bucket in models.BUCKETS:
        assert migrator.created_by("bucket", bucket), bucket
    assert migrator.created_by("column", "portfolio_projects.self_assessment").version == 5


@pytest.mark.parametrize("table", list(models.FEATURE_TABLES))
def test_feature_table_messages_name_their_migration(table) -> None:
    label = migrator.created_by("table", table).label
    err = core._feature_missing_error("op()", table)
    assert WORKFLOW in str(err) and label in str(err) and "schema.sql" not in str(err)
    assert err.info.fix.startswith(WORKFLOW) and label in err.info.fix
    assert table in schema_guard.FEATURE_EFFECTS


def test_missing_table_and_function_errors_name_their_migration() -> None:
    from postgrest.exceptions import APIError

    info = describe(APIError({"code": "PGRST205", "message": "Could not find the table 'public.stage_predictions' "
                                                             "in the schema cache", "details": None, "hint": None}))
    assert info.category == "missing_table" and info.fix.startswith(WORKFLOW) and "005 project_coach" in info.fix
    info = describe(APIError({"code": "PGRST202", "message": "Could not find the function public.health_check "
                                                             "without parameters", "details": "", "hint": None}))
    assert info.category == "missing_function" and "002 dataset_workspace" in info.fix


def test_no_message_tells_administrators_to_rerun_schema_sql() -> None:
    offenders = [f"{p.relative_to(ROOT)}:{i}" for p in APP_CODE
                 for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if OLD_ADVICE.search(line)]
    assert offenders == []


def test_feature_notice_text(monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(schema_guard.st, "warning", lambda text: shown.append(text))
    schema_guard.feature_notice("stage_predictions")
    assert "Project Coach is not set up yet" in shown[0] and "migration 005 project_coach" in shown[0]
    assert WORKFLOW in shown[0] and "Predictions cannot be saved" in shown[0] and "schema.sql" not in shown[0]

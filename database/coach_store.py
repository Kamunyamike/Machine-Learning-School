"""Project Coach data: stage predictions and the learner's rubric self-assessment.

stage_predictions (migration 005) holds what the learner predicted at each stage of
the Dataset Workspace before seeing the mentor's recommendation, with the mentor's
choice and the actual result. It is a feature table: when it is missing, reads
return [] and writes raise a clear DatabaseError. Re-exported by database/models.py.
"""

from __future__ import annotations

from typing import Any

from database.core import (PORTFOLIO_TABLE, PREDICTIONS_TABLE, _db_call, _feature_missing_error, _now,
                           _unavailable_tables, describe, log, table_available)
from database.supabase_client import get_client

PREDICTION_FIELDS = ("stage", "challenge", "subject", "predicted_choice", "expectation", "reason",
                     "mentor_choice", "actual", "matched", "details")
RUBRIC_LEVELS = ("Beginning", "Developing", "Proficient", "Strong")


@_db_call
def add_prediction(student_id: str, upload_id: int, fields: dict[str, Any]) -> dict[str, Any]:
    """Store one prediction with the mentor's choice and the result it was compared with."""
    unknown = set(fields) - set(PREDICTION_FIELDS)
    if unknown:
        raise ValueError(f"Unknown prediction fields: {sorted(unknown)}")
    if not fields.get("stage") or not fields.get("challenge"):
        raise ValueError("A prediction needs a stage and a challenge.")
    if not table_available(PREDICTIONS_TABLE):
        raise _feature_missing_error("add_prediction()", PREDICTIONS_TABLE)
    row = {"student_id": student_id, "upload_id": int(upload_id),
           **{k: ("" if v is None and k not in ("matched", "details") else v) for k, v in fields.items()}}
    for text_field in ("subject", "predicted_choice", "expectation", "reason", "mentor_choice", "actual"):
        row[text_field] = str(row.get(text_field) or "").strip()
    row["details"] = row.get("details") or {}
    return get_client().table(PREDICTIONS_TABLE).insert(row).execute().data[0]


@_db_call
def get_predictions(student_id: str, upload_id: int | None = None) -> list[dict[str, Any]]:
    """A learner's predictions, oldest first (one upload, or all). [] if the table is missing."""
    if not table_available(PREDICTIONS_TABLE):
        return []
    query = get_client().table(PREDICTIONS_TABLE).select("*").eq("student_id", student_id)
    if upload_id is not None:
        query = query.eq("upload_id", int(upload_id))
    try:
        return query.order("created_at").execute().data
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == PREDICTIONS_TABLE:
            log.warning("Table %s is missing; the Project Coach is disabled until migration 005 is applied.",
                        PREDICTIONS_TABLE)
            _unavailable_tables.add(PREDICTIONS_TABLE)
            return []
        raise


@_db_call
def set_prediction_result(student_id: str, prediction_id: int, actual: str, matched: bool | None,
                          details: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Fill in the actual result of a prediction checked later (the evaluation stage)."""
    if not table_available(PREDICTIONS_TABLE):
        raise _feature_missing_error("set_prediction_result()", PREDICTIONS_TABLE)
    update: dict[str, Any] = {"actual": str(actual).strip(), "matched": matched, "updated_at": _now()}
    if details is not None:
        update["details"] = details
    res = (get_client().table(PREDICTIONS_TABLE).update(update)
           .eq("id", prediction_id).eq("student_id", student_id).execute())
    return res.data[0] if res.data else None


@_db_call
def save_self_assessment(student_id: str, upload_id: int, ratings: dict[str, str]) -> dict[str, Any]:
    """Save the learner's rubric self-assessment ({category key: level}) on their portfolio project."""
    bad = {k: v for k, v in ratings.items() if v not in RUBRIC_LEVELS}
    if bad:
        raise ValueError(f"Unknown rubric levels: {bad}")
    if not table_available(PORTFOLIO_TABLE):
        raise _feature_missing_error("save_self_assessment()", PORTFOLIO_TABLE)
    row = {"student_id": student_id, "upload_id": int(upload_id), "self_assessment": dict(ratings),
           "updated_at": _now()}
    return get_client().table(PORTFOLIO_TABLE).upsert(row, on_conflict="upload_id").execute().data[0]

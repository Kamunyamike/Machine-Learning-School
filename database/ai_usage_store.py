"""AI usage rows (migration 007): what each external AI call cost, for MONTHLY_AI_BUDGET.

Best-effort by design: recording never raises into a learner's request, and reads
return 0 when the table is missing (the cost tracker then counts in memory only).
Re-exported by database/models.py.
"""

from __future__ import annotations

from typing import Any

from database.core import AI_USAGE_TABLE, _unavailable_tables, describe, log, table_available
from database.supabase_client import get_client

PAGE = 1000
FIELDS = ("provider", "model", "operation", "prompt_tokens", "completion_tokens", "estimated_cost",
          "latency_ms", "ok", "error_category")


def record_usage(row: dict[str, Any]) -> bool:
    """Store one usage row; returns False (and logs) instead of raising."""
    if not table_available(AI_USAGE_TABLE):
        return False
    try:
        get_client().table(AI_USAGE_TABLE).insert({k: row[k] for k in FIELDS if k in row}).execute()
        return True
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == AI_USAGE_TABLE:
            _unavailable_tables.add(AI_USAGE_TABLE)
        log.warning("Could not record AI usage: %s", info.summary())
        return False


def spend_since(since_iso: str) -> float | None:
    """Total estimated cost from ``since_iso`` on; None when it cannot be read."""
    if not table_available(AI_USAGE_TABLE):
        return None
    total, start = 0.0, 0
    try:
        while True:
            page = (get_client().table(AI_USAGE_TABLE).select("estimated_cost,created_at").order("id")
                    .range(start, start + PAGE - 1).execute().data or [])
            total += sum(float(r.get("estimated_cost") or 0) for r in page if (r.get("created_at") or "") >= since_iso)
            if len(page) < PAGE:
                return total
            start += PAGE
    except Exception as exc:
        info = describe(exc)
        if info.category == "missing_table" and info.missing == AI_USAGE_TABLE:
            _unavailable_tables.add(AI_USAGE_TABLE)
        log.warning("Could not read AI usage: %s", info.summary())
        return None

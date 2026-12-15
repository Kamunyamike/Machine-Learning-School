"""Cost protection: estimate what external AI calls cost and enforce MONTHLY_AI_BUDGET.

Settings (st.secrets or environment):

* MONTHLY_AI_BUDGET         monthly limit in US dollars; empty means no limit
* AI_COST_PER_1K_TOKENS     estimated price per 1,000 tokens (default 0.002 USD); providers bill
                            differently, so set it for your model, or per provider with
                            OPENAI_COST_PER_1K_TOKENS, OPENROUTER_COST_PER_1K_TOKENS,
                            GEMINI_COST_PER_1K_TOKENS or LOCAL_COST_PER_1K_TOKENS; local models and
                            free channels (free_channels.py) default to 0, e.g. GROQ_COST_PER_1K_TOKENS

At 80% of the budget administrators see a warning (diagnostics and the AI Configuration
section, plus the server log). At 100% the gateway switches to OFFLINE_ONLY until the next
month or a higher budget; learners are never interrupted, they get the Offline Mentor.

Spend is the sum of ai_usage rows this month (migration 007), plus calls made since the last
read; without the table it is counted in memory (reset on restart).
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from services.ai_gateway.free_channels import CHANNEL_KEYS, OPENROUTER, is_free_openrouter_model
from services.runtime_config import read_setting

log = logging.getLogger("ml_mentor_ai.ai")
DEFAULT_COST_PER_1K = 0.002
WARN_AT, STOP_AT = 80.0, 100.0
CACHE_SECONDS = 60
OK, NO_BUDGET, WARNING, EXHAUSTED = "ok", "no_budget", "warning", "exhausted"


def _float(value: str) -> float | None:
    try:
        return float(value) if value not in ("", None) else None
    except ValueError:
        return None


def budget() -> float | None:
    """MONTHLY_AI_BUDGET in US dollars (None when unset or invalid)."""
    value = _float(read_setting("MONTHLY_AI_BUDGET"))
    return value if value is not None and value >= 0 else None


def rate(provider_key: str) -> float:
    """Estimated US dollars per 1,000 tokens for a provider."""
    specific = _float(read_setting(f"{provider_key.upper()}_COST_PER_1K_TOKENS"))
    if specific is not None:
        return specific
    if provider_key == "local" or provider_key in CHANNEL_KEYS:
        return 0.0
    general = _float(read_setting("AI_COST_PER_1K_TOKENS"))
    return general if general is not None else DEFAULT_COST_PER_1K


def estimate(provider_key: str, total_tokens: int, model: str = "") -> float:
    """Estimated cost of one call (0 for OpenRouter's free models)."""
    if provider_key == OPENROUTER and is_free_openrouter_model(model):
        return 0.0
    return round(total_tokens / 1000 * rate(provider_key), 6)


def month_start(now: datetime | None = None) -> datetime:
    """First instant of the current UTC month."""
    now = now or datetime.now(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


class CostTracker:
    """Monthly spend from ai_usage plus recent calls, with a short cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._month = month_start()
        self._memory_total = 0.0      # this month, this process
        self._recent = 0.0            # since the last database read
        self._db_total: float | None = None
        self._read_at = 0.0
        self._warned = False

    def _roll_month(self) -> None:
        current = month_start()
        if current != self._month:
            self._month, self._memory_total, self._recent, self._db_total, self._warned = current, 0.0, 0.0, None, False

    def record(self, provider_key: str, model: str, operation: str, prompt_tokens: int, completion_tokens: int,
               latency_ms: float, ok: bool, category: str = "") -> float:
        """Count one external call (best-effort database write); returns its estimated cost."""
        cost = estimate(provider_key, prompt_tokens + completion_tokens, model) if ok else 0.0
        with self._lock:
            self._roll_month()
            self._memory_total += cost
            self._recent += cost
        try:
            from database import models

            models.record_usage({"provider": provider_key, "model": model, "operation": operation,
                                 "prompt_tokens": int(prompt_tokens), "completion_tokens": int(completion_tokens),
                                 "estimated_cost": cost, "latency_ms": int(latency_ms), "ok": ok,
                                 "error_category": category})
        except Exception as exc:  # cost tracking must never interrupt a learner
            log.warning("AI usage not recorded: %s", exc)
        self._maybe_warn()
        return cost

    def spent(self) -> float:
        """Estimated spend this month (database total when available, else this process)."""
        with self._lock:
            self._roll_month()
            fresh = time.time() - self._read_at < CACHE_SECONDS
        if not fresh:
            try:
                from database import models

                total = models.spend_since(self._month.isoformat())
            except Exception:
                total = None
            with self._lock:
                self._db_total, self._recent, self._read_at = total, 0.0, time.time()
        with self._lock:
            if self._db_total is None:
                return round(self._memory_total, 6)
            return round(self._db_total + self._recent, 6)

    def status(self) -> dict[str, Any]:
        """Budget, spend, percentage and level (ok, no_budget, warning, exhausted)."""
        limit = budget()
        spent = self.spent()
        if limit is None:
            return {"level": NO_BUDGET, "budget": None, "spent": spent, "pct": None}
        pct = 100.0 if limit == 0 else round(100 * spent / limit, 1)
        level = EXHAUSTED if pct >= STOP_AT else (WARNING if pct >= WARN_AT else OK)
        return {"level": level, "budget": limit, "spent": spent, "pct": pct}

    def exhausted(self) -> bool:
        """True when the monthly budget is used up (external calls stop)."""
        return self.status()["level"] == EXHAUSTED

    def _maybe_warn(self) -> None:
        s = self.status()
        if s["level"] in (WARNING, EXHAUSTED) and not self._warned:
            self._warned = True
            log.warning("AI budget %s: %.4f of %.2f USD this month (%.1f%%). %s", s["level"], s["spent"],
                        s["budget"], s["pct"], "External AI is now off: OFFLINE_ONLY until next month or a "
                        "higher MONTHLY_AI_BUDGET." if s["level"] == EXHAUSTED else "")

    def reset(self) -> None:
        """Forget everything (tests)."""
        with self._lock:
            self._month, self._memory_total, self._recent = month_start(), 0.0, 0.0
            self._db_total, self._read_at, self._warned = None, 0.0, False


tracker = CostTracker()

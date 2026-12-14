"""Provider health: last success, average latency, failures, and cooldowns.

Shared by every session in the server process. After a failure a provider is
skipped for a cooldown that depends on the cause, so learners never wait on a
provider that is known to be down:

| Failure                                   | Cooldown                              |
|-------------------------------------------|---------------------------------------|
| quota exhausted, invalid key, no access, model not found | 30 minutes (needs an admin fix) |
| rate limited                              | the provider's retry-after, else 60 s |
| timeout, connection, server error         | 2 minutes                             |
| anything else                             | 2 minutes                             |

When every external provider fails in one request, the gateway runs in
OFFLINE_ONLY for DEGRADED_SECONDS, then tries again (automatic recovery).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

LONG_COOLDOWN = 30 * 60
SHORT_COOLDOWN = 120
RATE_COOLDOWN = 60
DEGRADED_SECONDS = 10 * 60
CONFIG_FAILURES = ("quota_exhausted", "auth", "permission", "model_not_found", "not_configured")
GREEN, YELLOW, RED, GREY = "green", "yellow", "red", "grey"


@dataclass
class ProviderStats:
    """What the monitor knows about one provider."""

    successes: int = 0
    failures: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=50))
    last_success: datetime | None = None
    last_failure: datetime | None = None
    last_error: str = ""
    last_category: str = ""
    cooldown_until: float = 0.0
    consecutive_failures: int = 0


class HealthMonitor:
    """Thread-safe provider health for the whole server process."""

    def __init__(self, clock: Any = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._stats: dict[str, ProviderStats] = {}
        self._degraded_until = 0.0
        self._degraded_reason = ""

    def _get(self, key: str) -> ProviderStats:
        return self._stats.setdefault(key, ProviderStats())

    def record_success(self, key: str, latency_ms: float) -> None:
        """A provider answered."""
        with self._lock:
            s = self._get(key)
            s.successes += 1
            s.consecutive_failures = 0
            s.latencies.append(latency_ms)
            s.last_success = datetime.now(timezone.utc)
            s.cooldown_until = 0.0

    def record_failure(self, key: str, latency_ms: float, category: str, summary: str,
                       retry_after_s: float | None = None) -> float:
        """A provider failed; returns the cooldown applied (seconds)."""
        if category in CONFIG_FAILURES:
            cooldown = LONG_COOLDOWN
        elif category == "rate_limited":
            cooldown = retry_after_s if retry_after_s else RATE_COOLDOWN
        else:
            cooldown = SHORT_COOLDOWN
        with self._lock:
            s = self._get(key)
            s.failures += 1
            s.consecutive_failures += 1
            s.latencies.append(latency_ms)
            s.last_failure = datetime.now(timezone.utc)
            s.last_error, s.last_category = summary, category
            s.cooldown_until = self._clock() + cooldown
        return cooldown

    def available(self, key: str) -> bool:
        """False while the provider is cooling down after a failure."""
        with self._lock:
            return self._get(key).cooldown_until <= self._clock()

    def cooldown_left(self, key: str) -> float:
        """Seconds until the provider is tried again (0 when available)."""
        with self._lock:
            return max(0.0, self._get(key).cooldown_until - self._clock())

    def set_degraded(self, reason: str, seconds: float = DEGRADED_SECONDS) -> None:
        """Every external provider failed: run offline for a while."""
        with self._lock:
            self._degraded_until = self._clock() + seconds
            self._degraded_reason = reason

    def degraded(self) -> tuple[bool, str, float]:
        """(is degraded, reason, seconds left)."""
        with self._lock:
            left = self._degraded_until - self._clock()
            return (left > 0, self._degraded_reason if left > 0 else "", max(0.0, left))

    def clear_degraded(self) -> None:
        """Leave the degraded state (an admin test succeeded, or the mode changed)."""
        with self._lock:
            self._degraded_until, self._degraded_reason = 0.0, ""

    def status(self, key: str, enabled: bool, in_use: bool) -> dict[str, Any]:
        """Health for the diagnostics table: state colour, last success, average latency, last error."""
        with self._lock:
            s = self._get(key)
            avg = round(sum(s.latencies) / len(s.latencies)) if s.latencies else None
            cooling = s.cooldown_until > self._clock()
            if not enabled:
                state = GREY
            elif cooling and s.last_category in CONFIG_FAILURES:
                state = RED
            elif cooling or s.consecutive_failures:
                state = YELLOW
            else:
                state = GREEN
            return {"state": state, "enabled": enabled, "in_use": in_use, "successes": s.successes,
                    "failures": s.failures, "last_success": s.last_success, "last_failure": s.last_failure,
                    "last_error": s.last_error, "last_category": s.last_category, "avg_latency_ms": avg,
                    "reachable": (None if not (s.successes or s.failures)
                                  else s.consecutive_failures == 0),
                    "cooldown_s": round(max(0.0, s.cooldown_until - self._clock()))}

    def reset(self) -> None:
        """Forget everything (tests)."""
        with self._lock:
            self._stats.clear()
            self._degraded_until, self._degraded_reason = 0.0, ""


monitor = HealthMonitor()

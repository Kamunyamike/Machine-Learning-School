"""The AI gateway: the only way the application talks to an AI provider.

    from services.ai_gateway import GenerateRequest, gateway
    response = gateway.generate(GenerateRequest(operation, messages, offline=lambda: local_answer()))
    for chunk in gateway.stream(request): ...

Callers never know which provider answered. The gateway:

1. works out the effective mode: the configured mode (provider_factory), forced to OFFLINE_ONLY
   when the monthly budget is used up or when every external provider just failed;
2. tries each provider of that mode in order, skipping those not configured or cooling down;
3. fails over on any provider error (quota, rate limit, service unavailable, timeout,
   connection, configuration), logging provider, model, latency and error type;
4. ends with the Offline Mentor, which always answers, so learners never see an API error.

If every external provider fails, it runs in OFFLINE_ONLY for a while and then tries
again (health_monitor.DEGRADED_SECONDS). Failover stops after AI_FAILOVER_SECONDS (default 30)
so that a long chain of slow providers never keeps a learner waiting; the Offline Mentor answers.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
import time
from dataclasses import dataclass, field
from typing import Iterator

from services.ai_gateway import provider_factory as pf
from services.ai_gateway.cost_tracker import tracker
from services.ai_gateway.health_monitor import monitor
from services.ai_gateway.provider_base import GenerateRequest, Provider, ProviderError, Usage
from services.runtime_config import debug_mode, read_setting

log = logging.getLogger("ml_mentor_ai.ai")
INTERRUPTED = "\n\n---\n\n"
DEFAULT_FAILOVER_SECONDS = 30.0


def failover_seconds() -> float:
    """AI_FAILOVER_SECONDS: how long to keep trying providers before the Offline Mentor answers."""
    try:
        value = float(read_setting("AI_FAILOVER_SECONDS") or DEFAULT_FAILOVER_SECONDS)
    except ValueError:
        return DEFAULT_FAILOVER_SECONDS
    return value if value > 0 else DEFAULT_FAILOVER_SECONDS


@dataclass
class GatewayResponse:
    """The answer, and (for logs and diagnostics only) where it came from."""

    text: str
    provider: str
    model: str
    offline: bool
    latency_ms: float
    attempts: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ModeState:
    """Configured and effective mode, and why they differ."""

    configured: str
    source: str
    effective: str
    reason: str = ""


class Gateway:
    """Multi-provider AI gateway with failover to the Offline Mentor."""

    def __init__(self) -> None:
        self.last_answer: dict[str, object] | None = None

    def _remember(self, p: Provider, operation: str, attempts: list[dict[str, str]], ms: float) -> None:
        """Keep which provider answered the latest request on this server (for System Diagnostics)."""
        reason = self.mode().reason if not p.external and not attempts else ""
        self.last_answer = {"key": p.key, "provider": p.name, "model": p.model(), "operation": operation,
                            "offline": not p.external, "at": datetime.now(timezone.utc),
                            "latency_ms": int(ms), "attempts": list(attempts), "reason": reason}

    def mode(self) -> ModeState:
        """Configured mode and the mode actually used right now."""
        configured, source = pf.configured_mode()
        if configured == pf.OFFLINE_ONLY:
            return ModeState(configured, source, pf.OFFLINE_ONLY)
        if tracker.exhausted():
            return ModeState(configured, source, pf.OFFLINE_ONLY, "monthly AI budget reached")
        degraded, reason, left = monitor.degraded()
        if degraded:
            return ModeState(configured, source, pf.OFFLINE_ONLY,
                             f"{reason}; external providers are retried in {int(left // 60) + 1} min")
        external = [p for p in pf.chain(configured) if p.external]
        enabled = [p for p in external if p.enabled()]
        if not enabled:
            return ModeState(configured, source, pf.OFFLINE_ONLY,
                             f"no provider of {configured} is configured")
        if not any(monitor.available(p.key) for p in enabled):
            soonest = min(monitor.cooldown_left(p.key) for p in enabled)
            return ModeState(configured, source, pf.OFFLINE_ONLY, "every configured provider is paused after "
                             f"failures; the first is retried in {int(soonest // 60) + 1} min")
        return ModeState(configured, source, configured)

    def _externals(self, operation: str, run: dict[str, bool]) -> Iterator[Provider]:
        """External providers of the effective mode that are configured and not cooling down, in order.

        Stops early (and sets ``run["cut_short"]``) once AI_FAILOVER_SECONDS have passed.
        """
        started, limit = time.perf_counter(), failover_seconds()
        for p in [p for p in pf.chain(self.mode().effective)
                  if p.external and p.enabled() and monitor.available(p.key)]:
            if time.perf_counter() - started > limit:
                run["cut_short"] = True
                log.warning("AI %s: failover time limit (%.0f s) reached before %s; the Offline Mentor answers.",
                            operation, limit, p.name)
                return
            yield p

    def _success(self, p: Provider, request: GenerateRequest, usage: Usage, started: float) -> float:
        ms = (time.perf_counter() - started) * 1000
        monitor.record_success(p.key, ms)
        if p.external:
            tracker.record(p.key, p.model(), request.operation, usage.prompt_tokens, usage.completion_tokens, ms, True)
            log.info("AI %s answered by %s %s in %.0f ms (%s tokens)", request.operation, p.name, p.model(), ms,
                     usage.total)
        return ms

    def _failure(self, p: Provider, request: GenerateRequest, err: ProviderError, started: float,
                 attempts: list[dict[str, str]]) -> None:
        ms = (time.perf_counter() - started) * 1000
        info = err.info
        cooldown = monitor.record_failure(p.key, ms, info.category, info.summary(), info.retry_after_s)
        tracker.record(p.key, p.model(), request.operation, 0, 0, ms, False, info.category)
        attempts.append({"provider": p.name, "model": p.model(), "category": info.category})
        log.warning("AI %s failed on %s %s after %.0f ms: %s (%s); skipping it for %.0f s", request.operation,
                    p.name, p.model(), ms, info.exc_type, info.category, cooldown)
        if debug_mode():
            log.warning("AI debug %s: status=%s code=%s message=%r", p.name, info.status, info.code, info.message)

    def _after_all_failed(self, attempts: list[dict[str, str]], run: dict[str, bool]) -> None:
        if attempts and not run.get("cut_short"):
            names = ", ".join(a["provider"] for a in attempts)
            monitor.set_degraded(f"every external provider failed ({names})")
            log.warning("AI gateway: every external provider failed (%s); running OFFLINE_ONLY for now.", names)

    def generate(self, request: GenerateRequest) -> GatewayResponse:
        """Answer in one piece. Never raises for provider problems."""
        attempts: list[dict[str, str]] = []
        run: dict[str, bool] = {}
        for p in self._externals(request.operation, run):
            started = time.perf_counter()
            try:
                completion = p.complete(request)
            except ProviderError as err:
                self._failure(p, request, err, started, attempts)
                continue
            ms = self._success(p, request, completion.usage, started)
            self._remember(p, request.operation, attempts, ms)
            return GatewayResponse(completion.text, p.key, p.model(), False, ms, attempts)
        self._after_all_failed(attempts, run)
        offline = pf.provider("offline")
        started = time.perf_counter()
        text = offline.complete(request).text
        ms = self._success(offline, request, Usage(), started)
        self._remember(offline, request.operation, attempts, ms)
        return GatewayResponse(text, offline.key, offline.model(), True, ms, attempts)

    def stream(self, request: GenerateRequest, meta: dict | None = None) -> Iterator[str]:
        """Yield the answer in chunks. Fails over before the first chunk; after it, finishes offline.

        When ``meta`` is given, ``meta["local"]`` says whether the answer (or part of it) came from the
        Offline Mentor, so callers can keep local text out of later model prompts. The provider is not exposed.
        """
        meta = meta if meta is not None else {}
        meta["local"] = False
        attempts: list[dict[str, str]] = []
        run: dict[str, bool] = {}
        for p in self._externals(request.operation, run):
            started = time.perf_counter()
            usage = Usage(estimated=True)
            try:
                for item in p.stream(request):
                    if isinstance(item, Usage):
                        usage = item
                    else:
                        yield item
            except ProviderError as err:
                self._failure(p, request, err, started, attempts)
                if err.streamed:  # part of the answer is already on screen: finish with local guidance
                    meta["local"] = True
                    yield INTERRUPTED + pf.provider("offline").complete(request).text
                    self._remember(pf.provider("offline"), request.operation, attempts, 0)
                    return
                continue
            self._remember(p, request.operation, attempts, self._success(p, request, usage, started))
            return
        self._after_all_failed(attempts, run)
        started = time.perf_counter()
        meta["local"] = True
        yield pf.provider("offline").complete(request).text
        offline = pf.provider("offline")
        self._remember(offline, request.operation, attempts, self._success(offline, request, Usage(), started))

    def provider_health(self) -> list[dict[str, object]]:
        """Health of every provider, in priority order, for diagnostics."""
        state = self.mode()
        in_chain = set(pf.keys(state.configured))  # a paused provider is still part of the configured mode
        out = []
        for key in pf.listed():
            p = pf.provider(key)
            status = monitor.status(key, p.enabled(), key in in_chain)
            status.update({"key": key, "name": p.name, "model": p.model() if p.enabled() or key == "openai" else "",
                           "missing": p.missing_config(), "external": p.external})
            if not p.external:
                status.update({"state": "green", "reachable": True})
            elif key not in in_chain:
                status["state"] = "grey"  # configured but not part of this mode (e.g. OpenAI in FREE_ONLY)
            out.append(status)
        return out


gateway = Gateway()

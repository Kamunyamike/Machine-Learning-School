"""Classify AI provider failures into precise, actionable diagnostics, and log them.

Used by the AI gateway (services/ai_gateway) for every provider that speaks the
OpenAI protocol (OpenAI, OpenRouter, Gemini, a local model server). The details are
for administrators and logs only; learners never see them.

``describe_ai_error(exc, model)`` returns an ``AIErrorInfo``: provider, model,
exception type, HTTP status, OpenAI error code, a category, likely causes,
whether retrying can help (and after how long), and a recommendation.

A 429 RateLimitError is one of two different problems, told apart by the
error code OpenAI returns:

* ``insufficient_quota``  credits/billing exhausted or monthly budget reached:
                          retrying will NOT help until billing is fixed;
* ``rate_limit_exceeded`` requests or tokens per minute exceeded: retrying
                          after ``retry-after`` seconds will work.

Nothing here returns or logs API keys: provider messages are redacted.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from services.runtime_config import debug_mode

PROVIDER = "OpenAI"
log = logging.getLogger("ml_mentor_ai.ai")
_KEY_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{2})[A-Za-z0-9_\-*]+")
RATE_HEADERS = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                "x-ratelimit-reset-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens", "retry-after")


@dataclass
class AIErrorInfo:
    """A described AI failure. Every field is safe to display."""

    provider: str
    model: str
    exc_type: str
    category: str
    title: str
    message: str = ""
    status: str = ""
    code: str = ""
    causes: list[str] = field(default_factory=list)
    retryable: bool = False
    retry_after_s: float | None = None
    recommendation: str = ""
    request_id: str = ""
    rate_limits: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        """One line, e.g. 'OpenAI gpt-4o-mini: RateLimitError [HTTP 429, insufficient_quota]'."""
        tag = ", ".join(x for x in (f"HTTP {self.status}" if self.status else "", self.code) if x)
        return f"{self.provider} {self.model}: {self.exc_type}{f' [{tag}]' if tag else ''}"

    def retry_text(self) -> str:
        """Short retry guidance for learners."""
        if not self.retryable:
            return "Retrying will not help until this is fixed."
        if self.retry_after_s:
            return f"You can retry in about {int(round(self.retry_after_s))} seconds."
        return "You can retry in a moment."

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly form."""
        return asdict(self)


def redact(text: str) -> str:
    """Mask anything that looks like an API key."""
    return _KEY_PATTERN.sub(r"\1***", text or "")


def _retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    for name in ("retry-after-ms", "retry-after"):
        value = headers.get(name)
        if value:
            try:
                seconds = float(value) / (1000 if name.endswith("-ms") else 1)
                return max(0.0, seconds)
            except ValueError:
                continue
    return None


CATEGORIES: dict[str, dict[str, Any]] = {
    "quota_exhausted": {
        "title": "Quota exhausted", "retryable": False,
        "causes": ["Prepaid credits are used up", "The monthly spend limit (project or organisation "
                   "budget) has been reached", "No valid payment method or billing is not set up",
                   "The key belongs to a project with no billing access"],
        "recommendation": "Add credits or raise the budget at platform.openai.com, Settings, Billing "
                          "(and Limits). Then retry; new credit can take a few minutes to apply."},
    "rate_limited": {
        "title": "Rate limit exceeded", "retryable": True,
        "causes": ["Requests per minute (RPM) exceeded", "Tokens per minute (TPM) exceeded, e.g. "
                   "several learners using the instructor at once", "Low usage tier on a new account"],
        "recommendation": "Wait for the retry time, then retry. For classes, raise the usage tier or "
                          "set a smaller OPENAI_MODEL with higher limits."},
    "auth": {
        "title": "Invalid API key", "retryable": False,
        "causes": ["OPENAI_API_KEY is wrong, revoked or expired", "The key was copied with spaces "
                   "or line breaks"],
        "recommendation": "Create a new key at platform.openai.com, API keys, and update the app secrets."},
    "permission": {
        "title": "Access denied", "retryable": False,
        "causes": ["The key's project is not allowed to use this model", "The request comes from an "
                   "unsupported country or region", "The organisation requires verification"],
        "recommendation": "Check the project's model permissions at platform.openai.com, or set "
                          "OPENAI_MODEL to a model the project can use."},
    "model_not_found": {
        "title": "Model not available", "retryable": False,
        "causes": ["OPENAI_MODEL is misspelled or retired", "The key has no access to this model"],
        "recommendation": "Set OPENAI_MODEL to an available model (default gpt-4o-mini)."},
    "bad_request": {
        "title": "Request rejected", "retryable": False,
        "causes": ["The conversation or notebook is longer than the model's context window",
                   "An unsupported parameter for this model"],
        "recommendation": "Clear the chat or upload a shorter notebook; if it persists, report it."},
    "timeout": {
        "title": "Request timed out", "retryable": True,
        "causes": ["Slow network between Streamlit Cloud and OpenAI", "The provider is under heavy load"],
        "recommendation": "Retry. If it keeps happening, check status.openai.com."},
    "connection": {
        "title": "Provider unreachable", "retryable": True,
        "causes": ["Network or DNS problem", "OpenAI outage"],
        "recommendation": "Retry in a minute and check status.openai.com."},
    "server": {
        "title": "Provider error", "retryable": True,
        "causes": ["A temporary error or overload at OpenAI"],
        "recommendation": "Retry in a minute and check status.openai.com."},
    "not_configured": {
        "title": "AI not configured", "retryable": False,
        "causes": ["The provider's key or model is not set in the app secrets"],
        "recommendation": "Add the provider's key and model to the app secrets (see AI Configuration)."},
    "unknown": {
        "title": "Unexpected AI error", "retryable": True, "causes": ["See the error message"],
        "recommendation": "Retry; if it persists, run Settings, System Diagnostics."},
}


def _category(exc_type: str, status: str, code: str, message: str) -> str:
    text = f"{code} {message}".lower()
    if (code == "insufficient_quota" or status == "402" or "exceeded your current quota" in text or "billing" in text
            or "insufficient credit" in text or "out of credits" in text):
        return "quota_exhausted"
    if status == "429" or exc_type == "RateLimitError" or code == "rate_limit_exceeded":
        return "rate_limited"
    if status == "401" or exc_type == "AuthenticationError" or code == "invalid_api_key":
        return "auth"
    if status == "404" or code == "model_not_found" or exc_type == "NotFoundError":
        return "model_not_found"
    if status == "403" or exc_type == "PermissionDeniedError" or "unsupported_country" in text:
        return "permission"
    if status in ("400", "422") or exc_type in ("BadRequestError", "UnprocessableEntityError"):
        return "bad_request"
    if exc_type in ("APITimeoutError", "TimeoutError", "ReadTimeout", "ConnectTimeout") or "timed out" in text:
        return "timeout"
    if exc_type == "APIConnectionError":
        return "connection"
    if status.startswith("5") or exc_type == "InternalServerError":
        return "server"
    return "unknown"


def describe_ai_error(exc: BaseException, model: str, provider: str = PROVIDER) -> AIErrorInfo:
    """Classify an exception raised by an OpenAI-compatible SDK call (or the network under it)."""
    exc_type = type(exc).__name__
    status = str(getattr(exc, "status_code", "") or "")
    code = str(getattr(exc, "code", "") or "")
    body = getattr(exc, "body", None)
    message = ""
    if isinstance(body, dict):
        message = str(body.get("message") or "")
        code = code or str(body.get("code") or body.get("type") or "")
    message = redact(message or str(exc))[:400]
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    category = _category(exc_type, status, code, message)
    spec = CATEGORIES[category]
    return AIErrorInfo(
        provider=provider, model=model, exc_type=exc_type, category=category, title=spec["title"],
        message=message, status=status, code=code, causes=list(spec["causes"]),
        retryable=spec["retryable"], retry_after_s=_retry_after(headers) if spec["retryable"] else None,
        recommendation=spec["recommendation"], request_id=str(getattr(exc, "request_id", "") or ""),
        rate_limits={h: str(headers.get(h)) for h in RATE_HEADERS if headers.get(h) is not None})


def estimate_tokens(messages: list[dict[str, str]] | str) -> int:
    """Rough prompt size (about 4 characters per token); exact counts come from the API usage field."""
    text = messages if isinstance(messages, str) else " ".join(m.get("content", "") for m in messages)
    return max(1, len(text) // 4)


def log_ai_failure(info: AIErrorInfo, operation: str, prompt_tokens_est: int,
                   max_tokens: int | None = None) -> None:
    """Always log a one-line summary; in DEBUG_MODE also the provider response details."""
    log.warning("AI call %s failed: %s, category %s, retryable %s", operation, info.summary(),
                info.category, info.retryable)
    if debug_mode():
        log.warning("AI debug %s: model=%s exc=%s status=%s code=%s request_id=%s prompt_tokens~%s "
                    "max_tokens=%s rate_limits=%s provider_message=%r", operation, info.model,
                    info.exc_type, info.status, info.code, info.request_id, prompt_tokens_est,
                    max_tokens, info.rate_limits, info.message)


def log_ai_success(operation: str, model: str, usage: Any, seconds: float) -> None:
    """In DEBUG_MODE, log token usage and latency of a successful call."""
    if debug_mode() and usage is not None:
        log.info("AI call %s ok: model=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s "
                 "latency=%.2fs", operation, model, getattr(usage, "prompt_tokens", None),
                 getattr(usage, "completion_tokens", None), getattr(usage, "total_tokens", None), seconds)

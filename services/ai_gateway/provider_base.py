"""Provider interface for the AI gateway, and the OpenAI-compatible implementation.

Every provider answers the same two calls:

* ``complete(request)`` returns a ``Completion`` (text and token usage);
* ``stream(request)`` yields text chunks and finally a ``Usage``.

Failures are raised as ``ProviderError`` carrying a classified ``AIErrorInfo``
(services/ai_errors.py), so the gateway can decide to fail over without
knowing provider details. OpenAI, OpenRouter, Gemini and a local server all
speak the OpenAI chat-completions protocol, so they share
``OpenAICompatibleProvider`` and differ only in base URL, secrets and model.

Credentials and models come from st.secrets (or the environment) through
services/runtime_config.py. Nothing is hard-coded except OpenAI's existing
default model, kept for backwards compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Iterator

from services.ai_errors import AIErrorInfo, describe_ai_error
from services.runtime_config import read_setting

PLACEHOLDER_KEYS = ("sk-your", "replace-me", "your-key", "changeme")


@dataclass
class GenerateRequest:
    """One AI request, provider-independent.

    ``offline`` builds the local answer (used by the offline provider, and when every
    external provider fails). It must always return useful text.
    """

    operation: str
    messages: list[dict[str, str]]
    offline: Callable[[], str]
    max_tokens: int = 700
    temperature: float = 0.6
    json_mode: bool = False


@dataclass
class Usage:
    """Token usage of one call (estimated when the provider does not report it)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total(self) -> int:
        """Prompt plus completion tokens."""
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Completion:
    """A finished answer."""

    text: str
    usage: Usage = field(default_factory=Usage)


class ProviderError(Exception):
    """A provider call failed; ``info`` says why and whether retrying elsewhere makes sense."""

    def __init__(self, info: AIErrorInfo, streamed: bool = False) -> None:
        super().__init__(info.summary())
        self.info = info
        self.streamed = streamed


class Provider:
    """Base class: name, configuration and the two calls."""

    key: str = ""
    name: str = ""
    external: bool = True

    def enabled(self) -> bool:
        """True when the provider is configured (credentials and a model)."""
        raise NotImplementedError

    def model(self) -> str:
        """The configured model name ("" when not configured)."""
        raise NotImplementedError

    def missing_config(self) -> list[str]:
        """Names of the settings still needed to enable this provider."""
        raise NotImplementedError

    def complete(self, request: GenerateRequest) -> Completion:
        """Answer the request in one piece."""
        raise NotImplementedError

    def stream(self, request: GenerateRequest) -> Iterator[str | Usage]:
        """Yield text chunks, then one Usage."""
        raise NotImplementedError


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return max(1, len(text or "") // 4)


def _prompt_text(messages: list[dict[str, str]]) -> str:
    return " ".join(m.get("content", "") for m in messages)


@lru_cache(maxsize=8)
def _client(api_key: str, base_url: str | None, timeout: float):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout, max_retries=0)


class OpenAICompatibleProvider(Provider):
    """A provider reached through the OpenAI chat-completions protocol."""

    key_setting: str = ""
    model_setting: str = ""
    default_model: str = ""
    base_url: str | None = None
    base_url_setting: str = ""
    timeout: float = 45.0
    needs_key: bool = True
    supports_json_mode: bool = True  # send response_format=json_object when a request asks for JSON
    stream_usage: bool = True        # ask for token usage at the end of a stream (stream_options)

    def api_key(self) -> str:
        """The configured key ("" when missing or a placeholder)."""
        key = read_setting(self.key_setting) if self.key_setting else ""
        if not key or any(key.lower().startswith(p) for p in PLACEHOLDER_KEYS):
            return ""
        return key

    def url(self) -> str | None:
        """Base URL (fixed, or from a setting)."""
        return read_setting(self.base_url_setting) if self.base_url_setting else self.base_url

    def model(self) -> str:
        return read_setting(self.model_setting) or self.default_model

    def missing_config(self) -> list[str]:
        missing = []
        if self.needs_key and not self.api_key():
            missing.append(self.key_setting)
        if self.base_url_setting and not self.url():
            missing.append(self.base_url_setting)
        if not self.model():
            missing.append(self.model_setting)
        return missing

    def enabled(self) -> bool:
        return not self.missing_config()

    def client(self):
        """The cached OpenAI SDK client for this provider."""
        return _client(self.api_key() or "not-needed", self.url(), self.timeout)

    def _params(self, request: GenerateRequest) -> dict[str, Any]:
        params: dict[str, Any] = {"model": self.model(), "messages": request.messages,
                                  "temperature": request.temperature, "max_tokens": request.max_tokens}
        if request.json_mode and self.supports_json_mode:
            params["response_format"] = {"type": "json_object"}
        return params

    def _error(self, exc: BaseException, streamed: bool = False) -> ProviderError:
        return ProviderError(describe_ai_error(exc, self.model(), self.name), streamed)

    def complete(self, request: GenerateRequest) -> Completion:
        try:
            resp = self.client().chat.completions.create(**self._params(request))
        except Exception as exc:
            raise self._error(exc) from exc
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        u = getattr(resp, "usage", None)
        usage = (Usage(int(getattr(u, "prompt_tokens", 0) or 0), int(getattr(u, "completion_tokens", 0) or 0))
                 if u else Usage(estimate_tokens(_prompt_text(request.messages)), estimate_tokens(text), True))
        if not text.strip():
            raise ProviderError(describe_ai_error(RuntimeError("Empty response"), self.model(), self.name))
        return Completion(text, usage)

    def stream(self, request: GenerateRequest) -> Iterator[str | Usage]:
        streamed = False
        text: list[str] = []
        usage = None
        try:
            extra = {"stream_options": {"include_usage": True}} if self.stream_usage else {}
            chunks = self.client().chat.completions.create(**self._params(request), stream=True, **extra)
            for chunk in chunks:
                u = getattr(chunk, "usage", None)
                if u:
                    usage = Usage(int(getattr(u, "prompt_tokens", 0) or 0),
                                  int(getattr(u, "completion_tokens", 0) or 0))
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    streamed = True
                    text.append(chunk.choices[0].delta.content)
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            raise self._error(exc, streamed) from exc
        if not streamed:
            raise ProviderError(describe_ai_error(RuntimeError("Empty response"), self.model(), self.name))
        yield usage or Usage(estimate_tokens(_prompt_text(request.messages)), estimate_tokens("".join(text)), True)

"""Free-tier AI channels: OpenAI-compatible providers used when paid credits run out.

These come from the community list of free AI APIs (github.com/RitOnchain/awesome-free-ai-apis,
CC BY 4.0). Almost every provider there speaks the OpenAI chat-completions protocol, so each
channel is the same ``OpenAICompatibleProvider`` with its own base URL, key and model. Base URLs
were checked against each provider's own documentation; models are never hard-coded (free
catalogues change often), so a channel is enabled only when its key and model are set. The one
exception is NVIDIA, the pilot's second provider, which defaults to meta/llama-3.3-70b-instruct.

| Key        | Provider                 | Settings                                                          |
|------------|--------------------------|-------------------------------------------------------------------|
| openrouter | OpenRouter free models   | OPENROUTER_API_KEY, OPENROUTER_MODEL (a ":free" model or openrouter/free) |
| nvidia     | NVIDIA NIM               | NVIDIA_API_KEY, NVIDIA_MODEL (default meta/llama-3.3-70b-instruct) |
| groq       | Groq (optional)          | GROQ_API_KEY, GROQ_MODEL                                          |
| cerebras   | Cerebras                 | CEREBRAS_API_KEY, CEREBRAS_MODEL                                  |
| cloudflare | Cloudflare Workers AI    | CLOUDFLARE_API_KEY (API token), CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_MODEL |
| ovh        | OVHcloud AI Endpoints    | OVH_API_KEY, OVH_MODEL                                            |
| cohere     | Cohere (trial key)       | COHERE_API_KEY, COHERE_MODEL                                      |
| custom     | Any other listed service | CUSTOM_AI_URL, CUSTOM_AI_API_KEY, CUSTOM_AI_MODEL, CUSTOM_AI_NAME |

OpenRouter is a paid provider with free model variants, so it joins the free tier only when
OPENROUTER_MODEL is free (an ID ending in ":free", or the openrouter/free router); with a paid
model it is left out of FREE_ONLY, so FREE_ONLY never spends money.

AI_FREE_CHANNELS (optional) chooses which channels are used and in what order; the pilot uses
"openrouter,nvidia". By default every configured channel is used in the order above. A channel
without credentials is simply skipped: it produces no warning and no failed check.
Free channels are estimated at no cost; set {KEY}_COST_PER_1K_TOKENS (e.g. CEREBRAS_COST_PER_1K_TOKENS)
if a channel spends prepaid credit.

Free tiers have low request limits (for example a few hundred to about a thousand requests per
day). When one is reached the provider answers HTTP 429, the health monitor pauses it for the
time the provider asks, and the next channel answers.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from services.ai_gateway.provider_base import OpenAICompatibleProvider
from services.runtime_config import read_setting

ORDER_SETTING = "AI_FREE_CHANNELS"
OPENROUTER = "openrouter"  # the paid provider whose free models may join the free tier
FREE_ROUTER = "openrouter/free"


def is_free_openrouter_model(model: str) -> bool:
    """True for an OpenRouter model that costs nothing (":free" variants and the free router)."""
    model = (model or "").strip().lower()
    return model.endswith(":free") or model == FREE_ROUTER


@dataclass(frozen=True)
class ChannelSpec:
    """A free-tier provider: where it lives and how compatible it is."""

    key: str
    name: str
    base_url: str          # may contain {SETTING} placeholders, filled from the secrets
    prefix: str            # settings are {prefix}_API_KEY and {prefix}_MODEL
    signup: str            # where an administrator gets a key, and the free allowance
    json_mode: bool = False
    stream_usage: bool = True
    default_model: str = ""  # a recommended model; empty means the model setting is required


SPECS: tuple[ChannelSpec, ...] = (
    ChannelSpec("nvidia", "NVIDIA NIM", "https://integrate.api.nvidia.com/v1", "NVIDIA",
                "build.nvidia.com (NVIDIA Developer Program, phone verification). About 40 requests per minute; "
                "intended for development and prototyping.", default_model="meta/llama-3.3-70b-instruct"),
    ChannelSpec("groq", "Groq", "https://api.groq.com/openai/v1", "GROQ",
                "console.groq.com (email). Free tier of roughly 30 requests per minute and about 1,000 per day "
                "on most chat models.", json_mode=True),
    ChannelSpec("cerebras", "Cerebras", "https://api.cerebras.ai/v1", "CEREBRAS",
                "cloud.cerebras.ai (payment method required). Starter credit after verification.",
                json_mode=True),
    ChannelSpec("cloudflare", "Cloudflare Workers AI",
                "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1", "CLOUDFLARE",
                "dash.cloudflare.com (email). 10,000 neurons per day free; needs an API token and the account ID."),
    ChannelSpec("ovh", "OVHcloud AI Endpoints", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1", "OVH",
                "endpoints.ai.cloud.ovh.net (email). EU-hosted; about 400 requests per minute with a key."),
    ChannelSpec("cohere", "Cohere", "https://api.cohere.ai/compatibility/v1", "COHERE",
                "dashboard.cohere.com (email). Trial key: 20 requests per minute, 1,000 per month; trial keys are "
                "meant for evaluation.", stream_usage=False),
    ChannelSpec("custom", "", "{CUSTOM_AI_URL}", "CUSTOM_AI",
                "Any other OpenAI-compatible service from the free AI APIs list: set its base URL, key and model.",
                stream_usage=False),
)
CHANNEL_KEYS: tuple[str, ...] = tuple(s.key for s in SPECS)


def _url_settings(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


class FreeChannelProvider(OpenAICompatibleProvider):
    """One free-tier channel, configured from its ChannelSpec and the secrets."""

    timeout = 30.0

    def __init__(self, spec: ChannelSpec) -> None:
        self.spec = spec
        self.key = spec.key
        self.key_setting = f"{spec.prefix}_API_KEY"
        self.model_setting = f"{spec.prefix}_MODEL"
        self.supports_json_mode = spec.json_mode
        self.default_model = spec.default_model
        self.stream_usage = spec.stream_usage

    @property
    def name(self) -> str:  # type: ignore[override]
        """Display name (CUSTOM_AI_NAME for the custom channel)."""
        if self.spec.key == "custom":
            return read_setting("CUSTOM_AI_NAME") or "Custom free channel"
        return self.spec.name

    def url(self) -> str | None:
        """Base URL with its placeholders filled ("" when one is missing)."""
        values = {name: read_setting(name).rstrip("/") for name in _url_settings(self.spec.base_url)}
        if not all(values.values()):
            return ""
        return self.spec.base_url.format(**values)

    def missing_config(self) -> list[str]:
        missing = [name for name in _url_settings(self.spec.base_url) if not read_setting(name)]
        if not self.api_key():
            missing.append(self.key_setting)
        if not self.model():
            missing.append(self.model_setting)
        return missing

    def touched(self) -> bool:
        """True when any of this channel's settings is present (shown in diagnostics even if incomplete)."""
        names = [self.key_setting, self.model_setting, *_url_settings(self.spec.base_url)]
        return any(read_setting(n) for n in names)


CHANNELS: dict[str, FreeChannelProvider] = {s.key: FreeChannelProvider(s) for s in SPECS}


def order() -> list[str]:
    """Free-tier keys in the order the gateway tries them (AI_FREE_CHANNELS, or OpenRouter then the presets)."""
    chosen = [k.strip().lower() for k in read_setting(ORDER_SETTING).split(",") if k.strip()]
    if not chosen:
        return [OPENROUTER, *CHANNEL_KEYS]
    seen: list[str] = []
    for key in chosen:
        if (key in CHANNELS or key == OPENROUTER) and key not in seen:
            seen.append(key)
    return seen


def unknown_names() -> list[str]:
    """Names in AI_FREE_CHANNELS that are not a free channel (ignored by the gateway)."""
    return [k.strip() for k in read_setting(ORDER_SETTING).split(",")
            if k.strip() and k.strip().lower() not in (*CHANNEL_KEYS, OPENROUTER)]


def all_settings() -> list[str]:
    """Every setting name used by the free channels (for tests and documentation)."""
    names = [ORDER_SETTING, "CUSTOM_AI_NAME"]
    for p in CHANNELS.values():
        names += [p.key_setting, p.model_setting, f"{p.key.upper()}_COST_PER_1K_TOKENS",
                  *_url_settings(p.spec.base_url)]
    return list(dict.fromkeys(names))

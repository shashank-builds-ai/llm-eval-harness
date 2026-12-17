"""Model adapters: deterministic offline fakes plus an optional HTTP adapter.

The offline models need no API keys and make demos/tests reproducible. The
HTTP adapter targets any OpenAI-compatible ``/chat/completions`` endpoint; it
reads its key from an environment variable and accepts an injectable transport
so tests can exercise it with a fake, never the network.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Callable, Protocol

from .types import ModelResponse


class Model(Protocol):
    name: str

    def generate(self, prompt: str) -> ModelResponse: ...


class ScriptedModel:
    """Deterministic fake: replies from a rule table, else a fixed fallback.

    Rules are ``(substring, reply)`` pairs matched case-insensitively against
    the prompt; the first match wins. Latency/cost are fixed synthetic values
    so budget scorers can be demonstrated offline — they are not measurements
    of any real model.
    """

    def __init__(
        self,
        rules: list[tuple[str, str]] | None = None,
        *,
        fallback: str = "I don't know.",
        name: str = "scripted-fake",
        latency_ms: float = 12.0,
        cost_usd: float = 0.0001,
    ) -> None:
        self.rules = list(rules or [])
        self.fallback = fallback
        self.name = name
        self.latency_ms = latency_ms
        self.cost_usd = cost_usd

    def generate(self, prompt: str) -> ModelResponse:
        lowered = prompt.casefold()
        text = self.fallback
        for needle, reply in self.rules:
            if needle.casefold() in lowered:
                text = reply
                break
        return ModelResponse(
            text=text,
            model=self.name,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


# Transport: (url, headers, payload dict) -> parsed JSON dict.
Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def _urllib_transport(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - user-configured endpoint
        return json.loads(response.read().decode("utf-8"))


class OpenAICompatibleModel:
    """Adapter for OpenAI-compatible chat endpoints (optional, env-keyed).

    The API key is read from ``api_key_env`` at call time and never stored in
    reports. ``price_per_1k_tokens_usd`` is an optional flat estimate used for
    cost-budget scoring; leave it at 0 if you do not want cost estimates.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "LLM_EVAL_API_KEY",
        price_per_1k_tokens_usd: float = 0.0,
        transport: Transport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.api_key_env = api_key_env
        self.price_per_1k_tokens_usd = price_per_1k_tokens_usd
        self._transport = transport or _urllib_transport

    def generate(self, prompt: str) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env, "")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        payload = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        started = time.perf_counter()
        data = self._transport(f"{self.base_url}/chat/completions", headers, payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected response shape from {self.base_url}") from exc
        usage = data.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        cost = total_tokens / 1000.0 * self.price_per_1k_tokens_usd
        return ModelResponse(
            text=str(text),
            model=self.name,
            latency_ms=round(latency_ms, 2),
            cost_usd=round(cost, 6),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

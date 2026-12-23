"""Async Anthropic Messages API provider."""

from __future__ import annotations

import time

import httpx

from evalforge.config import get_settings
from evalforge.providers.base import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderError,
    estimate_cost_usd,
    estimate_tokens,
)


class AnthropicProvider(LLMProvider):
    """Calls Anthropic `/v1/messages`."""

    name = "anthropic"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or get_settings().anthropic_api_key

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not self.api_key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not configured. Set ANTHROPIC_API_KEY or use provider='mock'."
            )

        payload: dict[str, object] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.user_prompt}],
        }
        if request.system_prompt:
            payload["system"] = request.system_prompt

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages", json=payload, headers=headers
                )
        except httpx.RequestError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code >= 400:
            raise ProviderError(f"Anthropic API error ({resp.status_code}): {resp.text[:300]}")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Response payload must be a JSON object")
            blocks = data.get("content")
            if not isinstance(blocks, list):
                raise ValueError("Response missing content block list")
            content = "".join(
                (b.get("text") or "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            )
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("input_tokens") or estimate_tokens(request.user_prompt))
            completion_tokens = int(usage.get("output_tokens") or estimate_tokens(content))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"Anthropic returned malformed response: {exc}") from exc
        cost_usd = estimate_cost_usd(request.model, prompt_tokens, completion_tokens)

        return GenerationResponse(
            content=content,
            model=request.model,
            provider=self.name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            raw=data,
        )

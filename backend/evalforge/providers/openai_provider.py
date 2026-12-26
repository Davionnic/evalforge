"""Async OpenAI and OpenAI-compatible chat completions provider."""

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
    parse_token_count,
)


class OpenAIProvider(LLMProvider):
    """Calls OpenAI `/chat/completions` (or any OpenAI-compatible base URL)."""

    name = "openai"

    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not self.api_key:
            raise ProviderError(
                "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY or use provider='mock'."
            )

        messages: list[dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})

        payload = {
            "model": request.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
        except httpx.RequestError as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code >= 400:
            raise ProviderError(f"OpenAI API error ({resp.status_code}): {resp.text[:300]}")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Response payload must be a JSON object")
            choices = data["choices"]
            raw_content = choices[0]["message"]["content"]
            if raw_content is not None and not isinstance(raw_content, str):
                raise ValueError("Response message content must be a string")
            content = raw_content or ""
            usage = data.get("usage") or {}
            prompt_tokens = parse_token_count(usage.get("prompt_tokens"), request.user_prompt)
            completion_tokens = parse_token_count(usage.get("completion_tokens"), content)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"OpenAI returned malformed response: {exc}") from exc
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

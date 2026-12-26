"""Async Ollama local inference provider."""

from __future__ import annotations

import time

import httpx

from evalforge.config import get_settings
from evalforge.providers.base import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderError,
    parse_token_count,
)


class OllamaProvider(LLMProvider):
    """Calls a locally running Ollama server at `/api/chat`."""

    name = "ollama"

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or get_settings().ollama_base_url).rstrip("/")

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        messages: list[dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})

        payload = {
            "model": request.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.RequestError as exc:
            raise ProviderError(
                f"Failed to connect to Ollama at {self.base_url}: {exc}"
            ) from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code >= 400:
            raise ProviderError(f"Ollama API error ({resp.status_code}): {resp.text[:300]}")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Response payload must be a JSON object")
            message = data.get("message") or {}
            if not isinstance(message, dict):
                raise ValueError("Response message must be an object")
            raw_content = message.get("content")
            if raw_content is not None and not isinstance(raw_content, str):
                raise ValueError("Response message content must be a string")
            content = raw_content or ""
            prompt_tokens = parse_token_count(data.get("prompt_eval_count"), request.user_prompt)
            completion_tokens = parse_token_count(data.get("eval_count"), content)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"Ollama returned malformed response: {exc}") from exc

        return GenerationResponse(
            content=content,
            model=request.model,
            provider=self.name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=0.0,
            raw=data,
        )

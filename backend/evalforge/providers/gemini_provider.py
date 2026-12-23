"""Async Google Gemini REST API provider."""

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


class GeminiProvider(LLMProvider):
    """Calls Google Gemini `generateContent` REST endpoint."""

    name = "gemini"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or get_settings().gemini_api_key

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not self.api_key:
            raise ProviderError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY or use provider='mock'."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{request.model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
            "generationConfig": {
                "temperature": request.temperature,
                "maxOutputTokens": request.max_tokens,
            },
        }
        if request.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, json=payload, headers=headers)
        except httpx.RequestError as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code >= 400:
            raise ProviderError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")

        try:
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Response payload must be a JSON object")
            candidates = data.get("candidates")
            if not isinstance(candidates, list):
                raise ValueError("Response missing candidates list")
            parts = (
                ((candidates[0].get("content") or {}).get("parts") or [])
                if candidates
                else []
            )
            content = "".join((p.get("text") or "") for p in parts if isinstance(p, dict))
            usage = data.get("usageMetadata") or {}
            prompt_tokens = int(usage.get("promptTokenCount") or estimate_tokens(request.user_prompt))
            completion_tokens = int(usage.get("candidatesTokenCount") or estimate_tokens(content))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(f"Gemini returned malformed response: {exc}") from exc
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

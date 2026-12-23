"""Tests ensuring HTTP transport errors are wrapped as ProviderError."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from evalforge.providers.anthropic_provider import AnthropicProvider
from evalforge.providers.base import GenerationRequest, ProviderError
from evalforge.providers.gemini_provider import GeminiProvider
from evalforge.providers.openai_provider import OpenAIProvider


@pytest.mark.parametrize(
    ("provider_cls", "kwargs"),
    [
        (OpenAIProvider, {"api_key": "test-key", "base_url": "https://example.invalid/v1"}),
        (AnthropicProvider, {"api_key": "test-key"}),
        (GeminiProvider, {"api_key": "test-key"}),
    ],
)
def test_providers_wrap_httpx_request_error_as_provider_error(
    monkeypatch: pytest.MonkeyPatch, provider_cls: type, kwargs: dict[str, str]
) -> None:
    async def _fail_post(self, url, *args, **kwargs):
        raise httpx.ConnectTimeout("timed out", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", _fail_post)
    provider = provider_cls(**kwargs)
    req = GenerationRequest(model="test-model", system_prompt="sys", user_prompt="hello")
    with pytest.raises(ProviderError, match="request failed"):
        asyncio.run(provider.generate(req))


def test_gemini_provider_sends_key_in_header_and_does_not_leak_in_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    secret = "SUPER_SECRET_GEMINI_KEY_123"

    async def _fail_post(self, url, *args, **kwargs):
        captured["url"] = url
        captured["headers"] = kwargs.get("headers") or {}
        raise httpx.ConnectError(f"failed connecting to {url}", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", _fail_post)
    provider = GeminiProvider(api_key=secret)
    req = GenerationRequest(model="gemini-2.0-flash", system_prompt="", user_prompt="hi")
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(provider.generate(req))

    assert secret not in str(captured["url"])
    assert secret not in str(exc_info.value)
    assert captured["headers"]["x-goog-api-key"] == secret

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

"""Tests ensuring HTTP transport errors are wrapped as ProviderError."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from evalforge.providers.anthropic_provider import AnthropicProvider
from evalforge.providers.base import GenerationRequest, ProviderError
from evalforge.providers.gemini_provider import GeminiProvider
from evalforge.providers.ollama_provider import OllamaProvider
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


@pytest.mark.parametrize(
    ("provider_cls", "kwargs"),
    [
        (OpenAIProvider, {"api_key": "test-key", "base_url": "https://example.invalid/v1"}),
        (AnthropicProvider, {"api_key": "test-key"}),
        (GeminiProvider, {"api_key": "test-key"}),
        (OllamaProvider, {"base_url": "https://example.invalid"}),
    ],
)
def test_providers_wrap_malformed_json_200_as_provider_error(
    monkeypatch: pytest.MonkeyPatch, provider_cls: type, kwargs: dict[str, str]
) -> None:
    async def _html_post(self, url, *args, **kwargs):
        return httpx.Response(200, text="<html>bad gateway</html>", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", _html_post)
    provider = provider_cls(**kwargs)
    req = GenerationRequest(model="test-model", system_prompt="", user_prompt="hello")
    with pytest.raises(ProviderError, match="malformed response"):
        asyncio.run(provider.generate(req))


@pytest.mark.parametrize(
    ("provider_cls", "kwargs", "body"),
    [
        (OpenAIProvider, {"api_key": "k"}, {"choices": [{"message": {"content": "ok"}}], "usage": None}),
        (AnthropicProvider, {"api_key": "k"}, {"content": [{"type": "text", "text": "ok"}], "usage": None}),
        (GeminiProvider, {"api_key": "k"}, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}], "usageMetadata": None}),
        (OllamaProvider, {}, {"message": None}),
    ],
)
def test_providers_handle_null_optional_objects(
    monkeypatch: pytest.MonkeyPatch, provider_cls: type, kwargs: dict[str, str], body: dict
) -> None:
    async def _ok_post(self, url, *args, **kwargs):
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", _ok_post)
    provider = provider_cls(**kwargs)
    req = GenerationRequest(model="test-model", system_prompt="", user_prompt="hello")
    res = asyncio.run(provider.generate(req))
    assert isinstance(res.content, str)

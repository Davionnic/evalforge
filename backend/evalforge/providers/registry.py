"""Provider registry and model catalog metadata."""

from __future__ import annotations

from typing import Any

from evalforge.config import get_settings
from evalforge.providers.anthropic_provider import AnthropicProvider
from evalforge.providers.base import LLMProvider, ProviderError
from evalforge.providers.gemini_provider import GeminiProvider
from evalforge.providers.mock_provider import MockLLMProvider
from evalforge.providers.ollama_provider import OllamaProvider
from evalforge.providers.openai_provider import OpenAIProvider


def get_provider(provider_name: str) -> LLMProvider:
    """Instantiate a registered LLM provider by name."""
    key = provider_name.strip().lower()
    if key == "mock":
        return MockLLMProvider()
    if key == "openai":
        return OpenAIProvider()
    if key == "anthropic":
        return AnthropicProvider()
    if key == "gemini":
        return GeminiProvider()
    if key == "ollama":
        return OllamaProvider()
    raise ProviderError(
        f"Unknown provider '{provider_name}'. Supported: mock, openai, anthropic, gemini, ollama."
    )


def list_provider_catalog() -> list[dict[str, Any]]:
    """Return available providers, default models, and live credential status."""
    settings = get_settings()
    return [
        {
            "id": "mock",
            "name": "Local Benchmark Simulator (No API Key)",
            "configured": True,
            "models": [
                "evalforge-frontier-v2",
                "evalforge-fast-mini",
                "evalforge-legacy-v1",
            ],
        },
        {
            "id": "openai",
            "name": "OpenAI",
            "configured": bool(settings.openai_api_key),
            "models": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
        },
        {
            "id": "anthropic",
            "name": "Anthropic",
            "configured": bool(settings.anthropic_api_key),
            "models": [
                "claude-sonnet-4-20250514",
                "claude-3-5-sonnet-latest",
                "claude-3-5-haiku-latest",
            ],
        },
        {
            "id": "gemini",
            "name": "Google Gemini",
            "configured": bool(settings.gemini_api_key),
            "models": ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash"],
        },
        {
            "id": "ollama",
            "name": "Ollama (Local)",
            "configured": True,
            "models": ["llama3.1:8b", "qwen2.5:7b", "mistral:7b"],
        },
    ]

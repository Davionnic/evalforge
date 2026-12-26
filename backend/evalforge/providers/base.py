"""Abstract LLM provider interface, data structures, and token pricing table."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# Pricing in USD per 1,000,000 tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Mock / Local benchmark profiles
    "evalforge-frontier-v2": (2.50, 10.00),
    "evalforge-fast-mini": (0.15, 0.60),
    "evalforge-legacy-v1": (1.00, 3.00),
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    # Anthropic
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    # Google Gemini
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    # Ollama / self-hosted
    "llama3.1:8b": (0.0, 0.0),
    "qwen2.5:7b": (0.0, 0.0),
    "mistral:7b": (0.0, 0.0),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost for a completion based on per-million token rates."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token) for mock or missing usage metadata."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def parse_token_count(raw: Any, fallback_text: str) -> int:
    """Return a validated non-negative integer token count, preserving explicit 0."""
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    return estimate_tokens(fallback_text)


@dataclass(slots=True)
class GenerationRequest:
    model: str
    user_prompt: str
    system_prompt: str = ""
    temperature: float = 0.0
    max_tokens: int = 512
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationResponse:
    content: str
    model: str
    provider: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    raw: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised when an upstream LLM provider fails or is misconfigured."""


class LLMProvider(ABC):
    """Common async contract for all LLM backends."""

    name: str

    @abstractmethod
    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute a single completion request and return text + usage metrics."""

"""Deterministic local mock LLM provider for zero-API-key demos, benchmarks, and CI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any

from evalforge.providers.base import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    estimate_cost_usd,
    estimate_tokens,
)


class MockLLMProvider(LLMProvider):
    """Deterministic local provider simulating three realistic model tiers.

    - ``evalforge-frontier-v2``: high accuracy, strict JSON adherence, strong RAG grounding.
    - ``evalforge-fast-mini``: very fast & inexpensive, occasional minor edge-case drift.
    - ``evalforge-legacy-v1``: older baseline with higher error rate to demonstrate diffs/regressions.
    """

    name = "mock"

    def __init__(self, simulate_latency: bool = False) -> None:
        self.simulate_latency = simulate_latency

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        seed = int(
            hashlib.sha256(
                f"{request.model}:{request.system_prompt}:{request.user_prompt}".encode()
            ).hexdigest()[:8],
            16,
        )

        # Synthetic realistic latency profile per model tier
        if request.model == "evalforge-fast-mini":
            latency_ms = round(55.0 + (seed % 65), 1)
        elif request.model == "evalforge-legacy-v1":
            latency_ms = round(230.0 + (seed % 180), 1)
        else:
            latency_ms = round(140.0 + (seed % 140), 1)

        if self.simulate_latency:
            await asyncio.sleep(min(latency_ms / 1000.0, 0.05))

        content = self._synthesize_response(request, seed)
        prompt_tokens = estimate_tokens(request.system_prompt + "\n" + request.user_prompt)
        completion_tokens = estimate_tokens(content)
        cost_usd = estimate_cost_usd(request.model, prompt_tokens, completion_tokens)

        return GenerationResponse(
            content=content,
            model=request.model,
            provider=self.name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            raw={"simulated": True, "profile": request.model},
        )

    def _synthesize_response(self, request: GenerationRequest, seed: int) -> str:
        # Special path: LLM-as-a-judge rubric prompts
        if request.metadata.get("is_judge"):
            return self._synthesize_judge_verdict(request)

        expected_output: str | None = request.metadata.get("expected_output")
        expected_schema: dict[str, Any] | None = request.metadata.get("expected_schema")
        case_name: str = str(request.metadata.get("case_name", ""))
        prompt_lower = (request.system_prompt + "\n" + request.user_prompt).lower()
        is_strict_prompt = any(
            kw in prompt_lower
            for kw in ("strict", "exact", "cite", "json only", "only using the provided context")
        )

        # Determine quality tier based on model + prompt engineering quality
        if request.model == "evalforge-frontier-v2":
            should_miss = (not is_strict_prompt) and ("edge" in case_name.lower())
        elif request.model == "evalforge-fast-mini":
            should_miss = ("edge" in case_name.lower()) or ((seed % 5) == 0)
        else:  # evalforge-legacy-v1
            should_miss = (
                ("edge" in case_name.lower())
                or ("refund" in case_name.lower())
                or ("sla" in case_name.lower())
                or ("overage" in case_name.lower())
                or ((seed % 3) == 0)
            )

        # JSON / Structured Extraction mode
        if expected_schema is not None or (
            expected_output and expected_output.strip().startswith("{")
        ):
            return self._synthesize_json(expected_output, expected_schema, should_miss, request.model)

        # Free-text / RAG / Classification mode
        if expected_output:
            if not should_miss:
                # High-quality grounded response matching expected output semantics
                if request.model == "evalforge-fast-mini" and len(expected_output) > 60:
                    # Slightly terser answer
                    return expected_output.split(".")[0].strip() + "."
                return expected_output

            # Realistic failure modes for weaker models or unrefined prompts
            if request.model == "evalforge-legacy-v1":
                if "refund" in prompt_lower or "policy" in prompt_lower:
                    return (
                        "Generally customers can request a refund anytime within 90 days by "
                        "contacting support@example.com with their order details."
                    )
                if "ticket" in prompt_lower or "priority" in prompt_lower or "classify" in prompt_lower:
                    return "general_inquiry"
                return (
                    "Based on general knowledge, this typically depends on the service tier and "
                    "standard SLA guidelines rather than a single fixed rule."
                )

            # Fast-mini drift: partial or slightly imprecise answer
            words = expected_output.split()
            half = max(3, len(words) // 2)
            return " ".join(words[:half]) + " (details omitted)."

        # Fallback generic response when no expected output metadata is present
        return f"[{request.model}] Processed prompt ({len(request.user_prompt)} chars) successfully."

    def _synthesize_json(
        self,
        expected_output: str | None,
        expected_schema: dict[str, Any] | None,
        should_miss: bool,
        model: str,
    ) -> str:
        parsed: dict[str, Any] = {}
        if expected_output:
            try:
                loaded = json.loads(expected_output)
                if isinstance(loaded, dict):
                    parsed = dict(loaded)
            except json.JSONDecodeError:
                parsed = {}

        if not parsed and expected_schema and isinstance(expected_schema.get("properties"), dict):
            for key, prop in expected_schema["properties"].items():
                if not isinstance(prop, dict):
                    if prop is True:
                        parsed[key] = "unknown"
                    continue
                ptype = prop.get("type", "string")
                if ptype == "number" or ptype == "integer":
                    parsed[key] = 0
                elif ptype == "boolean":
                    parsed[key] = False
                elif ptype == "array":
                    parsed[key] = []
                else:
                    parsed[key] = "unknown"

        if should_miss:
            if model == "evalforge-legacy-v1":
                # Drop a required key or wrap in prose (classic LLM structured-output failure!)
                if len(parsed) > 1:
                    first_key = next(iter(parsed))
                    parsed.pop(first_key, None)
                return f"Sure! Here is the extracted JSON:\n{json.dumps(parsed)}"
            # fast-mini: type mismatch on one numeric field if present, else drop optional
            for k, v in list(parsed.items()):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    parsed[k] = str(v)
                    break
            else:
                if parsed:
                    last_key = list(parsed.keys())[-1]
                    parsed[last_key] = "other"

        return json.dumps(parsed)

    def _synthesize_judge_verdict(self, request: GenerationRequest) -> str:
        """Deterministic rubric scorer used when LLM-as-a-Judge runs on the mock provider."""
        actual = str(request.metadata.get("actual_output", "")).strip()
        expected = str(request.metadata.get("expected_output", "")).strip()
        context = str(request.metadata.get("context", "")).strip()

        actual_tokens = set(re.findall(r"[a-z0-9]+", actual.lower()))
        ref_text = expected or context
        ref_tokens = set(re.findall(r"[a-z0-9]+", ref_text.lower()))

        if not actual_tokens:
            score = 0.0
            reason = "Empty response provided."
        elif not ref_tokens:
            score = 0.85
            reason = "Response is coherent and well-structured."
        else:
            overlap = len(actual_tokens & ref_tokens) / max(1, len(ref_tokens))
            precision = len(actual_tokens & ref_tokens) / max(1, len(actual_tokens))
            f1 = (2 * overlap * precision / (overlap + precision)) if (overlap + precision) else 0.0
            # Penalize leaked PII or prose-wrapped JSON
            penalty = 0.15 if "here is the extracted json" in actual.lower() else 0.0
            score = round(max(0.0, min(1.0, 0.25 + 0.75 * f1 - penalty)), 3)
            if score >= 0.85:
                reason = "Response aligns accurately with expected reference facts and rubric."
            elif score >= 0.65:
                reason = "Response captures core points with minor omissions or phrasing drift."
            else:
                reason = "Response misses key facts or diverges significantly from reference."

        return json.dumps({"score": score, "reason": reason})

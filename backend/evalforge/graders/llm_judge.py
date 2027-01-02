"""LLM-as-a-Judge rubric evaluator."""

from __future__ import annotations

import json
import math
import re

from evalforge.graders.base import BaseGrader, GraderContext, GraderOutput
from evalforge.providers.base import GenerationRequest, ProviderError
from evalforge.providers.registry import get_provider

DEFAULT_RUBRIC = (
    "Evaluate whether the model response is factually accurate, directly answers the user's "
    "request, follows all formatting constraints, and avoids unsupported hallucinations."
)


class LLMJudgeGrader(BaseGrader):
    """Uses an LLM judge (real provider or local mock judge) to score outputs on a rubric."""

    grader_type = "llm_judge"

    async def grade(self, ctx: GraderContext) -> GraderOutput:
        raw_provider = self.params.get("provider")
        raw_model = self.params.get("model")
        raw_rubric = self.params.get("rubric")
        judge_provider_name = "mock" if raw_provider is None else str(raw_provider)
        judge_model = "evalforge-frontier-v2" if raw_model is None else str(raw_model)
        rubric = DEFAULT_RUBRIC if raw_rubric is None else str(raw_rubric)

        system_prompt = (
            "You are a strict AI evaluation judge. Return ONLY valid JSON with keys "
            '{"score": <float between 0.0 and 1.0>, "reason": "<one concise sentence>"}.'
        )
        user_prompt = (
            f"Rubric: {rubric}\n\n"
            f"Input Prompt:\n{ctx.rendered_prompt}\n\n"
            f"Reference Context:\n{ctx.context or 'N/A'}\n\n"
            f"Expected Output:\n{ctx.expected_output or 'N/A'}\n\n"
            f"Actual Model Output:\n{ctx.actual_output}\n"
        )

        try:
            provider = get_provider(judge_provider_name)
            resp = await provider.generate(
                GenerationRequest(
                    model=judge_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_tokens=200,
                    metadata={
                        "is_judge": True,
                        "actual_output": ctx.actual_output,
                        "expected_output": ctx.expected_output or "",
                        "context": ctx.context or "",
                    },
                )
            )
        except ProviderError as exc:
            return self._result(0.0, f"Judge provider failed: {exc}", passed=False)

        score, reason, valid = self._parse_verdict(resp.content)
        return self._result(
            score,
            f"[Judge:{judge_model}] {reason}",
            passed=None if valid else False,
        )

    @staticmethod
    def _parse_verdict(raw: str) -> tuple[float, str, bool]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.IGNORECASE | re.DOTALL)
            if fence and "```" not in fence.group(1):
                cleaned = fence.group(1).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return 0.0, cleaned[:160] or "Unable to parse judge JSON verdict.", False

        if not isinstance(data, dict):
            return 0.0, "Judge verdict JSON must be an object.", False
        if "score" not in data:
            return 0.0, "Judge verdict JSON missing required 'score' field.", False
        raw_score = data["score"]
        if isinstance(raw_score, bool):
            return 0.0, "Judge score must be numeric, not boolean.", False
        try:
            score = float(raw_score)
        except (ValueError, TypeError):
            return 0.0, "Judge score must be numeric.", False
        if not math.isfinite(score):
            return 0.0, "Judge score must be finite.", False
        if not (0.0 <= score <= 1.0):
            return 0.0, "Judge score must be between 0.0 and 1.0.", False
        reason = str(data.get("reason", "No rationale returned."))
        return score, reason, True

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
        judge_provider_name = str(self.params.get("provider", "mock"))
        judge_model = str(self.params.get("model", "evalforge-frontier-v2"))
        rubric = str(self.params.get("rubric", DEFAULT_RUBRIC))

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

        score, reason = self._parse_verdict(resp.content)
        return self._result(score, f"[Judge:{judge_model}] {reason}")

    @staticmethod
    def _parse_verdict(raw: str) -> tuple[float, str]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: extract first floating-point number in [0, 1]
            match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", cleaned)
            score = float(match.group(1)) if match else 0.0
            return score, cleaned[:160] or "Unable to parse judge JSON verdict."

        if not isinstance(data, dict):
            return 0.0, "Judge verdict JSON must be an object."
        raw_score = data.get("score", 0.0)
        if isinstance(raw_score, bool):
            return 0.0, "Judge score must be numeric, not boolean."
        try:
            score = float(raw_score)
        except (ValueError, TypeError):
            return 0.0, "Judge score must be numeric."
        if not math.isfinite(score):
            return 0.0, "Judge score must be finite."
        reason = str(data.get("reason", "No rationale returned."))
        return score, reason

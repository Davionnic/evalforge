"""Async concurrent evaluation runner with retries, latency percentiles, and cost tracking."""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from evalforge.db.models import Dataset, EvalResult, EvalRun, PromptTemplate, TestCase
from evalforge.engine.template import render_template
from evalforge.graders.base import BaseGrader, GraderContext
from evalforge.graders.registry import create_grader
from evalforge.providers.base import GenerationRequest, LLMProvider, ProviderError
from evalforge.providers.registry import get_provider


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100] over non-empty float list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    interp = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
    return round(interp, 2)


def default_graders_for_dataset(dataset: Dataset) -> list[dict[str, Any]]:
    """Pick sensible domain-appropriate graders when the user doesn't specify custom ones."""
    domain = (dataset.domain or "").lower()
    if domain == "extraction":
        return [
            {"type": "json_schema", "name": "JSON Schema", "weight": 2.0, "threshold": 1.0},
            {"type": "token_f1", "name": "Field F1", "weight": 1.0, "threshold": 0.75},
            {"type": "latency_budget", "name": "SLA < 500ms", "weight": 0.5, "threshold": 1.0, "params": {"max_ms": 500}},
        ]
    if domain == "rag":
        return [
            {"type": "context_grounding", "name": "Context Grounding", "weight": 1.5, "threshold": 0.65},
            {"type": "cosine_similarity", "name": "Semantic Similarity", "weight": 1.5, "threshold": 0.72},
            {"type": "pii_guardrail", "name": "No PII Leak", "weight": 1.0, "threshold": 1.0},
            {"type": "llm_judge", "name": "LLM Rubric Judge", "weight": 1.5, "threshold": 0.75},
        ]
    if domain == "classification":
        return [
            {"type": "exact_match", "name": "Exact Label", "weight": 2.0, "threshold": 1.0},
            {"type": "latency_budget", "name": "SLA < 400ms", "weight": 0.5, "threshold": 1.0, "params": {"max_ms": 400}},
        ]
    return [
        {"type": "cosine_similarity", "name": "Semantic Similarity", "weight": 1.5, "threshold": 0.7},
        {"type": "token_f1", "name": "Token F1", "weight": 1.0, "threshold": 0.65},
        {"type": "pii_guardrail", "name": "PII Guardrail", "weight": 1.0, "threshold": 1.0},
    ]


class EvalRunner:
    """Executes a prompt template across every test case in a dataset asynchronously."""

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries

    async def execute_run(
        self,
        db: Session,
        *,
        name: str,
        dataset: Dataset,
        prompt: PromptTemplate,
        provider_name: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        grader_configs: list[dict[str, Any]] | None = None,
        concurrency: int = 6,
    ) -> EvalRun:
        configs = grader_configs if grader_configs else default_graders_for_dataset(dataset)
        graders = [create_grader(cfg) for cfg in configs]
        provider = get_provider(provider_name)

        run = EvalRun(
            name=name,
            dataset_id=dataset.id,
            prompt_id=prompt.id,
            provider=provider_name,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            grader_configs=configs,
            status="running",
            total_cases=len(dataset.cases),
        )
        db.add(run)
        db.commit()
        db.refresh(run)

        semaphore = asyncio.Semaphore(max(1, concurrency))
        cases = list(dataset.cases)

        try:
            evaluated = await asyncio.gather(
                *[
                    self._evaluate_case(
                        semaphore=semaphore,
                        provider=provider,
                        prompt=prompt,
                        case=case,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        graders=graders,
                    )
                    for case in cases
                ]
            )

            result_rows: list[EvalResult] = []
            latencies: list[float] = []
            scores: list[float] = []
            passed_count = 0
            total_prompt_tokens = 0
            total_completion_tokens = 0
            total_cost_usd = 0.0

            for payload in evaluated:
                row = EvalResult(run_id=run.id, **payload)
                result_rows.append(row)
                latencies.append(row.latency_ms)
                scores.append(row.overall_score)
                if row.passed:
                    passed_count += 1
                total_prompt_tokens += row.prompt_tokens
                total_completion_tokens += row.completion_tokens
                total_cost_usd += row.cost_usd

            db.add_all(result_rows)

            total = len(result_rows)
            run.status = "completed"
            run.total_cases = total
            run.passed_cases = passed_count
            run.pass_rate = round(passed_count / total, 4) if total else 0.0
            run.avg_score = round(sum(scores) / total, 4) if total else 0.0
            run.avg_latency_ms = round(sum(latencies) / total, 2) if total else 0.0
            run.p50_latency_ms = compute_percentile(latencies, 50)
            run.p95_latency_ms = compute_percentile(latencies, 95)
            run.total_prompt_tokens = total_prompt_tokens
            run.total_completion_tokens = total_completion_tokens
            run.total_cost_usd = round(total_cost_usd, 6)
            run.completed_at = datetime.now(UTC)

            db.commit()
            db.refresh(run)
            return run
        except Exception as exc:
            db.rollback()
            failed_run = db.get(EvalRun, run.id)
            if failed_run is not None:
                failed_run.status = "failed"
                failed_run.error_message = str(exc)
                failed_run.completed_at = datetime.now(UTC)
                db.commit()
            raise

    async def _evaluate_case(
        self,
        *,
        semaphore: asyncio.Semaphore,
        provider: LLMProvider,
        prompt: PromptTemplate,
        case: TestCase,
        model: str,
        temperature: float,
        max_tokens: int,
        graders: list[BaseGrader],
    ) -> dict[str, Any]:
        variables = dict(case.input_vars or {})
        if case.context and "context" not in variables:
            variables["context"] = case.context

        rendered_system, _ = render_template(prompt.system_prompt, variables)
        rendered_user, _ = render_template(prompt.user_template, variables)

        request = GenerationRequest(
            model=model,
            system_prompt=rendered_system,
            user_prompt=rendered_user,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata={
                "case_name": case.name,
                "expected_output": case.expected_output,
                "expected_schema": case.expected_schema,
                "context": case.context,
            },
        )

        error_text: str | None = None
        actual_output = ""
        latency_ms = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        cost_usd = 0.0

        async with semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await provider.generate(request)
                    actual_output = response.content
                    latency_ms = response.latency_ms
                    prompt_tokens = response.prompt_tokens
                    completion_tokens = response.completion_tokens
                    cost_usd = response.cost_usd
                    error_text = None
                    break
                except ProviderError as exc:
                    error_text = str(exc)
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.15 * (2**attempt))

        if error_text is not None:
            return {
                "test_case_id": case.id,
                "rendered_prompt": rendered_user,
                "actual_output": "",
                "passed": False,
                "overall_score": 0.0,
                "grader_scores": [],
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
                "error": error_text,
            }

        ctx = GraderContext(
            rendered_prompt=rendered_user,
            actual_output=actual_output,
            expected_output=case.expected_output,
            expected_schema=case.expected_schema,
            context=case.context,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata=case.metadata_json or {},
        )

        outputs = await asyncio.gather(*[g.grade(ctx) for g in graders])
        total_weight = sum(o.weight for o in outputs) or 1.0
        overall_score = round(
            sum(o.score * o.weight for o in outputs) / total_weight,
            4,
        )
        passed = all(o.passed for o in outputs) if outputs else True

        return {
            "test_case_id": case.id,
            "rendered_prompt": rendered_user,
            "actual_output": actual_output,
            "passed": passed,
            "overall_score": overall_score,
            "grader_scores": [o.to_dict() for o in outputs],
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "error": None,
        }

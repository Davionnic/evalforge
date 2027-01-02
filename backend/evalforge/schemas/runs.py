"""Schemas for evaluation runs, results, diffs, and dashboard analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evalforge.schemas.datasets import _assert_finite


class GraderConfig(BaseModel):
    type: str = Field(..., description="Registered grader identifier")
    name: str | None = None
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0, allow_inf_nan=False)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _reject_non_finite_params(cls, value: dict[str, Any]) -> dict[str, Any]:
        _assert_finite(value)
        return value


class GraderScoreOut(BaseModel):
    name: str
    grader_type: str
    score: float
    passed: bool
    weight: float
    threshold: float
    reason: str


class EvalRunCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=220)
    dataset_id: int
    prompt_id: int
    provider: str = "mock"
    model: str = "evalforge-frontier-v2"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=16, le=8192)
    concurrency: int = Field(default=6, ge=1, le=32)
    graders: list[GraderConfig] = Field(default_factory=list)


class EvalResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    test_case_id: int
    test_case_name: str = ""
    expected_output: str | None = None
    rendered_prompt: str
    actual_output: str
    passed: bool
    overall_score: float
    grader_scores: list[GraderScoreOut]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    error: str | None
    created_at: datetime


class EvalRunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    dataset_id: int
    dataset_name: str = ""
    prompt_id: int
    prompt_name: str = ""
    prompt_version: int = 1
    provider: str
    model: str
    temperature: float
    max_tokens: int
    grader_configs: list[dict[str, Any]]
    status: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


class EvalRunDetail(EvalRunSummary):
    results: list[EvalResultOut] = Field(default_factory=list)


class CaseDiff(BaseModel):
    test_case_id: int
    test_case_name: str
    expected_output: str | None
    baseline_output: str
    candidate_output: str
    baseline_passed: bool
    candidate_passed: bool
    baseline_score: float
    candidate_score: float
    score_delta: float
    baseline_latency_ms: float
    candidate_latency_ms: float
    status: str  # "regression" | "improvement" | "unchanged_pass" | "unchanged_fail"


class RunComparisonOut(BaseModel):
    baseline: EvalRunSummary
    candidate: EvalRunSummary
    pass_rate_delta: float
    avg_score_delta: float
    avg_latency_delta_ms: float
    p95_latency_delta_ms: float
    cost_delta_usd: float
    regressions_count: int
    improvements_count: int
    unchanged_pass_count: int
    unchanged_fail_count: int
    has_regression: bool
    missing_candidate_case_ids: list[int]
    added_candidate_case_ids: list[int]
    baseline_complete: bool
    candidate_complete: bool
    case_diffs: list[CaseDiff]


class DashboardOverview(BaseModel):
    total_datasets: int
    total_test_cases: int
    total_prompts: int
    total_runs: int
    avg_pass_rate: float
    total_cost_usd: float
    avg_p95_latency_ms: float
    recent_runs: list[EvalRunSummary]
    pass_rate_trend: list[dict[str, Any]]

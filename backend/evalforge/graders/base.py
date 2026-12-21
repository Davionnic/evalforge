"""Base types and abstract protocol for EvalForge graders."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class GraderContext:
    """All runtime context available to a grader when scoring a test case."""

    rendered_prompt: str
    actual_output: str
    expected_output: str | None = None
    expected_schema: dict[str, Any] | None = None
    context: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraderOutput:
    """Normalized grading result in [0.0, 1.0] with pass/fail and explanation."""

    name: str
    grader_type: str
    score: float
    passed: bool
    weight: float
    threshold: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "grader_type": self.grader_type,
            "score": round(self.score, 4),
            "passed": self.passed,
            "weight": self.weight,
            "threshold": self.threshold,
            "reason": self.reason,
        }


class BaseGrader(ABC):
    """Abstract base class for synchronous or asynchronous graders."""

    grader_type: str

    def __init__(
        self,
        name: str | None = None,
        weight: float = 1.0,
        threshold: float = 0.7,
        params: dict[str, Any] | None = None,
    ) -> None:
        self.name = name or self.grader_type
        self.weight = weight
        self.threshold = threshold
        self.params = params or {}

    @abstractmethod
    async def grade(self, ctx: GraderContext) -> GraderOutput:
        """Evaluate the model output and return a structured score."""

    def _result(self, score: float, reason: str, passed: bool | None = None) -> GraderOutput:
        raw_score = float(score)
        clamped = 0.0 if not math.isfinite(raw_score) else max(0.0, min(1.0, raw_score))
        did_pass = clamped >= self.threshold if passed is None else passed
        return GraderOutput(
            name=self.name,
            grader_type=self.grader_type,
            score=clamped,
            passed=did_pass,
            weight=self.weight,
            threshold=self.threshold,
            reason=reason,
        )

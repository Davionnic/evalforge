"""Regression tests for invalid JSON schema configs in JsonSchemaGrader."""

from __future__ import annotations

from evalforge.graders.base import GraderContext
from evalforge.graders.deterministic import JsonSchemaGrader


async def test_json_schema_grader_reports_invalid_schema_as_failure() -> None:
    grader = JsonSchemaGrader(
        params={"schema": {"type": "not_a_real_type"}},
    )
    ctx = GraderContext(
        rendered_prompt="",
        actual_output='{"answer": 42}',
    )
    result = await grader.grade(ctx)
    assert result.passed is False
    assert result.score == 0.0
    assert "Invalid JSON schema" in result.reason

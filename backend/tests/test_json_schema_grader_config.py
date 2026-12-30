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


async def test_json_schema_grader_honors_boolean_false_and_empty_dict_schema() -> None:
    false_grader = JsonSchemaGrader(params={"schema": False})
    res_false = await false_grader.grade(
        GraderContext(rendered_prompt="", actual_output='{"answer": 42}')
    )
    assert res_false.passed is False
    assert res_false.score < 1.0

    empty_override = JsonSchemaGrader(params={"schema": {}})
    res_empty = await empty_override.grade(
        GraderContext(
            rendered_prompt="",
            actual_output='{"answer": 42}',
            expected_schema={"type": "string"},
        )
    )
    assert res_empty.passed is True
    assert res_empty.score == 1.0


async def test_json_schema_grader_reports_unresolvable_ref_as_failure() -> None:
    grader = JsonSchemaGrader(params={"schema": {"$ref": "#/$defs/Missing"}})
    result = await grader.grade(
        GraderContext(rendered_prompt="", actual_output='{"answer": 42}')
    )
    assert result.passed is False
    assert result.score == 0.0
    assert "Invalid JSON schema" in result.reason

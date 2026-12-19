"""Contains grader accepts a bare string or numbers in 'substrings'."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from evalforge.graders.base import GraderContext
from evalforge.graders.registry import create_grader


async def _grade(params: dict, output: str, expected: str | None = None):
    grader = create_grader({"type": "contains", "params": params, "threshold": 1.0})
    return await grader.grade(
        GraderContext(rendered_prompt="", actual_output=output, expected_output=expected)
    )


async def test_bare_string_is_one_substring_not_characters():
    # Previously "refund" was split into characters, so an output containing
    # only those letters (but not the word) passed.
    out = await _grade({"substrings": "refund"}, "found under the rug")
    assert out.score == 0.0
    assert out.passed is False
    assert "refund" in out.reason

    ok = await _grade({"substrings": "refund"}, "Your REFUND is on the way")
    assert ok.score == 1.0 and ok.passed is True


async def test_numeric_substrings_are_matched_as_text():
    out = await _grade({"substrings": [42, "done"]}, "order 42 done")
    assert out.score == 1.0 and out.passed is True

    partial = await _grade({"substrings": [42, 7]}, "order 42 done")
    assert partial.score == 0.5
    assert "7" in partial.reason


async def test_single_number_substring():
    out = await _grade({"substrings": 42}, "order 42 done")
    assert out.passed is True


@pytest.mark.parametrize("bad", [{"a": 1}, [None], [["x"]], True])
async def test_unsupported_substrings_fail_without_raising(bad):
    out = await _grade({"substrings": bad}, "anything")
    assert out.score == 0.0 and out.passed is False
    assert "must be a string or a list" in out.reason


async def test_empty_substrings_fall_back_to_expected_output():
    out = await _grade({"substrings": []}, "hello world", expected="world")
    assert out.passed is True


def test_run_with_string_substrings_completes(api_client: TestClient):
    prompt = api_client.post(
        "/api/prompts",
        json={"slug": "contains-check", "name": "Contains", "user_template": "{{ question }}"},
    ).json()
    dataset = api_client.post(
        "/api/datasets",
        json={"name": "contains-ds", "cases": [{"name": "c1", "input_vars": {"question": "hi"}}]},
    ).json()
    resp = api_client.post(
        "/api/runs",
        json={
            "name": "contains run",
            "dataset_id": dataset["id"],
            "prompt_id": prompt["id"],
            "graders": [{"type": "contains", "params": {"substrings": [1, "zzz-missing"]}}],
        },
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["status"] == "completed"

"""An invalid regex pattern must not crash a run or leave a failed run behind."""

from __future__ import annotations

from fastapi.testclient import TestClient

from evalforge.graders.base import GraderContext
from evalforge.graders.registry import create_grader


def _seed(client: TestClient) -> tuple[int, int]:
    prompt = client.post(
        "/api/prompts",
        json={"slug": "regex-check", "name": "Regex Check", "user_template": "{{ question }}"},
    ).json()
    dataset = client.post(
        "/api/datasets",
        json={
            "name": "regex-dataset",
            "cases": [{"name": "c1", "input_vars": {"question": "hello"}, "expected_output": "hello"}],
        },
    ).json()
    return dataset["id"], prompt["id"]


async def test_invalid_regex_pattern_scores_zero_with_reason():
    grader = create_grader({"type": "regex", "params": {"pattern": "(unclosed"}})
    out = await grader.grade(GraderContext(rendered_prompt="", actual_output="anything"))
    assert out.score == 0.0
    assert out.passed is False
    assert "Invalid regex pattern" in out.reason


async def test_valid_regex_pattern_still_matches():
    grader = create_grader({"type": "regex", "params": {"pattern": r"^ord-\d+$"}})
    out = await grader.grade(GraderContext(rendered_prompt="", actual_output="ORD-42"))
    assert out.passed is True


def test_run_with_invalid_regex_completes_instead_of_500(api_client: TestClient):
    dataset_id, prompt_id = _seed(api_client)
    resp = api_client.post(
        "/api/runs",
        json={
            "name": "bad regex run",
            "dataset_id": dataset_id,
            "prompt_id": prompt_id,
            "graders": [{"type": "regex", "params": {"pattern": "("}}],
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["results"][0]["passed"] is False
    assert "Invalid regex pattern" in body["results"][0]["grader_scores"][0]["reason"]

    runs = api_client.get("/api/runs").json()
    assert [r["status"] for r in runs] == ["completed"]


async def test_missing_or_non_string_regex_pattern_fails_without_coercing():
    for bad in (None, "", 123, ["abc"]):
        grader = create_grader({"type": "regex", "params": {"pattern": bad}})
        out = await grader.grade(GraderContext(rendered_prompt="", actual_output="None 123 abc"))
        assert out.passed is False
        assert out.score == 0.0
        assert "non-empty string 'pattern'" in out.reason



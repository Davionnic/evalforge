"""Non-numeric latency/cost limits must fail the grader, not the whole run."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from evalforge.graders.base import GraderContext
from evalforge.graders.registry import create_grader


@pytest.mark.parametrize("bad", ["fast", None, "abc", -5, float("nan"), True, [100]])
async def test_latency_budget_rejects_invalid_limit(bad):
    grader = create_grader({"type": "latency_budget", "params": {"max_ms": bad}})
    out = await grader.grade(GraderContext(rendered_prompt="", actual_output="x", latency_ms=10))
    assert out.score == 0.0 and out.passed is False
    assert "max_ms" in out.reason


@pytest.mark.parametrize("bad", ["cheap", None, -0.1, {}])
async def test_cost_budget_rejects_invalid_limit(bad):
    grader = create_grader({"type": "cost_budget", "params": {"max_usd": bad}})
    out = await grader.grade(GraderContext(rendered_prompt="", actual_output="x", cost_usd=0.0))
    assert out.score == 0.0 and out.passed is False
    assert "max_usd" in out.reason


async def test_numeric_string_limits_are_accepted():
    lat = create_grader({"type": "latency_budget", "params": {"max_ms": "500"}})
    assert (await lat.grade(GraderContext(rendered_prompt="", actual_output="x", latency_ms=10))).passed
    cost = create_grader({"type": "cost_budget", "params": {"max_usd": "0.5"}})
    assert (await cost.grade(GraderContext(rendered_prompt="", actual_output="x", cost_usd=0.1))).passed


async def test_valid_limits_still_detect_over_budget():
    lat = create_grader({"type": "latency_budget", "params": {"max_ms": 100}})
    out = await lat.grade(GraderContext(rendered_prompt="", actual_output="x", latency_ms=500))
    assert out.passed is False and "exceeded" in out.reason


@pytest.mark.parametrize(
    "grader",
    [
        {"type": "latency_budget", "params": {"max_ms": "fast"}},
        {"type": "cost_budget", "params": {"max_usd": "cheap"}},
    ],
)
def test_run_with_invalid_budget_completes_instead_of_500(api_client: TestClient, grader: dict):
    prompt = api_client.post(
        "/api/prompts",
        json={"slug": "budget-check", "name": "Budget", "user_template": "{{ question }}"},
    ).json()
    dataset = api_client.post(
        "/api/datasets",
        json={"name": "budget-ds", "cases": [{"name": "c1", "input_vars": {"question": "hi"}}]},
    ).json()
    resp = api_client.post(
        "/api/runs",
        json={
            "name": "bad budget run",
            "dataset_id": dataset["id"],
            "prompt_id": prompt["id"],
            "graders": [grader],
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["status"] == "completed"
    assert body["results"][0]["passed"] is False
    assert [r["status"] for r in api_client.get("/api/runs").json()] == ["completed"]


@pytest.mark.parametrize("bad_param", ['{"max_ms": NaN}', '{"nested": [Infinity]}'])
def test_create_run_rejects_non_finite_grader_params(api_client: TestClient, bad_param: str):
    prompt = api_client.post(
        "/api/prompts",
        json={"slug": "nan-params", "name": "NaN", "user_template": "{{ question }}"},
    ).json()
    dataset = api_client.post(
        "/api/datasets",
        json={"name": "nan-ds", "cases": [{"name": "c1", "input_vars": {"question": "hi"}}]},
    ).json()
    raw = (
        f'{{"name":"bad-run","dataset_id":{dataset["id"]},"prompt_id":{prompt["id"]},'
        f'"graders":[{{"type":"latency_budget","params":{bad_param}}}]}}'
    )
    resp = api_client.post(
        "/api/runs",
        content=raw.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422
    assert api_client.get("/api/runs").status_code == 200
    assert api_client.get("/api/runs").json() == []
    assert api_client.get("/api/meta/overview").status_code == 200

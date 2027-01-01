"""Coverage gates must not mistake absent evaluation results for success."""
from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from evalforge.cli.main import app
from evalforge.db.models import EvalResult


def test_coverage_gate_after_dataset_growth(
    api_client: TestClient, temp_db_url: str, db_session: Session
):
    prompt = api_client.post(
        "/api/prompts",
        json={
            "slug": "coverage-prompt",
            "name": "Coverage Prompt",
            "system_prompt": "Answer from context.",
            "user_template": "Context: {{ context }}",
        },
    )
    assert prompt.status_code == 201
    case = {
        "name": "Original",
        "context": "Refunds are allowed within 14 days.",
        "expected_output": "Refunds are allowed within 14 days.",
    }
    dataset = api_client.post(
        "/api/datasets", json={"name": "coverage-suite", "cases": [case]}
    )
    assert dataset.status_code == 201
    dataset_id = dataset.json()["id"]

    def run(name: str) -> dict:
        response = api_client.post(
            "/api/runs",
            json={
                "name": name,
                "dataset_id": dataset_id,
                "prompt_id": prompt.json()["id"],
                "provider": "mock",
                "model": "evalforge-frontier-v2",
            },
        )
        assert response.status_code == 201
        return response.json()

    def compare(baseline: dict, candidate: dict) -> dict:
        response = api_client.get(
            "/api/runs/compare",
            params={"baseline_id": baseline["id"], "candidate_id": candidate["id"]},
        )
        assert response.status_code == 200
        return response.json()

    original = run("Original suite")
    added = api_client.post(
        f"/api/datasets/{dataset_id}/cases", json={**case, "name": "Added"}
    )
    assert added.status_code == 201
    added_id = added.json()["id"]
    expanded = run("Expanded suite")

    forward = compare(original, expanded)
    assert forward["added_candidate_case_ids"] == [added_id]
    assert not forward["missing_candidate_case_ids"]
    assert forward["baseline_complete"] and forward["candidate_complete"]
    assert not forward["has_regression"]
    assert len(forward["case_diffs"]) == 1

    reverse = compare(expanded, original)
    assert reverse["missing_candidate_case_ids"] == [added_id]
    assert not reverse["added_candidate_case_ids"]
    assert reverse["regressions_count"] == 0  # shared case has not regressed
    assert reverse["has_regression"]

    result = CliRunner().invoke(
        app,
        [
            "diff",
            str(expanded["id"]),
            str(original["id"]),
            "--db-url",
            temp_db_url,
            "--fail-on-regression",
        ],
        env={"COLUMNS": "160"},
    )
    assert result.exit_code == 1
    assert "1 missing from candidate" in result.stdout

    # Delete the common result in both runs, simulating lost persisted traces.
    shared_id = original["results"][0]["test_case_id"]
    for row in db_session.scalars(
        select(EvalResult).where(EvalResult.test_case_id == shared_id)
    ).all():
        db_session.delete(row)
    db_session.commit()
    missing_trace = compare(original, expanded)
    assert not missing_trace["baseline_complete"]
    assert not missing_trace["candidate_complete"]
    assert not missing_trace["missing_candidate_case_ids"]
    assert missing_trace["has_regression"]

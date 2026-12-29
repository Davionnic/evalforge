"""Integration tests for EvalForge FastAPI REST endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_api_workflow(api_client: TestClient):
    # Health + metadata catalogs
    assert api_client.get("/api/health").status_code == 200
    providers = api_client.get("/api/meta/providers").json()
    graders = api_client.get("/api/meta/graders").json()
    assert any(p["id"] == "mock" for p in providers)
    assert any(g["type"] == "json_schema" for g in graders)

    # Create versioned prompt templates
    p1 = api_client.post(
        "/api/prompts",
        json={
            "slug": "qa-helper",
            "name": "QA Helper",
            "system_prompt": "Answer concisely using context.",
            "user_template": "Context: {{ context }}\nQ: {{ question }}",
            "tags": ["qa"],
        },
    )
    assert p1.status_code == 201
    p1_data = p1.json()
    assert p1_data["version"] == 1
    assert p1_data["variables"] == ["context", "question"]

    p2 = api_client.post(
        "/api/prompts",
        json={
            "slug": "qa-helper",
            "name": "QA Helper Strict",
            "system_prompt": "Answer strictly using the provided context.",
            "user_template": "Context: {{ context }}\nQuestion: {{ question }}",
            "tags": ["qa", "strict"],
        },
    )
    assert p2.status_code == 201
    assert p2.json()["version"] == 2

    # Preview prompt rendering
    preview = api_client.post(
        "/api/prompts/preview",
        json={
            "system_prompt": "Hello {{ role }}",
            "user_template": "Question: {{ question }}",
            "variables": {"question": "What is RAG?"},
        },
    )
    assert preview.status_code == 200
    assert preview.json()["missing_variables"] == ["role"]

    # Create dataset + JSONL import + export
    ds_resp = api_client.post(
        "/api/datasets",
        json={
            "name": "api-test-rag",
            "description": "Integration test suite",
            "domain": "rag",
            "cases": [
                {
                    "name": "Case 1",
                    "input_vars": {"question": "How long is trial?"},
                    "context": "Free trial lasts 14 days with no credit card required.",
                    "expected_output": "Free trial lasts 14 days with no credit card required.",
                }
            ],
        },
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    imp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={
            "jsonl_content": (
                '{"name": "Case 2", "input_vars": {"question": "Encryption?"}, '
                '"context": "Data is encrypted using AES-256.", '
                '"expected_output": "Data is encrypted using AES-256."}\n'
            )
        },
    )
    assert imp.status_code == 200
    assert imp.json()["imported_count"] == 1

    exported = api_client.get(f"/api/datasets/{ds_id}/export-jsonl")
    assert exported.status_code == 200
    assert len([line for line in exported.text.splitlines() if line.strip()]) == 2

    # Execute two runs and compare
    run_a = api_client.post(
        "/api/runs",
        json={
            "name": "Legacy Run",
            "dataset_id": ds_id,
            "prompt_id": p1_data["id"],
            "provider": "mock",
            "model": "evalforge-legacy-v1",
        },
    )
    assert run_a.status_code == 201

    run_b = api_client.post(
        "/api/runs",
        json={
            "name": "Frontier Run",
            "dataset_id": ds_id,
            "prompt_id": p2.json()["id"],
            "provider": "mock",
            "model": "evalforge-frontier-v2",
        },
    )
    assert run_b.status_code == 201
    assert len(run_b.json()["results"]) == 2

    diff = api_client.get(
        f"/api/runs/compare?baseline_id={run_a.json()['id']}&candidate_id={run_b.json()['id']}"
    )
    assert diff.status_code == 200
    assert len(diff.json()["case_diffs"]) == 2

    overview = api_client.get("/api/meta/overview")
    assert overview.status_code == 200
    assert overview.json()["total_runs"] == 2


def test_delete_prompt_and_dataset_cascades_existing_runs(api_client: TestClient):
    p_resp = api_client.post(
        "/api/prompts",
        json={
            "slug": "cascade-prompt",
            "name": "Cascade Prompt",
            "system_prompt": "Be concise.",
            "user_template": "Q: {{ q }}",
        },
    )
    assert p_resp.status_code == 201
    p_id = p_resp.json()["id"]

    ds_resp = api_client.post(
        "/api/datasets",
        json={
            "name": "cascade-dataset",
            "cases": [{"name": "c1", "input_vars": {"q": "hi"}, "expected_output": "hi"}],
        },
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    r1 = api_client.post(
        "/api/runs",
        json={
            "name": "Run Prompt Delete",
            "dataset_id": ds_id,
            "prompt_id": p_id,
            "provider": "mock",
            "model": "evalforge-frontier-v2",
        },
    )
    assert r1.status_code == 201
    assert api_client.delete(f"/api/prompts/{p_id}").status_code == 204
    assert api_client.get(f"/api/runs/{r1.json()['id']}").status_code == 404

    p2 = api_client.post(
        "/api/prompts",
        json={
            "slug": "cascade-prompt-2",
            "name": "Cascade Prompt 2",
            "system_prompt": "Be concise.",
            "user_template": "Q: {{ q }}",
        },
    ).json()["id"]
    r2 = api_client.post(
        "/api/runs",
        json={
            "name": "Run Dataset Delete",
            "dataset_id": ds_id,
            "prompt_id": p2,
            "provider": "mock",
            "model": "evalforge-frontier-v2",
        },
    )
    assert r2.status_code == 201
    assert api_client.delete(f"/api/datasets/{ds_id}").status_code == 204
    assert api_client.get(f"/api/runs/{r2.json()['id']}").status_code == 404

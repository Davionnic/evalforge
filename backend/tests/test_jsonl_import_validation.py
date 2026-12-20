"""Validation tests for dataset JSONL import edge cases."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient


def _create_dataset(client: TestClient, name: str) -> int:
    resp = client.post("/api/datasets", json={"name": name, "cases": []})
    assert resp.status_code == 201
    return int(resp.json()["id"])


@pytest.mark.parametrize(
    "bad_row",
    [
        {"name": "bad-input", "input_vars": ["not", "an", "object"]},
        {"name": "bad-input-str", "input": "hello"},
        {"name": "bad-meta", "metadata": "not-an-object"},
    ],
)
def test_import_jsonl_rejects_non_object_input_vars_or_metadata(
    api_client: TestClient, bad_row: dict[str, object]
) -> None:
    ds_id = _create_dataset(api_client, f"ds-{bad_row['name']}")
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": json.dumps(bad_row)},
    )
    assert resp.status_code == 422


def test_import_jsonl_preserves_empty_string_expected_output(api_client: TestClient) -> None:
    ds_id = _create_dataset(api_client, "ds-empty-expected")
    line = json.dumps({"name": "empty", "expected_output": "", "expected": "fallback"})
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": line},
    )
    assert resp.status_code == 200
    assert resp.json()["cases"][0]["expected_output"] == ""


def test_export_jsonl_empty_dataset_returns_empty_body(api_client: TestClient) -> None:
    ds_id = _create_dataset(api_client, "ds-empty-export")
    resp = api_client.get(f"/api/datasets/{ds_id}/export-jsonl")
    assert resp.status_code == 200
    assert resp.text == ""

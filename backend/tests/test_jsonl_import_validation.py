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


@pytest.mark.parametrize("bad_name", [123, ["a"], {"a": 1}, "x" * 201])
def test_import_jsonl_rejects_invalid_name(
    api_client: TestClient, bad_name: object
) -> None:
    ds_id = _create_dataset(api_client, "ds-bad-name")
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": json.dumps({"name": bad_name})},
    )
    assert resp.status_code == 422


def test_import_jsonl_strips_blank_name_to_default(api_client: TestClient) -> None:
    ds_id = _create_dataset(api_client, "ds-blank-name")
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": json.dumps({"name": "   "})},
    )
    assert resp.status_code == 200
    assert resp.json()["cases"][0]["name"] == "Imported Case #1"


@pytest.mark.parametrize(
    "bad_line",
    ['{"name": "nan", "input_vars": {"x": NaN}}', '{"name": "inf", "input_vars": {"x": Infinity}}'],
)
def test_import_jsonl_rejects_non_standard_json_constants(
    api_client: TestClient, bad_line: str
) -> None:
    ds_id = _create_dataset(api_client, f"ds-const-{hash(bad_line) & 0xFFFF}")
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": bad_line},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_export_jsonl_refuses_non_finite_stored_values(
    api_client: TestClient, db_session, bad_value: float
) -> None:
    from evalforge.db.models import TestCase

    ds_id = _create_dataset(api_client, f"ds-export-nonfinite-{bad_value!r}")
    db_session.add(
        TestCase(
            dataset_id=ds_id,
            name="stored-nonfinite",
            input_vars={"x": bad_value},
            metadata_json={},
        )
    )
    db_session.commit()

    with pytest.raises(ValueError, match="not JSON compliant"):
        api_client.get(f"/api/datasets/{ds_id}/export-jsonl")


def test_export_jsonl_still_exports_finite_values(api_client: TestClient) -> None:
    ds_id = _create_dataset(api_client, "ds-export-finite")
    resp = api_client.post(
        f"/api/datasets/{ds_id}/import-jsonl",
        json={"jsonl_content": json.dumps({"name": "finite", "input_vars": {"x": 1.5}})},
    )
    assert resp.status_code == 200
    exported = api_client.get(f"/api/datasets/{ds_id}/export-jsonl")
    assert exported.status_code == 200
    assert json.loads(exported.text.splitlines()[0])["input_vars"] == {"x": 1.5}


@pytest.mark.parametrize("bad_const", ["NaN", "Infinity", "-Infinity"])
def test_create_dataset_and_case_reject_non_finite_json_constants(
    api_client: TestClient, bad_const: str
) -> None:
    body = f'{{"name":"ds-{bad_const}","cases":[{{"name":"c1","input_vars":{{"x":{bad_const}}}}}]}}'
    resp = api_client.post(
        "/api/datasets",
        content=body.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422

    ds_id = _create_dataset(api_client, f"ds-case-{bad_const}")
    case_body = f'{{"name":"c1","metadata_json":{{"y":{bad_const}}}}}'
    case_resp = api_client.post(
        f"/api/datasets/{ds_id}/cases",
        content=case_body.encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    assert case_resp.status_code == 422

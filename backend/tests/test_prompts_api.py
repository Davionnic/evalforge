"""Prompt endpoints return PromptOut payloads for list, create, get and slug filtering."""

from __future__ import annotations

from fastapi.testclient import TestClient

PROMPT_OUT_FIELDS = {
    "id",
    "slug",
    "name",
    "description",
    "system_prompt",
    "user_template",
    "version",
    "variables",
    "tags",
    "created_at",
}


def _create(client: TestClient, slug: str, template: str) -> dict:
    resp = client.post(
        "/api/prompts",
        json={"slug": slug, "name": f"{slug} prompt", "user_template": template, "tags": ["t"]},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_prompt_create_get_and_list_return_serialized_prompts(api_client: TestClient):
    v1 = _create(api_client, "alpha", "Q: {{ question }}")
    v2 = _create(api_client, "alpha", "Question: {{ question }} ({{ tone }})")
    beta = _create(api_client, "beta", "{{ topic }}")

    assert set(v1) == PROMPT_OUT_FIELDS
    assert v1["variables"] == ["question"]

    got = api_client.get(f"/api/prompts/{v2['id']}")
    assert got.status_code == 200
    assert got.json() == v2
    assert got.json()["version"] == 2
    assert got.json()["variables"] == ["question", "tone"]

    listed = api_client.get("/api/prompts").json()
    assert all(set(p) == PROMPT_OUT_FIELDS for p in listed)
    # Ordered by slug ascending, newest version first within a slug.
    assert [(p["slug"], p["version"]) for p in listed] == [("alpha", 2), ("alpha", 1), ("beta", 1)]

    only_beta = api_client.get("/api/prompts", params={"slug": "beta"}).json()
    assert [p["id"] for p in only_beta] == [beta["id"]]

    assert api_client.get("/api/prompts/9999").status_code == 404

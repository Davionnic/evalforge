"""Regression artifacts remain available when a CI quality gate fails."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from evalforge.cli.main import app


def test_cli_exports_comparisons_even_when_gates_fail(
    tmp_path: Path, temp_db_url: str, api_client: TestClient
) -> None:
    runner = CliRunner()

    def invoke(*args: str):
        return runner.invoke(app, [*args, "--db-url", temp_db_url], env={"COLUMNS": "160"})

    assert invoke("seed", "--no-runs").exit_code == 0
    base = invoke(
        "run", "--dataset", "rag-policy-qa", "--prompt", "rag-policy-assistant",
        "--model", "evalforge-frontier-v2",
    )
    assert base.exit_code == 0, base.output

    run_report = tmp_path / "run-report.json"
    candidate = invoke(
        "run", "--dataset", "rag-policy-qa", "--prompt", "rag-policy-assistant",
        "--model", "evalforge-legacy-v1", "--baseline-id", "1",
        "--min-pass-rate", "1", "--fail-on-regression", "--json-report", str(run_report),
    )
    assert candidate.exit_code == 1, candidate.output
    assert "CI Gate Failed" in candidate.output
    assert run_report.is_file()
    report = json.loads(run_report.read_text(encoding="utf-8"))
    assert report["baseline"]["id"] == 1 and report["candidate"]["id"] == 2
    assert report["has_regression"]
    assert report["candidate"]["pass_rate"] < 1
    assert report["baseline_complete"] and report["candidate_complete"]
    assert report["missing_candidate_case_ids"] == []
    assert report["case_diffs"]
    assert any(row["status"] == "regression" for row in report["case_diffs"])

    api = api_client.get("/api/runs/compare", params={"baseline_id": 1, "candidate_id": 2})
    assert api.status_code == 200
    assert report == api.json()

    diff_report = tmp_path / "diff.json"
    diff = invoke("diff", "1", "2", "--json-report", str(diff_report), "--fail-on-regression")
    assert diff.exit_code == 1
    assert "Coverage:" in diff.output
    assert "Regression detected" in diff.output
    assert json.loads(diff_report.read_text(encoding="utf-8")) == report

    success = tmp_path / "success.json"
    diff = invoke("diff", "2", "1", "--json-report", str(success), "--fail-on-regression")
    assert diff.exit_code == 0, diff.output
    assert not json.loads(success.read_text(encoding="utf-8"))["has_regression"]

    # Refuse to overwrite any file (including a database or earlier report).
    old = success.read_bytes()
    overwrite = invoke("diff", "1", "2", "--json-report", str(success))
    assert overwrite.exit_code == 2 and success.read_bytes() == old
    assert "Unable to write comparison report" in overwrite.output

    missing = tmp_path / "missing.json"
    invalid_run = invoke("diff", "1", "999", "--json-report", str(missing))
    assert invalid_run.exit_code == 2 and not missing.exists()
    without_baseline = invoke(
        "run", "--dataset", "rag-policy-qa", "--prompt", "rag-policy-assistant",
        "--json-report", str(missing),
    )
    assert without_baseline.exit_code == 2 and not missing.exists()
    assert "--json-report requires --baseline-id" in without_baseline.output

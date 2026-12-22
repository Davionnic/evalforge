"""Tests for the EvalForge Typer CLI and CI regression gates."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from evalforge.cli.main import app

runner = CliRunner()


def test_cli_seed_run_diff_and_yaml_gate(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli.db'}"

    res_seed = runner.invoke(app, ["seed", "--db-url", db_url, "--no-runs"])
    assert res_seed.exit_code == 0

    res_base = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            "rag-policy-qa",
            "--prompt",
            "rag-policy-assistant",
            "--prompt-version",
            "2",
            "--model",
            "evalforge-frontier-v2",
            "--min-pass-rate",
            "0.8",
            "--db-url",
            db_url,
        ],
    )
    assert res_base.exit_code == 0

    # Running legacy model against frontier baseline with --fail-on-regression should exit 1
    res_regress = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            "rag-policy-qa",
            "--prompt",
            "rag-policy-assistant",
            "--prompt-version",
            "1",
            "--model",
            "evalforge-legacy-v1",
            "--baseline-id",
            "1",
            "--fail-on-regression",
            "--db-url",
            db_url,
        ],
    )
    assert res_regress.exit_code == 1

    res_list = runner.invoke(
        app, ["list-runs", "--db-url", db_url], env={"COLUMNS": "160"}
    )
    assert res_list.exit_code == 0
    assert "rag-policy-qa" in res_list.stdout

    yaml_path = Path(__file__).resolve().parents[2] / "examples" / "evalforge.yaml"
    res_yaml = runner.invoke(
        app, ["run-config", str(yaml_path), "--fail-on-regression", "--db-url", db_url]
    )
    assert res_yaml.exit_code == 0


def test_cli_run_config_handles_provider_or_value_error_without_name_error(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli_err.db'}"
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "suites:\n"
        "  - name: unknown-provider\n"
        "    dataset: rag-policy-qa\n"
        "    prompt: rag-policy-assistant\n"
        "    provider: nonexistent\n"
        "    min_pass_rate: 0.5\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app, ["run-config", str(bad_yaml), "--fail-on-regression", "--db-url", db_url]
    )
    assert res.exit_code == 1
    assert "NameError" not in res.stdout
    assert "Suite 'unknown-provider' failed:" in res.stdout

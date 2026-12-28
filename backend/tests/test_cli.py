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


def test_cli_run_preflight_checks_min_pass_rate_baseline_and_provider(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli_preflight.db'}"
    assert runner.invoke(app, ["seed", "--db-url", db_url, "--no-runs"]).exit_code == 0

    for bad_rate in ("nan", "1.5", "-0.1"):
        res = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                "rag-policy-qa",
                "--prompt",
                "rag-policy-assistant",
                "--min-pass-rate",
                bad_rate,
                "--db-url",
                db_url,
            ],
        )
        assert res.exit_code == 2
        assert "between 0.0 and 1.0" in res.stdout

    res_missing_base = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            "rag-policy-qa",
            "--prompt",
            "rag-policy-assistant",
            "--baseline-id",
            "999",
            "--db-url",
            db_url,
        ],
    )
    assert res_missing_base.exit_code == 2
    assert "not found" in res_missing_base.stdout

    res_bad_provider = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            "rag-policy-qa",
            "--prompt",
            "rag-policy-assistant",
            "--provider",
            "nonexistent",
            "--db-url",
            db_url,
        ],
    )
    assert res_bad_provider.exit_code == 1
    assert "Evaluation failed:" in res_bad_provider.stdout


def test_cli_run_config_rejects_malformed_suite_and_nan_threshold(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli_bad_suite.db'}"
    bad_yaml = tmp_path / "bad_suite.yaml"
    bad_yaml.write_text(
        "suites:\n"
        "  - not-a-mapping\n"
        "  - name: missing-keys\n"
        "  - name: bad-threshold\n"
        "    dataset: rag-policy-qa\n"
        "    prompt: rag-policy-assistant\n"
        "    min_pass_rate: nan\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app, ["run-config", str(bad_yaml), "--fail-on-regression", "--db-url", db_url]
    )
    assert res.exit_code == 1
    normalized = " ".join(res.stdout.split())
    assert "must be a mapping" in normalized
    assert "must be strings" in normalized
    assert "between 0.0 and 1.0" in normalized


def test_cli_run_config_rejects_bad_yaml_and_invalid_suite_types(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli_yaml_types.db'}"
    invalid_yaml = tmp_path / "broken.yaml"
    invalid_yaml.write_text("suites: [unclosed", encoding="utf-8")
    res_broken = runner.invoke(app, ["run-config", str(invalid_yaml), "--db-url", db_url])
    assert res_broken.exit_code == 2
    assert "Invalid YAML config" in res_broken.stdout

    bad_types = tmp_path / "bad_types.yaml"
    bad_types.write_text(
        "suites:\n"
        "  - name: bad-pv\n"
        "    dataset: rag-policy-qa\n"
        "    prompt: rag-policy-assistant\n"
        "    prompt_version: true\n"
        "  - name: bad-provider-type\n"
        "    dataset: rag-policy-qa\n"
        "    prompt: rag-policy-assistant\n"
        "    provider: null\n",
        encoding="utf-8",
    )
    res_types = runner.invoke(
        app, ["run-config", str(bad_types), "--fail-on-regression", "--db-url", db_url]
    )
    assert res_types.exit_code == 1
    norm = " ".join(res_types.stdout.split())
    assert "prompt_version" in norm
    assert "non-empty strings" in norm


def test_cli_run_rejects_empty_dataset(tmp_path: Path):
    from evalforge.db.models import Dataset
    from evalforge.db.session import get_session_factory, init_db

    db_url = f"sqlite:///{tmp_path / 'cli_empty_ds.db'}"
    assert runner.invoke(app, ["seed", "--db-url", db_url, "--no-runs"]).exit_code == 0
    init_db(db_url)
    with get_session_factory()() as db:
        db.add(Dataset(name="empty-ds", description="none", domain="general", tags=[]))
        db.commit()

    res = runner.invoke(
        app,
        ["run", "--dataset", "empty-ds", "--prompt", "rag-policy-assistant", "--db-url", db_url],
    )
    assert res.exit_code == 2
    assert "no test cases" in res.stdout


def test_cli_run_config_rejects_non_list_graders(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'cli_bad_graders.db'}"
    assert runner.invoke(app, ["seed", "--db-url", db_url, "--no-runs"]).exit_code == 0
    bad_yaml = tmp_path / "bad_graders.yaml"
    bad_yaml.write_text(
        "suites:\n"
        "  - name: bad-graders\n"
        "    dataset: rag-policy-qa\n"
        "    prompt: rag-policy-assistant\n"
        "    graders: 123\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app, ["run-config", str(bad_yaml), "--fail-on-regression", "--db-url", db_url]
    )
    assert res.exit_code == 1
    assert "list of objects" in " ".join(res.stdout.split())

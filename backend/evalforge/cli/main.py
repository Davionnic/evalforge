"""Typer + Rich CLI for running LLM evals, diffing runs, and gating CI/CD pipelines."""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path

import typer
import uvicorn
import yaml
from rich.console import Console, ConsoleDimensions
from rich.panel import Panel
from rich.table import Table
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from evalforge.db.models import Dataset, EvalResult, EvalRun, PromptTemplate
from evalforge.db.session import get_session_factory, init_db
from evalforge.engine.comparator import compare_runs
from evalforge.engine.runner import EvalRunner
from evalforge.engine.seed import seed_demo_data_sync
from evalforge.providers.base import ProviderError
from evalforge.schemas.runs import RunComparisonOut

app = typer.Typer(
    name="evalforge",
    help="EvalForge — LLM Evaluation, Benchmarking & Regression Testing CLI.",
    no_args_is_help=True,
)


class _CliConsole(Console):
    """Rich console that honours COLUMNS/LINES even when TERM=dumb.

    Rich treats TERM=dumb as a fixed 80x25 terminal and ignores COLUMNS, so tables
    in CI logs or dumb terminals were squeezed to 80 columns and truncated names
    with an ellipsis even when a wider COLUMNS was requested. Table layout reads
    ``console.size``, so ``size`` is overridden here; ``width`` and ``height``
    are derived from ``size`` by Rich.
    """

    @staticmethod
    def _env_dimension(name: str) -> int | None:
        raw = os.environ.get(name, "").strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        return None

    @property
    def size(self) -> ConsoleDimensions:
        base = super().size
        if not self.is_dumb_terminal or (self._width is not None and self._height is not None):
            return base
        width = self._env_dimension("COLUMNS") if self._width is None else None
        height = self._env_dimension("LINES") if self._height is None else None
        return ConsoleDimensions(
            width if width is not None else base.width,
            height if height is not None else base.height,
        )

    @size.setter
    def size(self, new_size: tuple[int, int]) -> None:
        self._width, self._height = new_size


console = _CliConsole()


def _validate_pass_rate(value: object, label: str = "--min-pass-rate") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number between 0.0 and 1.0.")
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number between 0.0 and 1.0.") from exc
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise ValueError(f"{label} must be a finite number between 0.0 and 1.0.")
    return parsed


def _write_comparison_report(path: Path, report: RunComparisonOut) -> None:
    """Write the same structured comparison as the API without overwriting files."""
    payload = report.model_dump_json(indent=2) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    except OSError as exc:
        console.print(f"Unable to write comparison report: {exc}", markup=False)
        raise typer.Exit(code=2) from exc
    console.print(f"Comparison report written to {path}", markup=False)


def _ensure_db(db_url: str | None = None) -> None:
    init_db(db_url)


@app.command()
def seed(
    db_url: str | None = typer.Option(None, "--db-url", help="Override SQLAlchemy database URL."),
    no_runs: bool = typer.Option(False, "--no-runs", help="Seed datasets/prompts only without running evals."),
) -> None:
    """Initialize database and populate realistic AI engineering benchmark suites."""
    _ensure_db(db_url)
    with get_session_factory()() as db:
        seeded = seed_demo_data_sync(db, run_initial_evals=not no_runs)
    if seeded:
        console.print("[green]Seeded demo datasets, prompts, and baseline evaluation runs.[/green]")
    else:
        console.print("[yellow]Database already contains data; skipped seeding.[/yellow]")


@app.command("list-runs")
def list_runs(
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum runs to display."),
    db_url: str | None = typer.Option(None, "--db-url", help="Override database URL."),
) -> None:
    """Display recent evaluation runs with pass rates, latency percentiles, and costs."""
    _ensure_db(db_url)
    with get_session_factory()() as db:
        runs = list(
            db.scalars(
                select(EvalRun)
                .options(selectinload(EvalRun.dataset), selectinload(EvalRun.prompt))
                .order_by(EvalRun.id.desc())
                .limit(limit)
            ).all()
        )

    table = Table(title="EvalForge Runs", show_lines=False)
    table.add_column("ID", style="cyan", justify="right")
    table.add_column("Run Name", style="bold")
    table.add_column("Dataset")
    table.add_column("Model")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("p95 (ms)", justify="right")
    table.add_column("Cost ($)", justify="right")

    for r in runs:
        pct = f"{r.pass_rate * 100:.1f}%"
        color = "green" if r.pass_rate >= 0.85 else "yellow" if r.pass_rate >= 0.6 else "red"
        table.add_row(
            str(r.id),
            r.name,
            r.dataset.name if r.dataset else "-",
            f"{r.provider}/{r.model}",
            f"[{color}]{pct}[/{color}] ({r.passed_cases}/{r.total_cases})",
            f"{r.avg_score:.3f}",
            f"{r.p95_latency_ms:.1f}",
            f"${r.total_cost_usd:.5f}",
        )
    console.print(table)


@app.command()
def run(
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset name."),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt template slug."),
    prompt_version: int | None = typer.Option(None, "--prompt-version", help="Specific prompt version (defaults to latest)."),
    provider: str = typer.Option("mock", "--provider", help="LLM provider: mock, openai, anthropic, gemini, ollama."),
    model: str = typer.Option("evalforge-frontier-v2", "--model", "-m", help="Model identifier."),
    name: str | None = typer.Option(None, "--name", help="Custom name for this evaluation run."),
    min_pass_rate: float | None = typer.Option(None, "--min-pass-rate", help="CI gate: fail with exit code 1 if pass rate < threshold (0..1)."),
    baseline_id: int | None = typer.Option(None, "--baseline-id", help="Compare against a baseline run ID after completion."),
    json_report: Path | None = typer.Option(None, "--json-report", dir_okay=False, help="Write comparison JSON to a new file (requires --baseline-id)."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit with code 1 if regressions vs baseline are detected."),
    db_url: str | None = typer.Option(None, "--db-url", help="Override database URL."),
) -> None:
    """Execute an evaluation run and optionally enforce CI pass-rate or regression gates."""
    if json_report is not None and baseline_id is None:
        console.print("[red]--json-report requires --baseline-id.[/red]")
        raise typer.Exit(code=2)
    if json_report is not None and json_report.exists():
        console.print("Comparison report destination already exists.", markup=False)
        raise typer.Exit(code=2)
    if min_pass_rate is not None:
        try:
            min_pass_rate = _validate_pass_rate(min_pass_rate)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from exc

    _ensure_db(db_url)
    with get_session_factory()() as db:
        ds = db.scalar(
            select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.name == dataset)
        )
        if not ds:
            console.print(f"[red]Dataset '{dataset}' not found.[/red]")
            raise typer.Exit(code=2)
        if not ds.cases:
            console.print(f"[red]Dataset '{dataset}' has no test cases.[/red]")
            raise typer.Exit(code=2)

        stmt = select(PromptTemplate).where(PromptTemplate.slug == prompt)
        if prompt_version is not None:
            stmt = stmt.where(PromptTemplate.version == prompt_version)
        else:
            stmt = stmt.order_by(PromptTemplate.version.desc())
        tmpl = db.scalar(stmt)
        if not tmpl:
            console.print(f"[red]Prompt '{prompt}' not found.[/red]")
            raise typer.Exit(code=2)

        if baseline_id is not None:
            baseline = db.scalar(select(EvalRun).where(EvalRun.id == baseline_id))
            if not baseline:
                console.print(f"[red]Baseline run #{baseline_id} was not found.[/red]")
                raise typer.Exit(code=2)
            if baseline.dataset_id != ds.id:
                console.print("[red]Cannot compare runs from different datasets.[/red]")
                raise typer.Exit(code=2)

        run_name = name or f"{dataset} · {model} (prompt v{tmpl.version})"
        runner = EvalRunner()
        try:
            eval_run = asyncio.run(
                runner.execute_run(
                    db,
                    name=run_name,
                    dataset=ds,
                    prompt=tmpl,
                    provider_name=provider,
                    model=model,
                )
            )
        except (ValueError, ProviderError) as exc:
            console.print(f"[red]Evaluation failed: {exc}[/red]")
            raise typer.Exit(code=1) from exc

        console.print(
            Panel.fit(
                f"[bold]Run #{eval_run.id}[/bold] — {eval_run.name}\n"
                f"Pass Rate: [bold]{eval_run.pass_rate * 100:.1f}%[/bold] "
                f"({eval_run.passed_cases}/{eval_run.total_cases})  |  "
                f"Avg Score: {eval_run.avg_score:.3f}  |  "
                f"p95 Latency: {eval_run.p95_latency_ms:.1f}ms  |  "
                f"Cost: ${eval_run.total_cost_usd:.6f}",
                title="Evaluation Complete",
            )
        )

        if min_pass_rate is not None and eval_run.pass_rate < min_pass_rate:
            if json_report is not None and baseline_id is not None:
                _print_diff_and_gate(db, baseline_id, eval_run.id, False, json_report)
            console.print(
                f"[red]CI Gate Failed: pass rate {eval_run.pass_rate:.2%} "
                f"< required {min_pass_rate:.2%}.[/red]"
            )
            raise typer.Exit(code=1)

        if baseline_id is not None:
            _print_diff_and_gate(db, baseline_id, eval_run.id, fail_on_regression, json_report)


@app.command("run-config")
def run_config(
    config_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to evalforge YAML config."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 1 if min_pass_rate fails."),
    db_url: str | None = typer.Option(None, "--db-url", help="Override database URL."),
) -> None:
    """Run a declarative YAML evaluation suite (ideal for GitHub Actions CI)."""
    _ensure_db(db_url)
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        console.print(f"[red]Invalid YAML config: {exc}[/red]")
        raise typer.Exit(code=2) from exc
    if not isinstance(cfg, dict):
        console.print("[red]YAML config must be a mapping containing 'suites'.[/red]")
        raise typer.Exit(code=2)
    suites = cfg.get("suites", [])
    if not isinstance(suites, list) or not suites:
        console.print("[red]No 'suites' defined in YAML config.[/red]")
        raise typer.Exit(code=2)

    any_failed = False
    with get_session_factory()() as db:
        seed_demo_data_sync(db, run_initial_evals=False)
        runner = EvalRunner()
        for idx, suite in enumerate(suites, start=1):
            if not isinstance(suite, dict):
                console.print(f"[red]Suite #{idx} must be a mapping.[/red]")
                any_failed = True
                continue
            suite_dataset = suite.get("dataset")
            suite_prompt = suite.get("prompt")
            suite_label = suite.get("name", f"suite #{idx}")
            if not isinstance(suite_dataset, str) or not isinstance(suite_prompt, str):
                console.print(
                    f"[red]Skipping suite '{suite_label}': 'dataset' and 'prompt' must be strings.[/red]"
                )
                any_failed = True
                continue
            try:
                threshold = _validate_pass_rate(
                    suite.get("min_pass_rate", 0.0), label="min_pass_rate"
                )
            except ValueError as exc:
                console.print(f"[red]Suite '{suite_label}' failed: {exc}[/red]")
                any_failed = True
                continue
            ds = db.scalar(
                select(Dataset)
                .options(selectinload(Dataset.cases))
                .where(Dataset.name == suite_dataset)
            )
            prompt_stmt = select(PromptTemplate).where(PromptTemplate.slug == suite_prompt)
            suite_pv = suite.get("prompt_version")
            if suite_pv is not None:
                if isinstance(suite_pv, bool) or not isinstance(suite_pv, int) or suite_pv < 1:
                    console.print(
                        f"[red]Skipping suite '{suite_label}': 'prompt_version' must be a positive integer.[/red]"
                    )
                    any_failed = True
                    continue
                prompt_stmt = prompt_stmt.where(PromptTemplate.version == suite_pv)
            else:
                prompt_stmt = prompt_stmt.order_by(PromptTemplate.version.desc())
            tmpl = db.scalar(prompt_stmt)
            if not ds or not tmpl:
                console.print(f"[red]Skipping suite '{suite_label}': dataset/prompt missing.[/red]")
                any_failed = True
                continue
            if not ds.cases:
                console.print(f"[red]Skipping suite '{suite_label}': dataset has no test cases.[/red]")
                any_failed = True
                continue

            suite_name = suite.get("name", f"{ds.name} CI")
            suite_provider = suite.get("provider", "mock")
            suite_model = suite.get("model", "evalforge-frontier-v2")
            if not all(isinstance(v, str) and v.strip() for v in (suite_name, suite_provider, suite_model)):
                console.print(
                    f"[red]Skipping suite '{suite_label}': 'name', 'provider', and 'model' must be non-empty strings.[/red]"
                )
                any_failed = True
                continue

            suite_graders = suite.get("graders")
            if suite_graders is not None and (
                not isinstance(suite_graders, list)
                or not all(isinstance(g, dict) for g in suite_graders)
            ):
                console.print(
                    f"[red]Skipping suite '{suite_label}': 'graders' must be a list of objects.[/red]"
                )
                any_failed = True
                continue

            try:
                eval_run = asyncio.run(
                    runner.execute_run(
                        db,
                        name=suite_name,
                        dataset=ds,
                        prompt=tmpl,
                        provider_name=suite_provider,
                        model=suite_model,
                        grader_configs=suite_graders,
                    )
                )
            except (ValueError, ProviderError) as exc:
                console.print(f"[red]Suite '{suite.get('name', ds.name)}' failed: {exc}[/red]")
                any_failed = True
                continue
            ok = eval_run.pass_rate >= threshold
            badge = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            console.print(
                f"{badge}  {eval_run.name}: {eval_run.pass_rate * 100:.1f}% "
                f"(threshold {threshold * 100:.1f}%) | p95={eval_run.p95_latency_ms:.1f}ms"
            )
            if not ok:
                any_failed = True

    if any_failed and fail_on_regression:
        raise typer.Exit(code=1)


@app.command()
def diff(
    baseline_id: int = typer.Argument(..., help="Baseline run ID."),
    candidate_id: int = typer.Argument(..., help="Candidate run ID."),
    json_report: Path | None = typer.Option(None, "--json-report", dir_okay=False, help="Write comparison JSON to a new file."),
    fail_on_regression: bool = typer.Option(False, "--fail-on-regression", help="Exit 1 when regressions exist."),
    db_url: str | None = typer.Option(None, "--db-url", help="Override database URL."),
) -> None:
    """Compare a baseline run against a candidate run and highlight regressions."""
    _ensure_db(db_url)
    with get_session_factory()() as db:
        _print_diff_and_gate(db, baseline_id, candidate_id, fail_on_regression, json_report)


def _print_diff_and_gate(
    db,
    baseline_id: int,
    candidate_id: int,
    fail_on_regression: bool,
    json_report: Path | None = None,
) -> None:
    def _load(run_id: int) -> EvalRun | None:
        return db.scalar(
            select(EvalRun)
            .options(
                selectinload(EvalRun.dataset),
                selectinload(EvalRun.prompt),
                selectinload(EvalRun.results).selectinload(EvalResult.test_case),
            )
            .where(EvalRun.id == run_id)
        )

    baseline = _load(baseline_id)
    candidate = _load(candidate_id)
    if not baseline or not candidate:
        console.print("[red]One or both run IDs were not found.[/red]")
        raise typer.Exit(code=2)
    if baseline.dataset_id != candidate.dataset_id:
        console.print("[red]Cannot compare runs from different datasets.[/red]")
        raise typer.Exit(code=2)

    report = compare_runs(baseline, candidate)
    if json_report is not None:
        _write_comparison_report(json_report, report)

    table = Table(title=f"Diff: Run #{baseline_id} → Run #{candidate_id}")
    table.add_column("Test Case", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Status")

    status_styles = {
        "regression": "[red]REGRESSION[/red]",
        "improvement": "[green]IMPROVED[/green]",
        "unchanged_pass": "[dim]PASS[/dim]",
        "unchanged_fail": "[yellow]STILL FAIL[/yellow]",
    }
    for d in report.case_diffs:
        sign = "+" if d.score_delta >= 0 else ""
        table.add_row(
            d.test_case_name,
            f"{d.baseline_score:.2f}",
            f"{d.candidate_score:.2f}",
            f"{sign}{d.score_delta:.2f}",
            status_styles.get(d.status, d.status),
        )
    console.print(table)
    console.print(
        f"Pass Rate Delta: {report.pass_rate_delta:+.1%} | "
        f"Regressions: {report.regressions_count} | "
        f"Improvements: {report.improvements_count}"
    )

    console.print(
        f"Coverage: {len(report.case_diffs)} shared | "
        f"{len(report.missing_candidate_case_ids)} missing from candidate | "
        f"{len(report.added_candidate_case_ids)} added in candidate"
    )
    if report.missing_candidate_case_ids:
        console.print(f"Missing case IDs: {report.missing_candidate_case_ids}", markup=False)
    if report.added_candidate_case_ids:
        console.print(f"Added case IDs: {report.added_candidate_case_ids}", markup=False)
    if not report.baseline_complete or not report.candidate_complete:
        console.print("[red]One or both runs have incomplete result coverage.[/red]")

    if fail_on_regression and report.has_regression:
        console.print("[red]Regression detected — failing CI gate.[/red]")
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the EvalForge FastAPI backend server."""
    uvicorn.run("evalforge.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()

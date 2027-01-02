"""Tests for prompt rendering, async evaluation runner, seeding, and run comparison."""

from __future__ import annotations

from datetime import UTC

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from evalforge.db.models import Dataset, EvalResult, EvalRun, PromptTemplate
from evalforge.engine.comparator import compare_runs
from evalforge.engine.runner import EvalRunner, compute_percentile
from evalforge.engine.seed import seed_demo_data
from evalforge.engine.template import extract_variables, render_template


def test_template_extraction_preserves_json_braces():
    tmpl = 'Return JSON {"answer": "..."} for {{ question }} using {{ context }}.'
    assert extract_variables(tmpl) == ["context", "question"]

    rendered, missing = render_template(tmpl, {"question": "What is SLA?"})
    assert "What is SLA?" in rendered
    assert '{"answer": "..."}' in rendered
    assert missing == ["context"]


def test_render_template_handles_none_inputs():
    assert render_template(None, None) == ("", [])  # type: ignore[arg-type]
    assert render_template("hi {{ a }}", None) == ("hi {{ a }}", ["a"])  # type: ignore[arg-type]


def test_percentile_computation():
    assert compute_percentile([], 95) == 0.0
    assert compute_percentile([100.0], 95) == 100.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0


@pytest.mark.asyncio
async def test_runner_and_regression_comparator(db_session: Session):
    seeded = await seed_demo_data(db_session, run_initial_evals=False)
    assert seeded is True

    ds = db_session.scalar(
        select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.name == "rag-policy-qa")
    )
    p_v1 = db_session.scalar(
        select(PromptTemplate).where(
            PromptTemplate.slug == "rag-policy-assistant", PromptTemplate.version == 1
        )
    )
    p_v2 = db_session.scalar(
        select(PromptTemplate).where(
            PromptTemplate.slug == "rag-policy-assistant", PromptTemplate.version == 2
        )
    )
    assert ds is not None and p_v1 is not None and p_v2 is not None

    runner = EvalRunner()
    baseline = await runner.execute_run(
        db_session,
        name="Baseline legacy",
        dataset=ds,
        prompt=p_v1,
        provider_name="mock",
        model="evalforge-legacy-v1",
    )
    candidate = await runner.execute_run(
        db_session,
        name="Candidate frontier",
        dataset=ds,
        prompt=p_v2,
        provider_name="mock",
        model="evalforge-frontier-v2",
    )

    assert baseline.status == "completed"
    assert candidate.status == "completed"
    assert candidate.pass_rate >= baseline.pass_rate
    assert candidate.total_cases == len(ds.cases)
    assert candidate.p95_latency_ms >= candidate.p50_latency_ms

    # Reload with results + test cases for comparator
    def _load(run_id: int) -> EvalRun:
        run = db_session.scalar(
            select(EvalRun)
            .options(
                selectinload(EvalRun.dataset),
                selectinload(EvalRun.prompt),
                selectinload(EvalRun.results).selectinload(EvalResult.test_case),
            )
            .where(EvalRun.id == run_id)
        )
        assert run is not None
        return run

    forward_diff = compare_runs(_load(baseline.id), _load(candidate.id))
    assert forward_diff.pass_rate_delta >= 0.0
    assert len(forward_diff.case_diffs) == len(ds.cases)

    # Reverse comparison (frontier -> legacy) should detect regressions
    reverse_diff = compare_runs(_load(candidate.id), _load(baseline.id))
    assert reverse_diff.has_regression is True
    assert reverse_diff.regressions_count >= 1


def test_mock_provider_handles_boolean_subschema_properties():
    from evalforge.providers.base import GenerationRequest
    from evalforge.providers.mock_provider import MockLLMProvider

    provider = MockLLMProvider()
    req = GenerationRequest(
        model="evalforge-frontier-v2",
        system_prompt="Return JSON.",
        user_prompt="Extract fields.",
        metadata={
            "expected_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "extra": True, "denied": False},
            }
        },
    )
    import asyncio
    import json

    resp = asyncio.run(provider.generate(req))
    parsed = json.loads(resp.content)
    assert isinstance(parsed, dict)
    assert "name" in parsed
    assert "extra" in parsed
    assert "denied" not in parsed


def test_compare_runs_flags_score_drop_on_still_passing_case():
    from datetime import datetime
    from types import SimpleNamespace

    now = datetime.now(UTC)

    def _make_run(run_id: int, results: list[object]) -> EvalRun:
        return SimpleNamespace(
            id=run_id,
            name=f"run-{run_id}",
            dataset_id=1,
            dataset=SimpleNamespace(name="ds"),
            prompt_id=1,
            prompt=SimpleNamespace(name="p", version=1),
            provider="mock",
            model="m",
            temperature=0.0,
            max_tokens=100,
            grader_configs=[],
            status="completed",
            total_cases=len(results),
            passed_cases=sum(1 for r in results if r.passed),
            pass_rate=sum(1 for r in results if r.passed) / len(results),
            avg_score=sum(r.overall_score for r in results) / len(results),
            avg_latency_ms=10.0,
            p50_latency_ms=10.0,
            p95_latency_ms=10.0,
            total_prompt_tokens=10,
            total_completion_tokens=10,
            total_cost_usd=0.0,
            error_message=None,
            created_at=now,
            completed_at=now,
            results=results,
        )

    def _make_res(tc_id: int, passed: bool, score: float) -> object:
        return SimpleNamespace(
            test_case_id=tc_id,
            test_case=SimpleNamespace(name=f"tc-{tc_id}", expected_output="ok"),
            actual_output="ok",
            passed=passed,
            overall_score=score,
            latency_ms=10.0,
        )

    # Case 1: both pass, but score dropped by 0.24 (> 0.05 tolerance) -> regression
    # Case 2: fail -> pass even with negative score delta -> improvement
    baseline = _make_run(1, [_make_res(1, True, 1.0), _make_res(2, False, 0.8)])
    candidate = _make_run(2, [_make_res(1, True, 0.76), _make_res(2, True, 0.7)])

    diff = compare_runs(baseline, candidate)
    by_id = {d.test_case_id: d for d in diff.case_diffs}
    assert by_id[1].status == "regression"
    assert by_id[2].status == "improvement"
    assert diff.regressions_count == 1
    assert diff.improvements_count == 1
    assert diff.has_regression is True


@pytest.mark.asyncio
async def test_runner_rolls_back_session_and_marks_run_failed_on_commit_error(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    await seed_demo_data(db_session, run_initial_evals=False)
    ds = db_session.scalar(
        select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.name == "rag-policy-qa")
    )
    prompt = db_session.scalar(
        select(PromptTemplate).where(PromptTemplate.slug == "rag-policy-assistant").order_by(PromptTemplate.version.desc())
    )
    assert ds is not None and prompt is not None

    real_commit = db_session.commit
    calls = {"n": 0}

    def flaky_commit():
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated commit failure")
        return real_commit()

    monkeypatch.setattr(db_session, "commit", flaky_commit)
    runner = EvalRunner()
    with pytest.raises(RuntimeError, match="simulated commit failure"):
        await runner.execute_run(
            db_session,
            name="Fail on final commit",
            dataset=ds,
            prompt=prompt,
            provider_name="mock",
            model="evalforge-frontier-v2",
        )

    failed_run = db_session.scalar(select(EvalRun).where(EvalRun.name == "Fail on final commit"))
    assert failed_run is not None
    assert failed_run.status == "failed"
    assert "simulated commit failure" in (failed_run.error_message or "")

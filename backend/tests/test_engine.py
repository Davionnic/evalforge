"""Tests for prompt rendering, async evaluation runner, seeding, and run comparison."""

from __future__ import annotations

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

"""Side-by-side evaluation run diffing and regression detection."""

from __future__ import annotations

from evalforge.db.models import EvalRun
from evalforge.schemas.runs import CaseDiff, EvalRunSummary, RunComparisonOut


def summarize_run(run: EvalRun) -> EvalRunSummary:
    """Convert an EvalRun ORM instance into an EvalRunSummary schema."""
    return EvalRunSummary(
        id=run.id,
        name=run.name,
        dataset_id=run.dataset_id,
        dataset_name=run.dataset.name if run.dataset else "",
        prompt_id=run.prompt_id,
        prompt_name=run.prompt.name if run.prompt else "",
        prompt_version=run.prompt.version if run.prompt else 1,
        provider=run.provider,
        model=run.model,
        temperature=run.temperature,
        max_tokens=run.max_tokens,
        grader_configs=run.grader_configs,
        status=run.status,
        total_cases=run.total_cases,
        passed_cases=run.passed_cases,
        pass_rate=run.pass_rate,
        avg_score=run.avg_score,
        avg_latency_ms=run.avg_latency_ms,
        p50_latency_ms=run.p50_latency_ms,
        p95_latency_ms=run.p95_latency_ms,
        total_prompt_tokens=run.total_prompt_tokens,
        total_completion_tokens=run.total_completion_tokens,
        total_cost_usd=run.total_cost_usd,
        error_message=run.error_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )


def compare_runs(
    baseline: EvalRun,
    candidate: EvalRun,
    *,
    score_regression_tolerance: float = 0.05,
) -> RunComparisonOut:
    """Compare two evaluation runs over shared test cases and flag regressions.

    A test case is marked as ``regression`` when:
    - It passed in ``baseline`` and failed in ``candidate``, OR
    - Its score dropped by more than ``score_regression_tolerance`` while not improving pass status.
    """
    baseline_by_case = {r.test_case_id: r for r in baseline.results}
    candidate_by_case = {r.test_case_id: r for r in candidate.results}
    shared_ids = sorted(set(baseline_by_case) & set(candidate_by_case))
    missing_ids = sorted(set(baseline_by_case) - set(candidate_by_case))
    added_ids = sorted(set(candidate_by_case) - set(baseline_by_case))
    baseline_complete = (
        baseline.status == "completed"
        and len(baseline.results) == len(baseline_by_case) == baseline.total_cases > 0
    )
    candidate_complete = (
        candidate.status == "completed"
        and len(candidate.results) == len(candidate_by_case) == candidate.total_cases > 0
    )

    case_diffs: list[CaseDiff] = []
    regressions = 0
    improvements = 0
    unchanged_pass = 0
    unchanged_fail = 0

    for case_id in shared_ids:
        b = baseline_by_case[case_id]
        c = candidate_by_case[case_id]
        delta = round(c.overall_score - b.overall_score, 4)

        if (b.passed and not c.passed) or (
            delta < -score_regression_tolerance and (b.passed or not c.passed)
        ):
            status = "regression"
            regressions += 1
        elif (not b.passed and c.passed) or (delta > score_regression_tolerance and c.passed):
            status = "improvement"
            improvements += 1
        elif c.passed:
            status = "unchanged_pass"
            unchanged_pass += 1
        else:
            status = "unchanged_fail"
            unchanged_fail += 1

        tc = c.test_case or b.test_case
        case_diffs.append(
            CaseDiff(
                test_case_id=case_id,
                test_case_name=tc.name if tc else f"Case #{case_id}",
                expected_output=tc.expected_output if tc else None,
                baseline_output=b.actual_output,
                candidate_output=c.actual_output,
                baseline_passed=b.passed,
                candidate_passed=c.passed,
                baseline_score=b.overall_score,
                candidate_score=c.overall_score,
                score_delta=delta,
                baseline_latency_ms=b.latency_ms,
                candidate_latency_ms=c.latency_ms,
                status=status,
            )
        )

    # Sort regressions first, then improvements, then unchanged failures, then passes
    order = {"regression": 0, "improvement": 1, "unchanged_fail": 2, "unchanged_pass": 3}
    case_diffs.sort(key=lambda d: (order.get(d.status, 9), d.score_delta))

    pass_rate_delta = round(candidate.pass_rate - baseline.pass_rate, 4)
    avg_score_delta = round(candidate.avg_score - baseline.avg_score, 4)
    avg_latency_delta = round(candidate.avg_latency_ms - baseline.avg_latency_ms, 2)
    p95_latency_delta = round(candidate.p95_latency_ms - baseline.p95_latency_ms, 2)
    cost_delta = round(candidate.total_cost_usd - baseline.total_cost_usd, 6)

    # A missing or incomplete run cannot establish a non-regression. New
    # candidate-only cases are reported, but do not on their own block the gate.
    has_regression = (
        regressions > 0
        or pass_rate_delta < -0.001
        or bool(missing_ids)
        or not baseline_complete
        or not candidate_complete
    )

    return RunComparisonOut(
        baseline=summarize_run(baseline),
        candidate=summarize_run(candidate),
        pass_rate_delta=pass_rate_delta,
        avg_score_delta=avg_score_delta,
        avg_latency_delta_ms=avg_latency_delta,
        p95_latency_delta_ms=p95_latency_delta,
        cost_delta_usd=cost_delta,
        regressions_count=regressions,
        improvements_count=improvements,
        unchanged_pass_count=unchanged_pass,
        unchanged_fail_count=unchanged_fail,
        has_regression=has_regression,
        missing_candidate_case_ids=missing_ids,
        added_candidate_case_ids=added_ids,
        baseline_complete=baseline_complete,
        candidate_complete=candidate_complete,
        case_diffs=case_diffs,
    )

"""REST endpoints for executing evaluation runs, inspecting traces, and comparing runs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from evalforge.db.models import Dataset, EvalResult, EvalRun, PromptTemplate
from evalforge.db.session import get_db
from evalforge.engine.comparator import compare_runs, summarize_run
from evalforge.engine.runner import EvalRunner
from evalforge.providers.base import ProviderError
from evalforge.schemas.runs import (
    EvalResultOut,
    EvalRunCreate,
    EvalRunDetail,
    EvalRunSummary,
    GraderScoreOut,
    RunComparisonOut,
)

router = APIRouter(prefix="/runs", tags=["runs"])


def _to_detail(run: EvalRun) -> EvalRunDetail:
    summary = summarize_run(run)
    results = [
        EvalResultOut(
            id=r.id,
            run_id=r.run_id,
            test_case_id=r.test_case_id,
            test_case_name=r.test_case.name if r.test_case else f"Case #{r.test_case_id}",
            expected_output=r.test_case.expected_output if r.test_case else None,
            rendered_prompt=r.rendered_prompt,
            actual_output=r.actual_output,
            passed=r.passed,
            overall_score=r.overall_score,
            grader_scores=[GraderScoreOut(**gs) for gs in (r.grader_scores or [])],
            latency_ms=r.latency_ms,
            prompt_tokens=r.prompt_tokens,
            completion_tokens=r.completion_tokens,
            cost_usd=r.cost_usd,
            error=r.error,
            created_at=r.created_at,
        )
        for r in run.results
    ]
    return EvalRunDetail(**summary.model_dump(), results=results)


@router.get("", response_model=list[EvalRunSummary])
def list_runs(
    dataset_id: int | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[EvalRunSummary]:
    stmt = (
        select(EvalRun)
        .options(selectinload(EvalRun.dataset), selectinload(EvalRun.prompt))
        .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        .limit(limit)
    )
    if dataset_id is not None:
        stmt = stmt.where(EvalRun.dataset_id == dataset_id)
    runs = db.scalars(stmt).all()
    return [summarize_run(r) for r in runs]


@router.get("/compare", response_model=RunComparisonOut)
def compare_eval_runs(
    baseline_id: int = Query(..., description="Baseline run ID"),
    candidate_id: int = Query(..., description="Candidate run ID"),
    db: Session = Depends(get_db),
) -> RunComparisonOut:
    def _load(run_id: int) -> EvalRun:
        stmt = (
            select(EvalRun)
            .options(
                selectinload(EvalRun.dataset),
                selectinload(EvalRun.prompt),
                selectinload(EvalRun.results).selectinload(EvalResult.test_case),
            )
            .where(EvalRun.id == run_id)
        )
        run = db.scalar(stmt)
        if not run:
            raise HTTPException(status_code=404, detail=f"Evaluation run #{run_id} not found.")
        return run

    baseline = _load(baseline_id)
    candidate = _load(candidate_id)
    if baseline.dataset_id != candidate.dataset_id:
        raise HTTPException(
            status_code=400,
            detail="Baseline and candidate runs must evaluate the same dataset to compare.",
        )
    return compare_runs(baseline, candidate)


@router.post("", response_model=EvalRunDetail, status_code=status.HTTP_201_CREATED)
async def create_and_execute_run(
    payload: EvalRunCreate, db: Session = Depends(get_db)
) -> EvalRunDetail:
    dataset = db.scalar(
        select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.id == payload.dataset_id)
    )
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not dataset.cases:
        raise HTTPException(status_code=400, detail="Dataset contains no test cases.")

    prompt = db.get(PromptTemplate, payload.prompt_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt template not found.")

    runner = EvalRunner()
    try:
        run = await runner.execute_run(
            db,
            name=payload.name,
            dataset=dataset,
            prompt=prompt,
            provider_name=payload.provider,
            model=payload.model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            grader_configs=[g.model_dump() for g in payload.graders] if payload.graders else None,
            concurrency=payload.concurrency,
        )
    except (ValueError, ProviderError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    loaded = db.scalar(
        select(EvalRun)
        .options(
            selectinload(EvalRun.dataset),
            selectinload(EvalRun.prompt),
            selectinload(EvalRun.results).selectinload(EvalResult.test_case),
        )
        .where(EvalRun.id == run.id)
    )
    assert loaded is not None
    return _to_detail(loaded)


@router.get("/{run_id}", response_model=EvalRunDetail)
def get_run(run_id: int, db: Session = Depends(get_db)) -> EvalRunDetail:
    stmt = (
        select(EvalRun)
        .options(
            selectinload(EvalRun.dataset),
            selectinload(EvalRun.prompt),
            selectinload(EvalRun.results).selectinload(EvalResult.test_case),
        )
        .where(EvalRun.id == run_id)
    )
    run = db.scalar(stmt)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return _to_detail(run)


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_run(run_id: int, db: Session = Depends(get_db)) -> None:
    run = db.get(EvalRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    db.delete(run)
    db.commit()

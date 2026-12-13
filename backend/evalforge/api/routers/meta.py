"""Metadata catalog and dashboard analytics endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from evalforge.db.models import Dataset, EvalRun, PromptTemplate, TestCase
from evalforge.db.session import get_db
from evalforge.engine.comparator import summarize_run
from evalforge.graders.registry import list_grader_catalog
from evalforge.providers.registry import list_provider_catalog
from evalforge.schemas.runs import DashboardOverview

router = APIRouter(prefix="/meta", tags=["meta"])


@router.get("/providers")
def get_providers() -> list[dict[str, Any]]:
    return list_provider_catalog()


@router.get("/graders")
def get_graders() -> list[dict[str, Any]]:
    return list_grader_catalog()


@router.get("/overview", response_model=DashboardOverview)
def get_overview(db: Session = Depends(get_db)) -> DashboardOverview:
    total_datasets = db.scalar(select(func.count(Dataset.id))) or 0
    total_cases = db.scalar(select(func.count(TestCase.id))) or 0
    total_prompts = db.scalar(select(func.count(PromptTemplate.id))) or 0

    runs = list(
        db.scalars(
            select(EvalRun)
            .options(selectinload(EvalRun.dataset), selectinload(EvalRun.prompt))
            .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        ).all()
    )

    completed = [r for r in runs if r.status == "completed"]
    avg_pass_rate = (
        round(sum(r.pass_rate for r in completed) / len(completed), 4) if completed else 0.0
    )
    total_cost = round(sum(r.total_cost_usd for r in completed), 6)
    avg_p95 = (
        round(sum(r.p95_latency_ms for r in completed) / len(completed), 2) if completed else 0.0
    )

    trend = [
        {
            "run_id": r.id,
            "name": r.name,
            "model": r.model,
            "dataset": r.dataset.name if r.dataset else "",
            "pass_rate": round(r.pass_rate * 100.0, 1),
            "avg_score": round(r.avg_score * 100.0, 1),
            "p95_latency_ms": r.p95_latency_ms,
            "cost_usd": r.total_cost_usd,
        }
        for r in reversed(completed[:12])
    ]

    return DashboardOverview(
        total_datasets=total_datasets,
        total_test_cases=total_cases,
        total_prompts=total_prompts,
        total_runs=len(runs),
        avg_pass_rate=avg_pass_rate,
        total_cost_usd=total_cost,
        avg_p95_latency_ms=avg_p95,
        recent_runs=[summarize_run(r) for r in runs[:8]],
        pass_rate_trend=trend,
    )

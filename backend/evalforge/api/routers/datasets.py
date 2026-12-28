"""REST endpoints for evaluation datasets, test cases, and JSONL import/export."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from evalforge.db.models import Dataset, TestCase
from evalforge.db.session import get_db
from evalforge.schemas.datasets import (
    DatasetCreate,
    DatasetDetail,
    DatasetSummary,
    JsonlImportRequest,
    JsonlImportResponse,
    TestCaseCreate,
    TestCaseOut,
)

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _to_summary(ds: Dataset) -> DatasetSummary:
    return DatasetSummary(
        id=ds.id,
        name=ds.name,
        description=ds.description,
        domain=ds.domain,
        tags=ds.tags,
        case_count=len(ds.cases),
        created_at=ds.created_at,
        updated_at=ds.updated_at,
    )


@router.get("", response_model=list[DatasetSummary])
def list_datasets(db: Session = Depends(get_db)) -> list[DatasetSummary]:
    stmt = select(Dataset).options(selectinload(Dataset.cases)).order_by(Dataset.created_at.desc())
    datasets = db.scalars(stmt).all()
    return [_to_summary(ds) for ds in datasets]


@router.post("", response_model=DatasetDetail, status_code=status.HTTP_201_CREATED)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)) -> DatasetDetail:
    exists = db.scalar(select(Dataset).where(Dataset.name == payload.name))
    if exists:
        raise HTTPException(status_code=409, detail=f"Dataset '{payload.name}' already exists.")

    ds = Dataset(
        name=payload.name,
        description=payload.description,
        domain=payload.domain,
        tags=payload.tags,
    )
    db.add(ds)
    db.flush()

    for case in payload.cases:
        db.add(
            TestCase(
                dataset_id=ds.id,
                name=case.name,
                input_vars=case.input_vars,
                expected_output=case.expected_output,
                expected_schema=case.expected_schema,
                context=case.context,
                metadata_json=case.metadata_json,
            )
        )

    db.commit()
    db.refresh(ds)
    return DatasetDetail(
        **_to_summary(ds).model_dump(),
        cases=[TestCaseOut.model_validate(c) for c in ds.cases],
    )


@router.get("/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)) -> DatasetDetail:
    stmt = select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.id == dataset_id)
    ds = db.scalar(stmt)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return DatasetDetail(
        **_to_summary(ds).model_dump(),
        cases=[TestCaseOut.model_validate(c) for c in ds.cases],
    )


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)) -> None:
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    db.delete(ds)
    db.commit()


@router.post("/{dataset_id}/cases", response_model=TestCaseOut, status_code=status.HTTP_201_CREATED)
def add_test_case(
    dataset_id: int, payload: TestCaseCreate, db: Session = Depends(get_db)
) -> TestCaseOut:
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    tc = TestCase(
        dataset_id=dataset_id,
        name=payload.name,
        input_vars=payload.input_vars,
        expected_output=payload.expected_output,
        expected_schema=payload.expected_schema,
        context=payload.context,
        metadata_json=payload.metadata_json,
    )
    db.add(tc)
    db.commit()
    db.refresh(tc)
    return TestCaseOut.model_validate(tc)


@router.delete("/{dataset_id}/cases/{case_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_test_case(dataset_id: int, case_id: int, db: Session = Depends(get_db)) -> None:
    tc = db.scalar(
        select(TestCase).where(TestCase.id == case_id, TestCase.dataset_id == dataset_id)
    )
    if not tc:
        raise HTTPException(status_code=404, detail="Test case not found.")
    db.delete(tc)
    db.commit()


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


@router.post("/{dataset_id}/import-jsonl", response_model=JsonlImportResponse)
def import_jsonl(
    dataset_id: int, payload: JsonlImportRequest, db: Session = Depends(get_db)
) -> JsonlImportResponse:
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    created: list[TestCase] = []
    for idx, line in enumerate(payload.jsonl_content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            msg = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
            raise HTTPException(
                status_code=422, detail=f"Invalid JSON on line {idx}: {msg}"
            ) from exc

        if not isinstance(row, dict):
            raise HTTPException(status_code=422, detail=f"Line {idx} must be a JSON object.")

        input_vars = row.get("input_vars") if "input_vars" in row else row.get("input", {})
        if input_vars is None:
            input_vars = {}
        if not isinstance(input_vars, dict):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'input_vars' must be a JSON object."
            )

        metadata_json = (
            row.get("metadata") if "metadata" in row else row.get("metadata_json", {})
        )
        if metadata_json is None:
            metadata_json = {}
        if not isinstance(metadata_json, dict):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'metadata' must be a JSON object."
            )

        expected_output = (
            row["expected_output"] if "expected_output" in row else row.get("expected")
        )
        if expected_output is not None and not isinstance(expected_output, str):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'expected_output' must be a string or null."
            )
        expected_schema = row.get("expected_schema")
        if expected_schema is not None and not isinstance(expected_schema, dict):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'expected_schema' must be a JSON object or null."
            )
        context = row.get("context")
        if context is not None and not isinstance(context, str):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'context' must be a string or null."
            )
        raw_name = row.get("name")
        if raw_name is not None and not isinstance(raw_name, str):
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'name' must be a string or null."
            )
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if len(name) > 200:
            raise HTTPException(
                status_code=422, detail=f"Line {idx}: 'name' must be at most 200 characters."
            )
        tc = TestCase(
            dataset_id=dataset_id,
            name=name or f"Imported Case #{idx}",
            input_vars=input_vars,
            expected_output=expected_output,
            expected_schema=expected_schema,
            context=context,
            metadata_json=metadata_json,
        )
        db.add(tc)
        created.append(tc)

    db.commit()
    for tc in created:
        db.refresh(tc)

    return JsonlImportResponse(
        imported_count=len(created),
        cases=[TestCaseOut.model_validate(c) for c in created],
    )


@router.get("/{dataset_id}/export-jsonl")
def export_jsonl(dataset_id: int, db: Session = Depends(get_db)) -> Response:
    stmt = select(Dataset).options(selectinload(Dataset.cases)).where(Dataset.id == dataset_id)
    ds = db.scalar(stmt)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    lines = [
        json.dumps(
            {
                "name": c.name,
                "input_vars": c.input_vars,
                "expected_output": c.expected_output,
                "expected_schema": c.expected_schema,
                "context": c.context,
                "metadata": c.metadata_json,
            },
            allow_nan=False,
        )
        for c in ds.cases
    ]
    content = "\n".join(lines) + "\n" if lines else ""
    return Response(content=content, media_type="application/x-ndjson")

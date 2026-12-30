"""Schemas for evaluation datasets and test cases."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _assert_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float values (NaN, Infinity) are not allowed.")
    if isinstance(value, dict):
        for v in value.values():
            _assert_finite(v)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(item)
    return value


class TestCaseCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    input_vars: dict[str, Any] = Field(default_factory=dict)
    expected_output: str | None = None
    expected_schema: dict[str, Any] | None = None
    context: str | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input_vars", "expected_schema", "metadata_json")
    @classmethod
    def _reject_non_finite_floats(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            _assert_finite(value)
        return value


class TestCaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    name: str
    input_vars: dict[str, Any]
    expected_output: str | None
    expected_schema: dict[str, Any] | None
    context: str | None
    metadata_json: dict[str, Any]
    created_at: datetime


class DatasetCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=200)
    description: str = ""
    domain: str = "general"
    tags: list[str] = Field(default_factory=list)
    cases: list[TestCaseCreate] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: str
    domain: str
    tags: list[str]
    case_count: int = 0
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetSummary):
    cases: list[TestCaseOut] = Field(default_factory=list)


class JsonlImportRequest(BaseModel):
    jsonl_content: str = Field(..., min_length=1)


class JsonlImportResponse(BaseModel):
    imported_count: int
    cases: list[TestCaseOut]

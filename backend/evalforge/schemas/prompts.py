"""Schemas for versioned prompt templates."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PromptCreate(BaseModel):
    slug: str = Field(..., min_length=2, max_length=120, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str = Field(..., min_length=2, max_length=200)
    description: str = ""
    system_prompt: str = ""
    user_template: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)


class PromptOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    slug: str
    name: str
    description: str
    system_prompt: str
    user_template: str
    version: int
    variables: list[str]
    tags: list[str]
    created_at: datetime


class PromptPreviewRequest(BaseModel):
    system_prompt: str = ""
    user_template: str
    variables: dict[str, Any] = Field(default_factory=dict)


class PromptPreviewResponse(BaseModel):
    rendered_system: str
    rendered_user: str
    extracted_variables: list[str]
    missing_variables: list[str]

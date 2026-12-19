"""REST endpoints for versioned prompt templates and live rendering preview."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalforge.db.models import PromptTemplate
from evalforge.db.session import get_db
from evalforge.engine.template import extract_variables, render_template
from evalforge.schemas.prompts import (
    PromptCreate,
    PromptOut,
    PromptPreviewRequest,
    PromptPreviewResponse,
)

router = APIRouter(prefix="/prompts", tags=["prompts"])


@router.get("", response_model=list[PromptOut])
def list_prompts(slug: str | None = None, db: Session = Depends(get_db)) -> list[PromptOut]:
    stmt = select(PromptTemplate).order_by(PromptTemplate.slug.asc(), PromptTemplate.version.desc())
    if slug:
        stmt = stmt.where(PromptTemplate.slug == slug)
    return [PromptOut.model_validate(p) for p in db.scalars(stmt).all()]


@router.post("", response_model=PromptOut, status_code=status.HTTP_201_CREATED)
def create_prompt(payload: PromptCreate, db: Session = Depends(get_db)) -> PromptOut:
    latest_version = db.scalar(
        select(func.max(PromptTemplate.version)).where(PromptTemplate.slug == payload.slug)
    )
    next_version = (latest_version or 0) + 1
    variables = extract_variables(payload.system_prompt, payload.user_template)

    prompt = PromptTemplate(
        slug=payload.slug,
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        user_template=payload.user_template,
        version=next_version,
        variables=variables,
        tags=payload.tags,
    )
    db.add(prompt)
    db.commit()
    db.refresh(prompt)
    return PromptOut.model_validate(prompt)


@router.post("/preview", response_model=PromptPreviewResponse)
def preview_prompt(payload: PromptPreviewRequest) -> PromptPreviewResponse:
    rendered_system, missing_sys = render_template(payload.system_prompt, payload.variables)
    rendered_user, missing_usr = render_template(payload.user_template, payload.variables)
    return PromptPreviewResponse(
        rendered_system=rendered_system,
        rendered_user=rendered_user,
        extracted_variables=extract_variables(payload.system_prompt, payload.user_template),
        missing_variables=sorted(set(missing_sys) | set(missing_usr)),
    )


@router.get("/{prompt_id}", response_model=PromptOut)
def get_prompt(prompt_id: int, db: Session = Depends(get_db)) -> PromptOut:
    prompt = db.get(PromptTemplate, prompt_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt template not found.")
    return PromptOut.model_validate(prompt)


@router.delete("/{prompt_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_prompt(prompt_id: int, db: Session = Depends(get_db)) -> None:
    prompt = db.get(PromptTemplate, prompt_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt template not found.")
    db.delete(prompt)
    db.commit()

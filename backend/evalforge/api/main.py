"""FastAPI application entry point for EvalForge."""

from __future__ import annotations

import math
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from evalforge import __version__
from evalforge.api.routers import datasets, meta, prompts, runs
from evalforge.config import get_settings
from evalforge.db.session import get_session_factory, init_db
from evalforge.engine.seed import seed_demo_data


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    init_db()
    if settings.evalforge_auto_seed:
        factory = get_session_factory()
        with factory() as db:
            await seed_demo_data(db, run_initial_evals=True)
    yield


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Exception):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="EvalForge API",
        description="LLM Evaluation, Benchmarking, and Regression Testing Workbench",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "evalforge", "version": __version__}

    app.include_router(meta.router, prefix="/api")
    app.include_router(prompts.router, prefix="/api")
    app.include_router(datasets.router, prefix="/api")
    app.include_router(runs.router, prefix="/api")

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _json_safe(exc.errors())})

    return app


app = create_app()

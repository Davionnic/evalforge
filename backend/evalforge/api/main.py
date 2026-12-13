"""FastAPI application entry point for EvalForge."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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

    return app


app = create_app()

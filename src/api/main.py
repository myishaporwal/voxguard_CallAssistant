"""VoxGuard FastAPI application entrypoint with PostgreSQL lifespan, CORS, and SPA serving."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.api.schemas import ErrorResponse
from src.engine.pipeline import AuditPipeline, BatchPipelineError
from src.engine.semantic import get_default_semantic_model
from src.persistence.database import (
    DatabaseConfigurationError,
    DatabaseManager,
    PersistenceError,
    get_database_url_from_env,
)
from src.persistence.repository import AuditRepository, PolicyImmutabilityError
from src.policies.loader import PolicyNotFoundError, PolicyRegistry, PolicyValidationError

FRONTEND_DIST_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _get_cors_origins() -> list[str]:
    raw = os.environ.get(
        "VOXGUARD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize PostgreSQL pool, policy registry, semantic guard, and pipeline."""
    database_url = get_database_url_from_env()
    db_manager = DatabaseManager(database_url)
    repository = AuditRepository(db_manager)
    registry = PolicyRegistry()
    semantic_model = get_default_semantic_model()

    # Pre-load default policy and warm up local classifier
    registry.get("lending_voice_v1")

    pipeline = AuditPipeline(
        policy_registry=registry,
        semantic_model=semantic_model,
        repository=repository,
        max_concurrency=8,
    )

    app.state.db_manager = db_manager
    app.state.repository = repository
    app.state.policy_registry = registry
    app.state.semantic_model = semantic_model
    app.state.pipeline = pipeline

    try:
        yield
    finally:
        await db_manager.dispose()


def create_app(*, use_lifespan: bool = True) -> FastAPI:
    """Create and configure the VoxGuard FastAPI application."""
    app = FastAPI(
        title="VoxGuard API",
        version="0.1.0",
        description=(
            "AI Voice Agent Safety & Invariant Verification Platform "
            "(deterministic + calibrated semantic auditing backed by PostgreSQL 16)."
        ),
        default_response_class=JSONResponse,
        lifespan=lifespan if use_lifespan else None,
    )

    cors_origins = _get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(PolicyNotFoundError)
    async def _handle_policy_not_found(
        request: Request, exc: PolicyNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(
                error_code="POLICY_NOT_FOUND",
                message=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(PolicyValidationError)
    async def _handle_policy_invalid(
        request: Request, exc: PolicyValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error_code="POLICY_VALIDATION_ERROR",
                message=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(PolicyImmutabilityError)
    async def _handle_policy_immutability(
        request: Request, exc: PolicyImmutabilityError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(
                error_code="POLICY_IMMUTABILITY_CONFLICT",
                message=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(BatchPipelineError)
    async def _handle_batch_error(
        request: Request, exc: BatchPipelineError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error_code="INVALID_BATCH_REQUEST",
                message=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(PersistenceError)
    async def _handle_persistence_error(
        request: Request, exc: PersistenceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error_code="DATABASE_UNAVAILABLE",
                message="PostgreSQL persistence operation failed.",
                detail=str(exc),
            ).model_dump(),
        )

    @app.exception_handler(DatabaseConfigurationError)
    async def _handle_db_config_error(
        request: Request, exc: DatabaseConfigurationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="DATABASE_CONFIGURATION_ERROR",
                message=str(exc),
            ).model_dump(),
        )

    app.include_router(router)

    if FRONTEND_DIST_DIR.is_dir():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def _serve_spa(full_path: str) -> FileResponse:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and FRONTEND_DIST_DIR.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app(use_lifespan=True)

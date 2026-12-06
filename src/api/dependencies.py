"""FastAPI dependency injection helpers backed by app.state."""

from __future__ import annotations

from fastapi import Request

from src.engine.pipeline import AuditPipeline
from src.engine.semantic import SemanticSafetyModel
from src.persistence.repository import AuditRepository
from src.policies.loader import PolicyRegistry


def get_policy_registry(request: Request) -> PolicyRegistry:
    """Retrieve initialized PolicyRegistry from application state."""
    return request.app.state.policy_registry


def get_semantic_model(request: Request) -> SemanticSafetyModel:
    """Retrieve initialized SemanticSafetyModel from application state."""
    return request.app.state.semantic_model


def get_repository(request: Request) -> AuditRepository:
    """Retrieve initialized PostgreSQL AuditRepository from application state."""
    return request.app.state.repository


def get_pipeline(request: Request) -> AuditPipeline:
    """Retrieve initialized AuditPipeline from application state."""
    return request.app.state.pipeline

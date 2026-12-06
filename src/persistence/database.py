"""Async PostgreSQL 16 engine, connection pooling, and session management (no SQLite)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


class DatabaseConfigurationError(ValueError):
    """Raised when DATABASE_URL is missing or uses an unsupported non-PostgreSQL dialect."""


class PersistenceError(RuntimeError):
    """Raised on explicit PostgreSQL transaction or connection failures."""


def validate_postgres_async_url(database_url: str) -> str:
    """Validate that database_url targets PostgreSQL via asyncpg (no SQLite fallback)."""
    if not isinstance(database_url, str) or not database_url.strip():
        raise DatabaseConfigurationError("database_url must be a non-empty PostgreSQL URL.")

    url = make_url(database_url.strip())
    if url.drivername != "postgresql+asyncpg":
        raise DatabaseConfigurationError(
            f"Unsupported database dialect {url.drivername!r}. "
            "VoxGuard requires 'postgresql+asyncpg://' (SQLite is strictly disallowed)."
        )
    return database_url.strip()


def get_database_url_from_env() -> str:
    """Read and validate DATABASE_URL from environment variables."""
    raw = os.environ.get("DATABASE_URL", "")
    if not raw:
        raise DatabaseConfigurationError(
            "DATABASE_URL environment variable is required for PostgreSQL persistence."
        )
    return validate_postgres_async_url(raw)


def create_postgres_engine(
    database_url: str,
    *,
    pool_size: int = 10,
    max_overflow: int = 20,
    pool_timeout: float = 30.0,
    pool_recycle: int = 1800,
    echo: bool = False,
) -> AsyncEngine:
    """Create a pooled SQLAlchemy async engine strictly for PostgreSQL + asyncpg."""
    validated_url = validate_postgres_async_url(database_url)
    return create_async_engine(
        validated_url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,
        echo=echo,
    )


class DatabaseManager:
    """Manages async engine lifecycle and transactional async sessions."""

    def __init__(
        self,
        database_url: str,
        *,
        pool_size: int = 10,
        max_overflow: int = 20,
    ) -> None:
        self._database_url = validate_postgres_async_url(database_url)
        self._engine = create_postgres_engine(
            self._database_url,
            pool_size=pool_size,
            max_overflow=max_overflow,
        )
        self._session_factory = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def engine(self) -> AsyncEngine:
        """Return underlying AsyncEngine."""
        return self._engine

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield an AsyncSession with explicit rollback on failure."""
        async with self._session_factory() as session:
            try:
                yield session
            except SQLAlchemyError as exc:
                await session.rollback()
                raise PersistenceError(f"Database operation failed: {exc}") from exc
            except Exception:
                await session.rollback()
                raise

    async def dispose(self) -> None:
        """Close all pooled database connections cleanly."""
        await self._engine.dispose()

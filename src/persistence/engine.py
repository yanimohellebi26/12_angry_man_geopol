"""Async engine + session factory wiring for the persistence layer.

psycopg3 speaks both sync and async over the same ``postgresql+psycopg://`` URL,
so :attr:`Settings.postgres_dsn` drives the async engine directly.
"""

from __future__ import annotations

import asyncio
import sys

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.persistence.models import Base
from src.settings import get_settings


def ensure_event_loop_policy() -> None:
    """psycopg3's async driver cannot run on Windows' ProactorEventLoop — it needs
    a SelectorEventLoop. Call this once before any event loop is created (process
    start / app import). No-op off Windows."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def create_engine(dsn: str | None = None, *, echo: bool = False) -> AsyncEngine:
    """Build an async engine. Defaults to the configured Postgres DSN."""
    return create_async_engine(
        dsn or get_settings().postgres_dsn, echo=echo, pool_pre_ping=True
    )


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Session factory with ``expire_on_commit=False`` so rows stay readable after commit."""
    return async_sessionmaker(engine, expire_on_commit=False)


async def init_models(engine: AsyncEngine) -> None:
    """Create tables if absent (idempotent). Alembic can supersede this later."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def ping(engine: AsyncEngine) -> bool:
    """Return True if the database answers, False on any connection error."""
    from sqlalchemy import text

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False

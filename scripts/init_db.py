"""Create the database schema (idempotent).

Run once after the Postgres container is up:

    docker compose up -d
    uv run python scripts/init_db.py
"""

from __future__ import annotations

import asyncio

from src.persistence import create_engine, ensure_event_loop_policy, init_models, ping
from src.settings import get_settings


async def main() -> None:
    settings = get_settings()
    engine = create_engine()
    if not await ping(engine):
        raise SystemExit(
            f"Cannot reach PostgreSQL at {settings.postgres_host}:{settings.postgres_port} "
            f"(db={settings.postgres_db}). Is the container up? `docker compose up -d`"
        )
    await init_models(engine)
    await engine.dispose()
    print(f"Schema ready on {settings.postgres_db} @ {settings.postgres_host}:{settings.postgres_port}")


if __name__ == "__main__":
    ensure_event_loop_policy()
    asyncio.run(main())

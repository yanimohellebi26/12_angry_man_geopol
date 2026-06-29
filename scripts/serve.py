"""Run the API server with a Postgres-compatible event loop.

uvicorn's CLI creates a ProactorEventLoop on Windows, but psycopg3's async
driver requires a SelectorEventLoop. We set the selector policy first, then run
uvicorn's server coroutine inside ``asyncio.run`` so it inherits that loop —
bypassing uvicorn's own loop factory. On Linux/macOS this is just a plain run.

    uv run python scripts/serve.py            # -> http://127.0.0.1:8000
    uv run python scripts/serve.py --port 9000

(The bare ``uvicorn src.api.app:app`` command still works, but on Windows it
runs in-memory only — persistence stays disabled because of the Proactor loop.)
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn
from src.persistence import ensure_event_loop_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the 12 Angry Agents API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    ensure_event_loop_policy()
    config = uvicorn.Config(
        "src.api.app:app", host=args.host, port=args.port, log_level=args.log_level
    )
    server = uvicorn.Server(config)
    asyncio.run(server.serve())


if __name__ == "__main__":
    main()

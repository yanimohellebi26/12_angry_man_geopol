"""FastAPI app — REST + WebSocket for debates (spec §4.3).

Run it:  uv run uvicorn src.api.app:app --reload
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from src.analytics.export import debate_to_csv, debate_to_json
from src.analytics.summary import compute_metrics
from src.api.schemas import DebateStatus, StartDebateRequest, StartDebateResponse
from src.api.service import DebateService
from src.config_loader import load_topics
from src.models.debate import DebateState
from src.persistence import (
    DebateRepository,
    create_engine,
    ensure_event_loop_policy,
    init_models,
    make_session_factory,
    ping,
)

logger = structlog.get_logger(__name__)

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


async def _resolve_state(service: DebateService, debate_id: str) -> DebateState:
    """Return a debate's state from memory, falling back to the DB, else 404."""
    record = service.get(debate_id)
    if record is not None and record.state is not None:
        return record.state
    stored = await service.load(debate_id)
    if stored is not None:
        return stored.state
    raise HTTPException(status_code=404, detail="debate not found")


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    """Connect the database if reachable and wire a repository onto the service.
    The app still boots (in-memory only) when Postgres is down."""
    service: DebateService = app.state.service
    engine = create_engine()
    if await ping(engine):
        await init_models(engine)
        service.attach_repository(DebateRepository(make_session_factory(engine)))
        logger.info("persistence_enabled")
    else:
        await engine.dispose()
        engine = None
        logger.warning("persistence_disabled_db_unreachable")
    app.state.db_engine = engine
    try:
        yield
    finally:
        if app.state.db_engine is not None:
            await app.state.db_engine.dispose()


def create_app(service: DebateService) -> FastAPI:
    app = FastAPI(title="12 Angry Agents", version="0.1.0", lifespan=_lifespan)
    app.state.service = service
    app.state.db_engine = None

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/topics")
    async def topics() -> dict[str, str]:
        return load_topics()

    @app.get("/agents")
    async def agents() -> list[dict]:
        return service.list_agents()

    def _page(name: str) -> HTMLResponse:
        page = _FRONTEND / name
        if not page.exists():
            raise HTTPException(status_code=404, detail="dashboard not built")
        # The same page replays recordings on a static host: tell it an API is behind.
        html = page.read_text(encoding="utf-8")
        return HTMLResponse(html.replace('data-mode="replay"', 'data-mode="live"', 1))

    @app.get("/", include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        return _page("index.html")

    @app.get("/en.html", include_in_schema=False)
    async def dashboard_en() -> HTMLResponse:
        return _page("en.html")

    for folder in ("assets", "replays"):
        files = StaticFiles(directory=_FRONTEND / folder, check_dir=False)
        app.mount(f"/{folder}", files, name=folder)

    @app.post("/debates", response_model=StartDebateResponse)
    async def start_debate(req: StartDebateRequest) -> StartDebateResponse:
        try:
            debate_id = await service.start_debate(
                topic_id=req.topic_id,
                configuration=req.configuration,
                agent_ids=req.agent_ids,
                max_rounds=req.max_rounds,
                convergence_threshold=req.convergence_threshold,
            )
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return StartDebateResponse(debate_id=debate_id, status=DebateStatus.RUNNING)

    @app.get("/debates")
    async def list_debates(limit: int = 50, offset: int = 0) -> list[dict]:
        summaries = await service.history(limit=limit, offset=offset)
        return [s.model_dump(mode="json") for s in summaries]

    @app.get("/debates/{debate_id}")
    async def get_debate(debate_id: str) -> dict:
        record = service.get(debate_id)
        if record is not None:
            return {
                "debate_id": debate_id,
                "status": record.status,
                "error": record.error,
                "state": record.state.model_dump(mode="json") if record.state else None,
            }
        stored = await service.load(debate_id)
        if stored is None:
            raise HTTPException(status_code=404, detail="debate not found")
        return {
            "debate_id": debate_id,
            "status": stored.summary.status,
            "error": stored.error,
            "state": stored.state.model_dump(mode="json"),
        }

    @app.get("/debates/{debate_id}/rounds/{round_num}")
    async def get_round(debate_id: str, round_num: int) -> dict:
        state = await _resolve_state(service, debate_id)
        if not (0 <= round_num < state.current_round):
            raise HTTPException(status_code=404, detail="round not found")
        return state.rounds[round_num].model_dump(mode="json")

    @app.get("/debates/{debate_id}/metrics")
    async def get_metrics(debate_id: str) -> dict:
        # Recomputed from the replies, so a stored debate never shows an old definition.
        state = await _resolve_state(service, debate_id)
        return compute_metrics(state).model_dump(mode="json")

    @app.get("/debates/{debate_id}/export.json", include_in_schema=True)
    async def export_json(debate_id: str) -> Response:
        state = await _resolve_state(service, debate_id)
        return Response(
            content=debate_to_json(state),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="debate_{debate_id}.json"'},
        )

    @app.get("/debates/{debate_id}/export.csv", response_class=PlainTextResponse)
    async def export_csv(debate_id: str, kind: str = "rounds") -> Response:
        state = await _resolve_state(service, debate_id)
        try:
            body = debate_to_csv(state, kind=kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=body,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="debate_{debate_id}_{kind}.csv"'
            },
        )

    @app.websocket("/ws/debates/{debate_id}")
    async def live(websocket: WebSocket, debate_id: str) -> None:
        await websocket.accept()
        record = service.get(debate_id)
        if record is None:
            await websocket.send_json({"type": "error", "error": "debate not found"})
            await websocket.close()
            return

        # Replay current state, then stream subsequent rounds.
        if record.state is not None:
            await websocket.send_json(
                {"type": "state", "state": record.state.model_dump(mode="json")}
            )
        if record.status is not DebateStatus.RUNNING:  # over already: nothing more will come
            await websocket.send_json(service.final_message(record))
            await websocket.close()
            return
        queue = service.subscribe(debate_id)
        try:
            while True:
                message = await queue.get()
                await websocket.send_json(message)
                if message.get("type") in ("complete", "error"):
                    break
        except WebSocketDisconnect:
            pass
        finally:
            service.unsubscribe(debate_id, queue)

    return app


def _default_service() -> DebateService:
    from src.config_loader import load_agents
    from src.router import LiteLLMRouter

    return DebateService(LiteLLMRouter(), list(load_agents()))


# psycopg3 async needs a SelectorEventLoop on Windows — set the policy before
# uvicorn creates its loop.
ensure_event_loop_policy()

# Module-level app for `uvicorn src.api.app:app`.
app = create_app(_default_service())

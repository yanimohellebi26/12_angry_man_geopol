"""FastAPI app — REST + WebSocket for debates (spec §4.3).

Run it:  uv run uvicorn src.api.app:app --reload
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response

from src.analytics.export import debate_to_csv, debate_to_json
from src.api.schemas import DebateStatus, StartDebateRequest, StartDebateResponse
from src.api.service import DebateService
from src.config_loader import load_topics
from src.models.debate import DebateState

_FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "index.html"


def _require_state(service: DebateService, debate_id: str) -> DebateState:
    """Fetch a debate's state or raise 404 — shared by the export endpoints."""
    record = service.get(debate_id)
    if record is None or record.state is None:
        raise HTTPException(status_code=404, detail="debate not found")
    return record.state


def create_app(service: DebateService) -> FastAPI:
    app = FastAPI(title="12 Angry Agents", version="0.1.0")
    app.state.service = service

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/topics")
    async def topics() -> dict[str, str]:
        return load_topics()

    @app.get("/agents")
    async def agents() -> list[dict]:
        return service.list_agents()

    @app.get("/", include_in_schema=False)
    async def dashboard():
        if not _FRONTEND.exists():
            raise HTTPException(status_code=404, detail="dashboard not built")
        return FileResponse(_FRONTEND)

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

    @app.get("/debates/{debate_id}")
    async def get_debate(debate_id: str) -> dict:
        record = service.get(debate_id)
        if record is None:
            raise HTTPException(status_code=404, detail="debate not found")
        return {
            "debate_id": debate_id,
            "status": record.status,
            "error": record.error,
            "state": record.state.model_dump(mode="json") if record.state else None,
        }

    @app.get("/debates/{debate_id}/rounds/{round_num}")
    async def get_round(debate_id: str, round_num: int) -> dict:
        record = service.get(debate_id)
        if record is None or record.state is None:
            raise HTTPException(status_code=404, detail="debate not found")
        if not (0 <= round_num < record.state.current_round):
            raise HTTPException(status_code=404, detail="round not found")
        return record.state.rounds[round_num].model_dump(mode="json")

    @app.get("/debates/{debate_id}/metrics")
    async def get_metrics(debate_id: str) -> dict:
        metrics = service.metrics(debate_id)
        if metrics is None:
            raise HTTPException(status_code=404, detail="no metrics yet")
        return metrics.model_dump(mode="json")

    @app.get("/debates/{debate_id}/export.json", include_in_schema=True)
    async def export_json(debate_id: str) -> Response:
        state = _require_state(service, debate_id)
        return Response(
            content=debate_to_json(state),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="debate_{debate_id}.json"'},
        )

    @app.get("/debates/{debate_id}/export.csv", response_class=PlainTextResponse)
    async def export_csv(debate_id: str, kind: str = "rounds") -> Response:
        state = _require_state(service, debate_id)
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


# Module-level app for `uvicorn src.api.app:app`.
app = create_app(_default_service())

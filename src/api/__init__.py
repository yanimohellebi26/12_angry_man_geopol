"""FastAPI REST + WebSocket layer (spec §4.3)."""

from src.api.app import create_app
from src.api.service import DebateRecord, DebateService

__all__ = ["DebateRecord", "DebateService", "create_app"]

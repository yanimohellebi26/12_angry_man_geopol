"""Multi-LLM router — provider abstraction over LiteLLM (spec §4, §2.5).

Phase 2 implements `LLMRouter`. This module declares the interface so the
orchestrator can be built against it (API-only first; local endpoint later).
"""

from src.router.base import CompletionResult, LLMRouter
from src.router.litellm_router import LiteLLMRouter, RouterError

__all__ = ["CompletionResult", "LLMRouter", "LiteLLMRouter", "RouterError"]

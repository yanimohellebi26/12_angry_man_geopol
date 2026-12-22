"""LiteLLM-backed implementation of the LLMRouter protocol (spec §2.5, §4.2).

Responsibilities:
  - per-agent model mapping (driven by config/agents.yaml -> SystemConfig)
  - retry with exponential backoff (default max 3) on transient errors
  - fallback to the agent's `fallback_model` when the primary keeps failing
  - per-provider concurrency cap (protects free-tier rate limits when all 12
    agents fire in parallel)
  - cost + token accounting per call
  - optional JSON-mode enforcement (unsupported params are dropped per provider)
  - Vertex AI models ("vertex/<name>"): Gemini billed to a Google Cloud project,
    called through LiteLLM's Gemini client pointed at the Vertex endpoint
"""

from __future__ import annotations

import asyncio
import os
import random

import litellm
import structlog
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    NotFoundError,
)

from src.models.debate import SystemConfig
from src.router.base import CompletionResult
from src.settings import Settings, get_settings

logger = structlog.get_logger(__name__)

# Bound concurrent calls per provider. Free tiers (Groq/Cerebras/Gemini) rate
# limit aggressively; 12 simultaneous calls would trip them.
DEFAULT_PROVIDER_CONCURRENCY = 4
DEFAULT_TIMEOUT_S = 60.0

# Vertex AI serves Gemini from shared capacity: bursts get 429 "Resource
# exhausted" that clear within seconds, so these models get a longer retry ladder.
VERTEX_PREFIX = "vertex/"
VERTEX_MIN_ATTEMPTS = 6
MAX_BACKOFF_S = 30.0

# Open-weight models on an OpenAI-compatible server (Ollama, vLLM): LOCAL_LLM_BASE_URL.
LOCAL_PREFIX = "local/"


class ConfigurationError(RuntimeError):
    """A model is selected but the settings it needs are missing."""


# Non-retryable: a bad key / bad request / unknown model won't fix itself on
# retry -> skip straight to the fallback model.
_NON_RETRYABLE = (AuthenticationError, BadRequestError, NotFoundError, ConfigurationError)

# Settings field -> env var name LiteLLM reads for that provider.
_PROVIDER_ENV: dict[str, str] = {
    "openai_api_key": "OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
    "xai_api_key": "XAI_API_KEY",
    "deepseek_api_key": "DEEPSEEK_API_KEY",
    "mistral_api_key": "MISTRAL_API_KEY",
    "groq_api_key": "GROQ_API_KEY",
    "cerebras_api_key": "CEREBRAS_API_KEY",
    "huggingface_api_key": "HUGGINGFACE_API_KEY",
    "openrouter_api_key": "OPENROUTER_API_KEY",
    "cohere_api_key": "COHERE_API_KEY",
}


class RouterError(RuntimeError):
    """Raised when every model (primary + fallback) fails for an agent."""


def populate_provider_env(settings: Settings) -> None:
    """Bridge pydantic Settings -> os.environ so LiteLLM can read provider keys.

    pydantic-settings parses `.env` into the Settings object but does not export
    to the process environment; LiteLLM reads os.environ directly. Existing env
    vars are never overwritten.
    """
    for field, env_name in _PROVIDER_ENV.items():
        value = getattr(settings, field, None)
        if value and not os.environ.get(env_name):
            os.environ[env_name] = value


class LiteLLMRouter:
    """Concrete `LLMRouter`. Satisfies the Protocol in `src.router.base`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        max_retries: int = 3,
        base_delay: float = 1.0,
        timeout: float = DEFAULT_TIMEOUT_S,
        provider_concurrency: int = DEFAULT_PROVIDER_CONCURRENCY,
    ) -> None:
        self._settings = settings or get_settings()
        populate_provider_env(self._settings)
        # Drop params a given provider doesn't support (e.g. response_format on
        # models without JSON mode) instead of erroring.
        litellm.drop_params = True
        self._max_retries = max(1, max_retries)
        self._base_delay = base_delay
        self._timeout = timeout
        self._provider_concurrency = provider_concurrency
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        # Running spend accounting across all calls on this router instance.
        self._total_cost_usd = 0.0
        self._total_tokens = 0
        self._call_count = 0

    @property
    def stats(self) -> dict[str, float | int]:
        """Cumulative spend/usage since construction."""
        return {
            "calls": self._call_count,
            "tokens": self._total_tokens,
            "cost_usd": round(self._total_cost_usd, 6),
        }

    def _semaphore(self, provider: str) -> asyncio.Semaphore:
        sem = self._semaphores.get(provider)
        if sem is None:
            sem = asyncio.Semaphore(self._provider_concurrency)
            self._semaphores[provider] = sem
        return sem

    def _backoff(self, attempt: int) -> float:
        wait = self._base_delay * (2**attempt) + random.uniform(0, self._base_delay)
        return min(wait, MAX_BACKOFF_S)

    def _attempts(self, model: str) -> int:
        if model.startswith(VERTEX_PREFIX):
            return max(self._max_retries, VERTEX_MIN_ATTEMPTS)
        return self._max_retries

    def _vertex_target(self, model: str) -> dict:
        """LiteLLM arguments for a "vertex/<name>" model.

        Vertex's generateContent takes the same request body and ``x-goog-api-key``
        header as the Gemini API; only the base URL differs. LiteLLM's Gemini client
        appends ``/models/<name>:generateContent`` to ``api_base``, which gives the
        Vertex publisher-model URL. The cost is then priced from Gemini's table.
        """
        key, project = self._settings.vertex_api_key, self._settings.vertex_project
        if not key or not project:
            raise ConfigurationError(f"VERTEX_API_KEY and VERTEX_PROJECT are required for {model}")
        location = self._settings.vertex_location or "global"
        host = (
            "aiplatform.googleapis.com"
            if location == "global"
            else f"{location}-aiplatform.googleapis.com"
        )
        return {
            "model": "gemini/" + model.removeprefix(VERTEX_PREFIX),
            "api_key": key,
            "api_base": f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google",
        }

    def _local_target(self, model: str) -> dict:
        """LiteLLM arguments for a "local/<name>" model (OpenAI-compatible server)."""
        base_url = self._settings.local_llm_base_url
        if not base_url:
            raise ConfigurationError(f"LOCAL_LLM_BASE_URL is required for {model}")
        return {
            "model": "openai/" + model.removeprefix(LOCAL_PREFIX),
            "api_base": base_url,
            "api_key": self._settings.local_llm_api_key or "none",
        }

    async def complete(
        self,
        agent: SystemConfig,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> CompletionResult:
        messages: list[dict[str, str]] = []
        if agent.system_prompt:
            messages.append({"role": "system", "content": agent.system_prompt})
        messages.append({"role": "user", "content": prompt})

        candidates: list[tuple[str, bool]] = [(agent.model, False)]
        if agent.fallback_model and agent.fallback_model != agent.model:
            candidates.append((agent.fallback_model, True))

        total_retries = 0
        last_exc: Exception | None = None

        async with self._semaphore(agent.provider):
            for model, is_fallback in candidates:
                attempts = self._attempts(model)
                for attempt in range(attempts):
                    try:
                        response = await self._call(
                            model, messages, temperature, max_tokens, json_mode
                        )
                        return self._to_result(
                            agent,
                            model,
                            response,
                            used_fallback=is_fallback,
                            retries=total_retries,
                        )
                    except _NON_RETRYABLE as exc:
                        last_exc = exc
                        logger.warning(
                            "model_call_failed_no_retry",
                            agent_id=agent.agent_id,
                            model=model,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                        break  # won't self-heal; try the fallback model
                    except Exception as exc:
                        last_exc = exc
                        logger.warning(
                            "model_call_failed_retrying",
                            agent_id=agent.agent_id,
                            model=model,
                            attempt=attempt + 1,
                            max_retries=attempts,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                        if attempt < attempts - 1:
                            total_retries += 1
                            await asyncio.sleep(self._backoff(attempt))

        raise RouterError(
            f"all models failed for agent {agent.agent_id} "
            f"({agent.model} / {agent.fallback_model}): {last_exc}"
        ) from last_exc

    async def _call(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": self._timeout,
        }
        if model.startswith(VERTEX_PREFIX):
            kwargs.update(self._vertex_target(model))
        elif model.startswith(LOCAL_PREFIX):
            kwargs.update(self._local_target(model))
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return await litellm.acompletion(**kwargs)

    def _to_result(
        self,
        agent: SystemConfig,
        model: str,
        response,
        *,
        used_fallback: bool,
        retries: int,
    ) -> CompletionResult:
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        try:
            cost = float(litellm.completion_cost(completion_response=response) or 0.0)
        except Exception:
            cost = 0.0
        self._call_count += 1
        self._total_tokens += input_tokens + output_tokens
        self._total_cost_usd += cost
        return CompletionResult(
            agent_id=agent.agent_id,
            model=model,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            used_fallback=used_fallback,
            retries=retries,
        )

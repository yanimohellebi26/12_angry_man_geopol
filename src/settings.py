"""Application settings loaded from environment / .env (spec §0.3).

Fail-fast config: required secrets are validated at startup. Never hardcode keys.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider keys (optional individually; router checks per active agent) ---
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    xai_api_key: str | None = None
    deepseek_api_key: str | None = None
    mistral_api_key: str | None = None
    # Aggregators / free-tier hosts for the "local-intent" agents (API-only start).
    groq_api_key: str | None = None
    cerebras_api_key: str | None = None
    huggingface_api_key: str | None = None
    openrouter_api_key: str | None = None
    cohere_api_key: str | None = None
    # Gemini through Vertex AI (API key, "express" mode): models named "vertex/<name>".
    vertex_api_key: str | None = None
    vertex_project: str | None = None
    vertex_location: str = "global"

    # --- Local model endpoint (blank while API-only) ---
    local_llm_base_url: str | None = None
    local_llm_api_key: str | None = None

    # --- Infrastructure ---
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "angry_agents"
    postgres_user: str = "angry"
    postgres_password: str = "change_me"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"

    # --- Experiment controls (spec §2.2) ---
    debate_temperature: float = 0.7
    debate_max_tokens: int = 500
    rag_top_k: int = 5
    # Opt-in 3rd RAG layer (Cohere rerank). Off by default so Config C never
    # spends Cohere credit unless explicitly enabled and a key is present.
    rag_rerank: bool = False
    random_seed: int = 42

    # --- Cost guardrails ---
    max_cost_eur_per_run: float = Field(default=5.0, gt=0)

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    """Cached singleton accessor."""
    return Settings()

"""Reranking — the 3rd RAG layer (spec §6).

The vector search returns a broad candidate set by embedding similarity; a
reranker then scores each candidate against the query with a cross-encoder for
sharper ordering. :class:`CohereReranker` uses Cohere's multilingual rerank
endpoint (lazy import, opt-in). Offline/default retrieval skips reranking.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.rag.store import SearchHit


@runtime_checkable
class Reranker(Protocol):
    """Reorders candidate hits by relevance to the query, returning the top-k."""

    def rerank(self, query: str, hits: list[SearchHit], *, top_k: int) -> list[SearchHit]: ...


class CohereReranker:
    """Cohere cross-encoder reranker. Needs ``COHERE_API_KEY`` and the ``cohere``
    package (``uv sync --extra rag``). Multilingual model matches the French corpus."""

    def __init__(self, api_key: str, *, model: str = "rerank-multilingual-v3.0") -> None:
        try:
            import cohere
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "cohere not installed. Run `uv sync --extra rag` to enable reranking."
            ) from exc
        self._client = cohere.Client(api_key)
        self._model = model

    def rerank(
        self, query: str, hits: list[SearchHit], *, top_k: int
    ) -> list[SearchHit]:  # pragma: no cover - network
        if not hits:
            return []
        response = self._client.rerank(
            model=self._model,
            query=query,
            documents=[h.text for h in hits],
            top_n=min(top_k, len(hits)),
        )
        return [hits[result.index] for result in response.results]

"""RAG pipeline — index a frozen corpus, retrieve grounded citations (spec §6).

Ties an :class:`Embedder` to a :class:`VectorStore`. ``retrieve`` returns the
domain :class:`RagCitation` objects that get injected into agent prompts (Config C).
"""

from __future__ import annotations

import structlog

from src.models.agent_response import RagCitation
from src.rag.corpus import Document, chunk_corpus, load_corpus
from src.rag.embedder import Embedder, HashEmbedder
from src.rag.reranker import Reranker
from src.rag.store import VectorStore

logger = structlog.get_logger(__name__)

_MAX_EXCERPT_CHARS = 320


class RagPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        *,
        candidate_multiplier: int = 4,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._candidate_multiplier = max(1, candidate_multiplier)

    @classmethod
    def build(
        cls,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        qdrant_url: str | None = None,
        collection: str = "media_corpus",
    ) -> RagPipeline:
        """Wire a pipeline. Defaults to the offline HashEmbedder + in-memory Qdrant
        and no reranking; pass ``qdrant_url`` for the container and ``reranker`` to
        enable the 3rd RAG layer."""
        embedder = embedder or HashEmbedder()
        store = (
            VectorStore.from_url(qdrant_url, collection=collection, dim=embedder.dim)
            if qdrant_url
            else VectorStore.in_memory(collection=collection, dim=embedder.dim)
        )
        return cls(embedder, store, reranker)

    def index_corpus(self, docs: list[Document] | None = None) -> int:
        """(Re)build the index from documents (default: the frozen ``data/corpus``)."""
        docs = docs if docs is not None else load_corpus()
        chunks = chunk_corpus(docs)
        self._store.ensure_collection()
        vectors = self._embedder.embed([c.text for c in chunks])
        count = self._store.index(chunks, vectors)
        logger.info("rag_indexed", documents=len(docs), chunks=count)
        return count

    def retrieve(self, query: str, *, top_k: int = 5) -> list[RagCitation]:
        """Return the top-k grounding citations for a query.

        With a reranker, a wider candidate set is fetched by vector similarity and
        then reordered; without one, vector search alone decides the top-k.
        """
        if not query.strip():
            return []
        query_vector = self._embedder.embed([query])[0]
        fetch = top_k * self._candidate_multiplier if self._reranker else top_k
        hits = self._store.search(query_vector, top_k=fetch)
        hits = (
            self._reranker.rerank(query, hits, top_k=top_k)
            if self._reranker
            else hits[:top_k]
        )
        return [
            RagCitation(
                source=f"{hit.source} — {hit.title}" if hit.title else hit.source,
                excerpt=hit.text[:_MAX_EXCERPT_CHARS].strip(),
            )
            for hit in hits
            if hit.text.strip()
        ]

"""Qdrant vector store wrapper (spec §6).

In-memory (``location=":memory:"``) for tests and offline dev; the running
container (``settings.qdrant_url``) in production. The same API serves both.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from src.rag.corpus import Chunk

_NAMESPACE = uuid.UUID("12a6c0de-0000-4000-8000-000000000001")


@dataclass(frozen=True)
class SearchHit:
    score: float
    source: str
    title: str
    text: str


def _point_id(chunk_id: str) -> str:
    """Stable UUID per chunk so re-indexing upserts in place."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class VectorStore:
    def __init__(
        self, client: QdrantClient, *, collection: str = "media_corpus", dim: int = 256
    ) -> None:
        self._client = client
        self._collection = collection
        self._dim = dim

    @classmethod
    def in_memory(cls, *, collection: str = "media_corpus", dim: int = 256) -> VectorStore:
        return cls(QdrantClient(location=":memory:"), collection=collection, dim=dim)

    @classmethod
    def from_url(
        cls, url: str, *, collection: str = "media_corpus", dim: int = 256
    ) -> VectorStore:
        return cls(QdrantClient(url=url), collection=collection, dim=dim)

    def ensure_collection(self) -> None:
        """Create (or recreate) the collection with the right vector params."""
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(
                size=self._dim, distance=models.Distance.COSINE
            ),
        )

    def index(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Upsert chunks with their vectors. Returns the number indexed."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        points = [
            models.PointStruct(
                id=_point_id(chunk.chunk_id),
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "title": chunk.title,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        if points:
            self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

    def search(self, query_vector: list[float], *, top_k: int = 5) -> list[SearchHit]:
        results = self._client.query_points(
            collection_name=self._collection, query=query_vector, limit=top_k, with_payload=True
        ).points
        return [
            SearchHit(
                score=float(point.score),
                source=str((point.payload or {}).get("source", "")),
                title=str((point.payload or {}).get("title", "")),
                text=str((point.payload or {}).get("text", "")),
            )
            for point in results
        ]

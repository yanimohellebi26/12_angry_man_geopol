"""Text embedders for the RAG pipeline (spec §6).

Two implementations behind one :class:`Embedder` protocol:

* :class:`HashEmbedder` — dependency-free, deterministic lexical embedding
  (hashed bag-of-words, L2-normalised). Cosine similarity approximates token
  overlap. Runs anywhere, needs no model download — the default so the pipeline
  is testable offline.
* :class:`FastEmbedEmbedder` — true semantic vectors via ``fastembed`` (ONNX,
  no torch). Optional (``uv sync --extra rag``); the BGE upgrade path.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@runtime_checkable
class Embedder(Protocol):
    """Maps texts to fixed-length, comparable (cosine) vectors."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic lexical embedder — hashed bag-of-words, L2-normalised.

    A transparent baseline: no model, no network, identical vectors across
    processes (stable BLAKE2b hashing), so indexing and querying agree even when
    Qdrant is persistent. Swap in :class:`FastEmbedEmbedder` for semantics.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "big")
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class FastEmbedEmbedder:
    """Semantic embedder via ``fastembed`` (ONNX). Lazy import so the dependency
    stays optional. Default model is multilingual (matches the French corpus)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "fastembed not installed. Run `uv sync --extra rag` to use semantic embeddings."
            ) from exc
        self._model = TextEmbedding(model_name=model_name)
        # Probe dimensionality once.
        self.dim = len(next(iter(self._model.embed(["dim probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover - needs model
        return [list(map(float, v)) for v in self._model.embed(texts)]

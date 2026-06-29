"""3-layer RAG pipeline — embedding, Qdrant, retrieval (spec §6)."""

from src.rag.corpus import Chunk, Document, chunk_corpus, chunk_document, load_corpus
from src.rag.embedder import Embedder, FastEmbedEmbedder, HashEmbedder
from src.rag.pipeline import RagPipeline
from src.rag.store import SearchHit, VectorStore

__all__ = [
    "Chunk",
    "Document",
    "Embedder",
    "FastEmbedEmbedder",
    "HashEmbedder",
    "RagPipeline",
    "SearchHit",
    "VectorStore",
    "chunk_corpus",
    "chunk_document",
    "load_corpus",
]

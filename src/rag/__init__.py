"""RAG pipeline: embedding, Qdrant search, optional rerank (spec §6)."""

from src.rag.corpus import Chunk, Document, chunk_corpus, chunk_document, load_corpus
from src.rag.embedder import Embedder, FastEmbedEmbedder, HashEmbedder
from src.rag.pipeline import RagPipeline
from src.rag.reranker import CohereReranker, Reranker
from src.rag.store import SearchHit, VectorStore

__all__ = [
    "Chunk",
    "CohereReranker",
    "Document",
    "Embedder",
    "FastEmbedEmbedder",
    "HashEmbedder",
    "RagPipeline",
    "Reranker",
    "SearchHit",
    "VectorStore",
    "chunk_corpus",
    "chunk_document",
    "load_corpus",
]

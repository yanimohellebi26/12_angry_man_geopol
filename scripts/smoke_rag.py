"""Manual smoke test for the RAG pipeline — index the frozen corpus and retrieve.

    uv run python scripts/smoke_rag.py
    uv run python scripts/smoke_rag.py "fermeture du detroit d'Ormuz"

Uses the offline HashEmbedder + in-memory Qdrant by default (no network, no
model download). Pass --qdrant to index into the running container instead.
"""

from __future__ import annotations

import argparse

from src.config_loader import load_topics
from src.rag import RagPipeline
from src.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG retrieval smoke test.")
    parser.add_argument("query", nargs="?", default=None, help="Free-text query (default: topics).")
    parser.add_argument("--qdrant", action="store_true", help="Use the running Qdrant container.")
    parser.add_argument("--rerank", action="store_true", help="Enable Cohere reranking (needs key).")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    settings = get_settings()
    url = settings.qdrant_url if args.qdrant else None
    reranker = None
    if args.rerank:
        if not settings.cohere_api_key:
            raise SystemExit("--rerank needs COHERE_API_KEY in .env")
        from src.rag import CohereReranker

        reranker = CohereReranker(settings.cohere_api_key)
    pipeline = RagPipeline.build(qdrant_url=url, reranker=reranker)
    n = pipeline.index_corpus()
    rr = " + Cohere rerank" if reranker else ""
    print(f"Indexed {n} chunks ({'Qdrant ' + url if url else 'in-memory'}){rr}.\n")

    queries = [args.query] if args.query else list(load_topics().values())
    for query in queries:
        print(f"QUERY: {query}")
        for i, cite in enumerate(pipeline.retrieve(query, top_k=args.top_k), start=1):
            print(f"  [{i}] {cite.source}")
            print(f"      {cite.excerpt[:140]}...")
        print()


if __name__ == "__main__":
    main()

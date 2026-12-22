"""Frozen corpus of synthetic notes: load source documents and chunk them for indexing.

Documents are Markdown files with a small YAML frontmatter block::

    ---
    source: Note synthetique
    title: Risques d'escalade entre grandes puissances
    topics: [S1]
    ---
    Body text...

The committed notes are written for this project and quote no publication. Until
2026-12-22 they carried the names of real institutions, which never wrote them; the
first A/B/C sweep (June 2026) used those versions in Config C.

For Config C the corpus is *frozen* (committed under ``data/corpus/``); live
scraping (Phase 1) can later write into the same directory.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: str
    title: str
    text: str = Field(..., min_length=1)
    date: str | None = None
    topics: tuple[str, ...] = Field(default_factory=tuple)


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source: str
    title: str
    text: str


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    """Split ``---`` frontmatter from the body. Missing frontmatter -> ({}, raw)."""
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            return meta, parts[2].strip()
    return {}, raw.strip()


def load_corpus(directory: Path | None = None) -> list[Document]:
    """Load every ``*.md`` document in ``directory`` (default ``data/corpus``)."""
    directory = directory or CORPUS_DIR
    if not directory.exists():
        raise FileNotFoundError(f"corpus directory not found: {directory}")
    documents: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
        if not body:
            continue
        documents.append(
            Document(
                doc_id=path.stem,
                source=str(meta.get("source", path.stem)),
                title=str(meta.get("title", path.stem)),
                text=body,
                date=str(meta["date"]) if meta.get("date") else None,
                topics=tuple(meta.get("topics", []) or ()),
            )
        )
    return documents


def chunk_document(doc: Document, *, max_chars: int = 480, overlap: int = 80) -> list[Chunk]:
    """Split a document into overlapping character windows on paragraph/space breaks."""
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    text = doc.text
    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        # Prefer to break on whitespace so words aren't split mid-token.
        if end < len(text):
            space = text.rfind(" ", start + max_chars - overlap, end)
            if space > start:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{index}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    title=doc.title,
                    text=piece,
                )
            )
            index += 1
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_corpus(docs: list[Document], **kwargs) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, **kwargs)]

"""Tests for the RAG pipeline: embedder, chunking, in-memory Qdrant, retrieval."""

import re

from src.agents.prompt_builder import build_sources_block, build_user_prompt
from src.models.agent_response import RagCitation
from src.models.debate import DebateConfig, DebateState, SystemConfig
from src.rag import (
    Document,
    HashEmbedder,
    RagPipeline,
    VectorStore,
    chunk_document,
    load_corpus,
)
from src.rag.corpus import _parse_frontmatter


def _doc(doc_id, text, source="SRC", title="T", topics=()):
    return Document(doc_id=doc_id, source=source, title=title, text=text, topics=tuple(topics))


class TestHashEmbedder:
    def test_dimension_and_determinism(self):
        emb = HashEmbedder(dim=128)
        v1 = emb.embed(["guerre nucleaire escalade"])[0]
        v2 = emb.embed(["guerre nucleaire escalade"])[0]
        assert len(v1) == 128
        assert v1 == v2  # deterministic

    def test_unit_norm(self):
        v = HashEmbedder(dim=64).embed(["iran israel ormuz"])[0]
        assert abs(sum(x * x for x in v) ** 0.5 - 1.0) < 1e-9

    def test_overlapping_text_more_similar(self):
        emb = HashEmbedder(dim=512)

        def cos(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        base, near, far = emb.embed(
            [
                "le detroit d ormuz et le petrole iranien",
                "petrole iranien et detroit d ormuz strategique",
                "les brics et la de-dollarisation economique",
            ]
        )
        assert cos(base, near) > cos(base, far)

    def test_empty_text_is_zero_safe(self):
        v = HashEmbedder(dim=32).embed([""])[0]
        assert len(v) == 32  # no division-by-zero


class TestChunking:
    def test_chunks_cover_text(self):
        doc = _doc("d", "mot " * 300)  # ~1200 chars
        chunks = chunk_document(doc, max_chars=200, overlap=40)
        assert len(chunks) > 1
        assert all(c.doc_id == "d" for c in chunks)
        assert all(c.text for c in chunks)

    def test_short_doc_single_chunk(self):
        chunks = chunk_document(_doc("d", "phrase courte"))
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "d:0"


class TestFrontmatter:
    def test_parses_meta_and_body(self):
        meta, body = _parse_frontmatter("---\nsource: Media A\ntopics: [S1]\n---\nLe corps du texte.")
        assert meta["source"] == "Media A"
        assert meta["topics"] == ["S1"]
        assert body == "Le corps du texte."

    def test_no_frontmatter(self):
        meta, body = _parse_frontmatter("juste du texte")
        assert meta == {}
        assert body == "juste du texte"


class TestVectorStore:
    def test_index_and_search_returns_relevant(self):
        emb = HashEmbedder(dim=512)
        store = VectorStore.in_memory(dim=512)
        store.ensure_collection()
        docs = [
            _doc("ormuz", "le detroit d ormuz petrole iran escalade militaire"),
            _doc("brics", "les brics inde chine de-dollarisation ordre mondial"),
        ]
        chunks = [c for d in docs for c in chunk_document(d)]
        store.index(chunks, emb.embed([c.text for c in chunks]))

        hits = store.search(emb.embed(["petrole iran ormuz"])[0], top_k=1)
        assert len(hits) == 1
        assert "ormuz" in hits[0].text


class TestPipeline:
    def test_retrieve_returns_citations(self):
        pipe = RagPipeline.build()  # offline hash embedder + in-memory qdrant
        docs = [
            _doc("a", "guerre mondiale dissuasion nucleaire grandes puissances", source="Media A"),
            _doc("b", "brics elargissement economie multipolaire", source="Media B"),
        ]
        pipe.index_corpus(docs)
        cites = pipe.retrieve("risque de guerre mondiale nucleaire", top_k=1)
        assert len(cites) == 1
        assert isinstance(cites[0], RagCitation)
        assert cites[0].source.startswith("Media A")

    def test_empty_query_returns_nothing(self):
        pipe = RagPipeline.build()
        pipe.index_corpus([_doc("a", "contenu")])
        assert pipe.retrieve("   ") == []


class _ReverseReranker:
    """Test double: reorders candidates deterministically (reverse) and records
    how many candidates it was handed, to prove the wider fetch happened."""

    def __init__(self):
        self.last_candidate_count = 0

    def rerank(self, query, hits, *, top_k):
        self.last_candidate_count = len(hits)
        return list(reversed(hits))[:top_k]


class TestReranker:
    def _indexed_pipeline(self, reranker):
        pipe = RagPipeline.build(reranker=reranker)
        docs = [_doc(f"d{i}", f"sujet geopolitique numero {i} " * 5) for i in range(6)]
        pipe.index_corpus(docs)
        return pipe

    def test_reranker_reorders_results(self):
        reranker = _ReverseReranker()
        pipe = self._indexed_pipeline(reranker)
        no_rr = RagPipeline.build()
        no_rr.index_corpus([_doc(f"d{i}", f"sujet geopolitique numero {i} " * 5) for i in range(6)])

        with_rr = pipe.retrieve("sujet geopolitique", top_k=2)
        plain = no_rr.retrieve("sujet geopolitique", top_k=2)
        assert len(with_rr) == 2
        # Reverse reranker should not yield the same order as plain vector search.
        assert [c.excerpt for c in with_rr] != [c.excerpt for c in plain]

    def test_reranker_gets_wider_candidate_set(self):
        reranker = _ReverseReranker()
        pipe = self._indexed_pipeline(reranker)
        pipe.retrieve("sujet geopolitique", top_k=2)
        # candidate_multiplier defaults to 4 -> ~8 candidates fetched (capped by corpus).
        assert reranker.last_candidate_count > 2

    def test_protocol_satisfied(self):
        from src.rag import Reranker

        assert isinstance(_ReverseReranker(), Reranker)


class TestPromptInjection:
    def _agent(self):
        return SystemConfig(
            agent_id=1, archetype="Realiste", provider="p", model="m", system_prompt="s"
        )

    def _state(self):
        return DebateState(
            debate_id="d", config=DebateConfig(topic_id="S1", question="Guerre mondiale?")
        )

    def test_sources_block_lists_citations(self):
        block = build_sources_block(
            [RagCitation(source="Media A", excerpt="risque faible"), RagCitation(source="Media B", excerpt="arsenaux")]
        )
        assert "[1] Media A" in block
        assert "[2] Media B" in block

    def test_prompt_includes_sources_when_citations_given(self):
        prompt = build_user_prompt(
            self._agent(), "Guerre mondiale?", self._state(), 0,
            [RagCitation(source="Media A", excerpt="risque faible mais reel")],
        )
        assert "SOURCES" in prompt
        assert "risque faible mais reel" in prompt
        assert "rag_citations" in prompt

    def test_prompt_omits_sources_without_citations(self):
        prompt = build_user_prompt(self._agent(), "Guerre mondiale?", self._state(), 0)
        assert "SOURCES (" not in prompt


class TestFrozenCorpus:
    def test_corpus_loads_and_indexes(self):
        docs = load_corpus()
        assert len(docs) >= 5
        assert all(d.text for d in docs)
        pipe = RagPipeline.build()
        n = pipe.index_corpus(docs)
        assert n >= len(docs)
        # A topical query should surface the matching source.
        cites = pipe.retrieve("detroit d'Ormuz petrole iran", top_k=3)
        assert any("ormuz" in c.excerpt.lower() for c in cites)

    def test_no_note_is_attributed_to_an_institution(self):
        # They once carried these names, which never wrote them.
        names = r"\b(rand|crisis group|sipri|chatham|carnegie|reuters|le rapport)\b"
        for doc in load_corpus():
            assert doc.source == "Note synthetique"
            assert not re.search(names, f"{doc.doc_id} {doc.title} {doc.text}".lower())

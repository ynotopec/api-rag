import asyncio

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import app


@pytest.mark.parametrize("query", ["RAG_TOP_K", "erreur 503", "bonjour Kubernetes"])
def test_short_queries_search_by_default(monkeypatch, query):
    monkeypatch.setattr(app, "ENABLE_QUERY_CLASSIFICATION", True)
    assert asyncio.run(app._classify_query(query)) == "RAG"


def test_greeting_bypass_can_be_disabled(monkeypatch):
    monkeypatch.setattr(app, "ENABLE_QUERY_CLASSIFICATION", True)
    assert asyncio.run(app._classify_query(" Bonjour ! ")) == "CHAT"
    monkeypatch.setattr(app, "ENABLE_QUERY_CLASSIFICATION", False)
    assert asyncio.run(app._classify_query("Bonjour")) == "RAG"


def test_one_vote_per_ranking_and_distinct_parents(monkeypatch):
    first, second = [
        Document(page_content="same command", metadata={"parent_chunk_id": key})
        for key in ("one", "two")
    ]
    monkeypatch.setattr(app, "_parent_docs", {
        key: Document(page_content=key) for key in ("one", "two")
    })
    ranked = app._reciprocal_rank_fusion([[first, second, second], [first]])
    assert ranked == [first, second]
    assert [doc.page_content for doc in app._expand_parent_chunks(ranked)] == ["one", "two"]
    assert app._reciprocal_rank_fusion([[first, second, second]]) == [first, second]


def test_fallback_keeps_different_sources(monkeypatch):
    monkeypatch.setattr(app, "_parent_docs", {})
    docs = [Document(page_content="shared", metadata={"source": s}) for s in ("a", "b")]
    assert len(app._expand_parent_chunks(app._reciprocal_rank_fusion([docs]))) == 2


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(i), 0.0] for i in range(len(texts))]

    def embed_query(self, text):
        return [0.0, 0.0]


def test_hybrid_pipeline_preserves_rank_scores_and_formatting(monkeypatch):
    # Dense ranking A, B, C. Lexical ranking D, A. Expect A, D, B, C.
    yaml = "service:\n  name: RAG_TOP_K\n  replicas: 2"
    docs = [
        Document(page_content=text, metadata={"source": source, "parent_chunk_id": source})
        for source, text in zip("ABCDE", [yaml, "beta", "gamma", "RAG_TOP_K", "other"])
    ]
    vector = app.FAISS.from_documents(docs, FixedEmbeddings())
    bm25 = app.BM25Retriever.from_documents(docs, k=5)
    assert app._lexical_matches(bm25, "unknown") == []
    monkeypatch.setattr(app, "_vector", vector)
    monkeypatch.setattr(app, "_bm25_retriever", bm25)
    monkeypatch.setattr(app, "_parent_docs", {d.metadata["source"]: d for d in docs})
    monkeypatch.setattr(app, "ENABLE_HYBRID_SEARCH", True)
    monkeypatch.setattr(app, "ENABLE_RERANKING", False)
    monkeypatch.setattr(app, "RAG_QUERY_STRATEGY", "simple")
    monkeypatch.setattr(app, "MMR_K", 3)
    monkeypatch.setattr(app, "RAG_TOP_K", 5)
    messages = [app.ChatMessage(role="user", content="RAG_TOP_K")]
    result = asyncio.run(app._retrieve_pipeline(messages))
    chunks = result["chunks"]
    assert [c["source"] for c in chunks] == list("ADBC")
    assert chunks[0]["score"] == 0.0
    assert chunks[1]["score"] is None
    assert "_retrieval_score" not in vector.similarity_search("RAG_TOP_K", k=1)[0].metadata
    assert yaml in result["context"]
    assert chunks[0]["matched_excerpt"] == yaml
    assert app._build_citations(chunks)[0]["document"] == [yaml]
    assert "  >   replicas: 2" in app._format_chunks_trace(chunks)

    monkeypatch.setattr(app, "ENABLE_HYBRID_SEARCH", False)
    dense = asyncio.run(app._retrieve_pipeline(messages))
    assert [c["source"] for c in dense["chunks"]] == list("ABC")


def test_rewrite_and_hyde_each_contribute_a_ranking(monkeypatch):
    first, second = [Document(page_content=text) for text in ("first", "second")]

    class Vector:
        def similarity_search_with_score(self, query, k):
            return [(first, 0.1), (second, 0.2)]

        def similarity_search(self, query, k):
            return {"rewrite": [second], "hyde": [second]}[query]

    async def rewrite(history, query):
        return "rewrite"

    async def hyde(query):
        return "hyde"

    monkeypatch.setattr(app, "_vector", Vector())
    monkeypatch.setattr(app, "_rewrite_query", rewrite)
    monkeypatch.setattr(app, "_hyde_expand", hyde)
    monkeypatch.setattr(app, "ENABLE_HYBRID_SEARCH", False)
    monkeypatch.setattr(app, "ENABLE_RERANKING", False)
    monkeypatch.setattr(app, "RAG_QUERY_STRATEGY", "rewrite+hyde")
    monkeypatch.setattr(app, "RAG_TOP_K", 2)
    messages = [app.ChatMessage(role="user", content="find this procedure")]
    chunks = asyncio.run(app._retrieve_pipeline(messages))["chunks"]
    assert [c["excerpt"] for c in chunks] == ["second", "first"]
    assert chunks[0]["score"] == 0.2

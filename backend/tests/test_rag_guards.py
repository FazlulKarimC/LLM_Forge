"""
Tests for RAG runtime guards.
"""

import json

import pytest

from app.services.rag_service import BM25Index, RAGPipeline


class DummyEmbedder:
    def embed_single(self, text):  # pragma: no cover - not used in this test
        raise AssertionError("embed_single should not be called during load_knowledge_base")


class DummyReranker:
    pass


class MissingCollectionStore:
    _collection = "missing_collection"

    def count(self, strict: bool = False):
        if strict:
            raise RuntimeError("Collection doesn't exist")
        return 0


class EmptyCollectionStore:
    _collection = "empty_collection"

    def count(self, strict: bool = False):
        return 0


def _write_articles(tmp_path):
    articles_path = tmp_path / "articles.json"
    articles_path.write_text(
        json.dumps([{"title": "Doc", "text": "alpha beta gamma delta"}]),
        encoding="utf-8",
    )
    return str(articles_path)


def test_load_knowledge_base_raises_clear_error_for_missing_qdrant_collection(tmp_path):
    pipeline = RAGPipeline(
        embedding_service=DummyEmbedder(),
        qdrant_store=MissingCollectionStore(),
        bm25_index=BM25Index(),
        reranker=DummyReranker(),
    )

    with pytest.raises(RuntimeError, match="Run `python scripts/build_index.py` before using RAG"):
        pipeline.load_knowledge_base(articles_path=_write_articles(tmp_path))


def test_load_knowledge_base_raises_clear_error_for_empty_qdrant_collection(tmp_path):
    pipeline = RAGPipeline(
        embedding_service=DummyEmbedder(),
        qdrant_store=EmptyCollectionStore(),
        bm25_index=BM25Index(),
        reranker=DummyReranker(),
    )

    with pytest.raises(RuntimeError, match="is empty"):
        pipeline.load_knowledge_base(articles_path=_write_articles(tmp_path))


@pytest.mark.asyncio
async def test_rag_enabled_flag_gates_benchmark_preflight_and_capabilities(monkeypatch):
    from httpx import ASGITransport, AsyncClient
    from app.core.config import settings
    from app.main import create_application
    from app.schemas.experiment import ExperimentConfig, RAGConfig
    from app.services.benchmark_preflight import validate_benchmark

    cfg = ExperimentConfig(
        model_name="mock-model",
        dataset_name="sample",
        num_samples=2,
        rag=RAGConfig(retrieval_method="naive", top_k=3),
    )

    monkeypatch.setattr(settings, "RAG_ENABLED", False)
    with pytest.raises(ValueError, match="RAG_ENABLED=true"):
        validate_benchmark(cfg)

    async with AsyncClient(transport=ASGITransport(app=create_application()), base_url="http://test") as client:
        caps_off = (await client.get("/api/v1/capabilities")).json()
    assert caps_off["benchmarks"]["rag_enabled"] is False

    monkeypatch.setattr(settings, "RAG_ENABLED", True)
    budget = validate_benchmark(cfg)
    assert budget["selected_cases"] == 2

    async with AsyncClient(transport=ASGITransport(app=create_application()), base_url="http://test") as client:
        caps_on = (await client.get("/api/v1/capabilities")).json()
    assert caps_on["benchmarks"]["rag_enabled"] is True

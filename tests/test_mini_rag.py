"""迷你 RAG 流水线（零 Key NumPy 实现）基线测试。"""

import mini_rag_from_scratch as rag
import numpy as np


class TestTokenizeEmbed:
    def test_tokenize_mixed(self):
        tokens = rag.tokenize("RAG 检索 enhanced retrieval")
        assert "rag" in tokens
        assert "检索" in tokens
        assert "enhanced" in tokens

    def test_embed_normalized(self):
        vec = rag.embed("测试文本")
        assert vec.shape == (rag.DIM,)
        assert np.isclose(np.linalg.norm(vec), 1.0)

    def test_embed_deterministic(self):
        assert np.array_equal(rag.embed("hello"), rag.embed("hello"))


class TestChunking:
    def test_split_with_overlap(self):
        text = "a" * 100
        chunks = rag.split_text(text, chunk_size=30, overlap=10)
        assert len(chunks) > 1
        assert all(len(c) <= 30 for c in chunks)

    def test_short_text_single_chunk(self):
        assert rag.split_text("短文本", chunk_size=50) == ["短文本"]

    def test_empty_text(self):
        assert rag.split_text("") == []


class TestRetrieval:
    def _rag(self):
        r = rag.MiniRAG()
        r.index(rag.DOCS, chunk_size=50, overlap=10)
        return r

    def test_index_creates_chunks(self):
        assert len(self._rag().chunks) > 0

    def test_retrieve_returns_scored_chunks(self):
        results = self._rag().retrieve("RAG 检索增强", top_k=2)
        assert len(results) == 2
        assert all(isinstance(score, float) for _, score in results)

    def test_retrieve_empty_index(self):
        assert rag.MiniRAG().retrieve("anything") == []

    def test_answer_has_sources(self):
        result = self._rag().answer("分块的作用")
        assert result["answer"]
        assert len(result["sources"]) > 0


class TestEvaluation:
    def _rag(self):
        r = rag.MiniRAG()
        r.index(rag.DOCS, chunk_size=50, overlap=10)
        return r

    def test_evaluate_returns_metrics(self):
        metrics = rag.evaluate(self._rag(), rag.SAMPLES)
        assert 0 <= metrics["context_recall"] <= 1
        assert 0 <= metrics["answer_relevance"] <= 1

    def test_evaluate_empty_samples(self):
        assert rag.evaluate(self._rag(), []) == {
            "context_recall": 0.0,
            "answer_relevance": 0.0,
        }

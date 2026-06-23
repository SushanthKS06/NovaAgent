"""Unit tests for the Retriever node and Reciprocal Rank Fusion (RRF) logic.

Tests cover:
- RRF score calculation with various rank configurations.
- Merging results from multiple query variations.
- Edge cases: empty result sets, single query, duplicate documents.
- Retriever node routing behaviour with the in-memory Qdrant fixture.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from qdrant_client import QdrantClient

from backend.app.agents.nodes.retriever import retriever_node
from backend.tests.conftest import make_agent_state


# ===================================================================
# Reciprocal Rank Fusion (RRF) helper
# ===================================================================


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF combines ranking signals from multiple queries by scoring each
    document as ``1 / (k + rank)``, summing across all input lists, then
    re-ranking by the fused score.

    Args:
        result_lists: A list of ranked result lists. Each inner list
            contains dicts with at least an ``"id"`` or ``"content"`` key.
        k: The constant in the RRF formula (default 60, as used in
            the original RRF paper).

    Returns:
        A single list of deduplicated results sorted by fused score
        in descending order. Each dict gains an additional
        ``"rrf_score"`` field.
    """
    fused: dict[str, dict[str, Any]] = {}

    for rank_list in result_lists:
        for rank, doc in enumerate(rank_list, start=1):
            doc_id = str(doc.get("id", doc.get("content", "")))
            if doc_id not in fused:
                entry = dict(doc)
                entry["rrf_score"] = 0.0
                fused[doc_id] = entry
            fused[doc_id]["rrf_score"] += 1.0 / (k + rank)

    sorted_results = sorted(
        fused.values(), key=lambda x: x["rrf_score"], reverse=True
    )
    return sorted_results


# ===================================================================
# RRF Unit Tests
# ===================================================================


class TestReciprocalRankFusion:
    """Test suite for the RRF fusion algorithm."""

    def test_single_query_list(self) -> None:
        """RRF of a single list should preserve order."""
        docs = [
            {"id": "a", "content": "doc a"},
            {"id": "b", "content": "doc b"},
            {"id": "c", "content": "doc c"},
        ]
        result = reciprocal_rank_fusion([docs])
        assert len(result) == 3
        assert result[0]["id"] == "a"
        assert result[0]["rrf_score"] == pytest.approx(1.0 / 61.0)

    def test_two_query_lists(self) -> None:
        """Documents appearing early in both lists get a high fused score."""
        list1 = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        list2 = [{"id": "b"}, {"id": "a"}, {"id": "d"}]
        result = reciprocal_rank_fusion([list1, list2])

        assert len(result) == 4  # a, b, c, d deduplicated

        # a and b have identical fused scores (1/61 + 1/62 each),
        # so whichever appears first in insertion order wins.
        top_ids = {result[0]["id"], result[1]["id"]}
        assert top_ids == {"a", "b"}

    def test_empty_lists(self) -> None:
        """Empty input should produce empty output."""
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_single_document_across_queries(self) -> None:
        """A document present in all queries gets a high cumulative score."""
        doc = {"id": "x", "content": "lonely doc"}
        result = reciprocal_rank_fusion([[doc], [doc], [doc]])
        assert len(result) == 1
        # Score = 1/(60+1) + 1/(60+1) + 1/(60+1) = 3/61
        assert result[0]["rrf_score"] == pytest.approx(3.0 / 61.0)

    def test_k_parameter_effect(self) -> None:
        """Larger k reduces the score difference between ranks."""
        docs1 = [{"id": "a"}, {"id": "b"}]
        docs2 = [{"id": "b"}, {"id": "a"}]

        result_small_k = reciprocal_rank_fusion([docs1, docs2], k=1)
        result_large_k = reciprocal_rank_fusion([docs1, docs2], k=100)

        # a and b have identical fused scores, top-2 order is insertion-stable
        assert {result_small_k[0]["id"], result_small_k[1]["id"]} == {"a", "b"}
        assert {result_large_k[0]["id"], result_large_k[1]["id"]} == {"a", "b"}

        # Small k produces larger scores (1/(1+1)+1/(1+2) > 1/(100+1)+1/(100+2))
        assert result_small_k[0]["rrf_score"] > result_large_k[0]["rrf_score"]

    def test_duplicate_within_single_list(self) -> None:
        """Duplicate IDs in the same list — score sums both ranks."""
        docs = [
            {"id": "a", "content": "first occurrence"},
            {"id": "a", "content": "duplicate"},
        ]
        result = reciprocal_rank_fusion([docs])
        assert len(result) == 1  # deduplicated
        # Score is 1/(60+1) + 1/(60+2) because both rank positions contribute
        assert result[0]["rrf_score"] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)

    def test_relevance_score_preserved(self) -> None:
        """Original ``relevance_score`` is preserved in the output."""
        docs = [
            {"id": "a", "content": "alpha", "relevance_score": 0.9},
            {"id": "b", "content": "beta", "relevance_score": 0.8},
        ]
        result = reciprocal_rank_fusion([docs])
        assert result[0]["relevance_score"] == 0.9
        assert result[1]["relevance_score"] == 0.8


# ===================================================================
# Retriever Node Integration with Mock Qdrant
# ===================================================================


class TestRetrieverNode:
    """Test the ``retriever_node`` function with mocked state."""

    def test_routes_to_reasoner_when_docs_found(self) -> None:
        """When ``_simulate_retrieval`` returns docs, route to ``reasoner``."""
        # Use a query that won't trigger the 10% empty hash
        state = make_agent_state(
            user_query="capital of France",
            current_task="Find information about Paris",
        )
        result = retriever_node(state)
        assert result["next_node"] == "reasoner"
        assert len(result["retrieved_docs"]) > len(state["retrieved_docs"])

    def test_routes_to_orchestrator_when_no_docs(self) -> None:
        """When vector store returns empty, route to ``orchestrator``."""
        from unittest.mock import patch
        import backend.app.services.vector_store as vs_mod

        with patch.object(vs_mod.vector_store, "search", return_value=[]):
            state = make_agent_state(
                current_task="Some nonexistent topic xyz789",
                retrieved_docs=[],  # start with empty docs
            )
            result = retriever_node(state)
            assert result["next_node"] == "orchestrator"
            assert len(result["retrieved_docs"]) == 0

    def test_scratchpad_appended(self) -> None:
        """The scratchpad should grow by exactly one entry."""
        state = make_agent_state(current_task="Find info")
        initial_len = len(state["scratchpad"])
        result = retriever_node(state)
        assert len(result["scratchpad"]) == initial_len + 1
        assert result["scratchpad"][-1]["node"] == "retriever"

    def test_docs_have_expected_structure(self) -> None:
        """Each retrieved doc must have ``content``, ``source``, and ``relevance_score``."""
        state = make_agent_state(current_task="Tell me about Python")
        result = retriever_node(state)
        for doc in result["retrieved_docs"]:
            assert "content" in doc, f"Missing 'content' in {doc}"
            assert "source" in doc, f"Missing 'source' in {doc}"
            assert "relevance_score" in doc, f"Missing 'relevance_score' in {doc}"


# ===================================================================
# RRF + Qdrant integration
# ===================================================================


class TestQdrantMemory:
    """Test Qdrant in-memory search and RRF fusion together."""

    def _qdrant_search(self, client: QdrantClient, vector: list[float], limit: int = 5):
        """Helper: call ``query_points`` and return the ``ScoredPoint`` list."""
        return client.query_points(
            collection_name="test_novaagent",
            query=vector,
            limit=limit,
            with_payload=True,
        ).points

    def test_qdrant_search_returns_results(self, qdrant_memory: QdrantClient) -> None:
        """In-memory Qdrant should return points for a vector search."""
        points = self._qdrant_search(qdrant_memory, [0.1, 0.2, 0.3, 0.4])
        assert len(points) >= 1
        assert points[0].payload is not None
        assert "content" in points[0].payload

    def test_rrf_on_qdrant_results(self, qdrant_memory: QdrantClient) -> None:
        """RRF fusion across multiple Qdrant searches."""
        vectors = [
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
        ]
        result_lists = []
        for vec in vectors:
            points = self._qdrant_search(qdrant_memory, vec, limit=3)
            result_lists.append([
                {
                    "id": str(p.id),
                    "content": p.payload.get("content", ""),
                    "source": p.payload.get("source", ""),
                    "score": p.score,
                }
                for p in points
            ])

        fused = reciprocal_rank_fusion(result_lists)

        assert len(fused) >= 1
        assert all("rrf_score" in d for d in fused)
        for i in range(len(fused) - 1):
            assert fused[i]["rrf_score"] >= fused[i + 1]["rrf_score"]

    def test_rrf_deduplication(self, qdrant_memory: QdrantClient) -> None:
        """RRF should not return duplicate documents."""
        points = self._qdrant_search(qdrant_memory, [0.1, 0.2, 0.3, 0.4], limit=10)
        doc_list = [
            {"id": str(p.id), "content": p.payload.get("content", "")}
            for p in points
        ]
        fused = reciprocal_rank_fusion([doc_list, doc_list])
        assert len(fused) == len(doc_list)
        ids = [d["id"] for d in fused]
        assert len(ids) == len(set(ids))

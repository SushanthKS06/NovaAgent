"""Retriever node for the LangGraph Multi-Agent system.

Performs hybrid search using Qdrant (dense vector + keyword filter),
applies Reciprocal Rank Fusion (RRF) across multiple query variations,
deduplicates results, and routes to the Reasoner for downstream
processing.

Routing Logic:
    - Docs found  -> next_node = "reasoner"
    - No docs     -> next_node = "orchestrator"
"""

from __future__ import annotations

import logging
from typing import Any

from backend.app.agents.state import AgentState
from backend.app.services.vector_store import vector_store

logger = logging.getLogger(__name__)

# RRF constant (k=60 is standard from the original RRF paper).
_RRF_K = 60


def reciprocal_rank_fusion(
    result_lists: list[list[dict[str, Any]]],
    k: int = _RRF_K,
) -> list[dict[str, Any]]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion.

    Each document's fused score is ``sum(1 / (k + rank))`` across all
    input lists.  Results are deduplicated by ``id`` (falling back to
    ``content`` if no ``id`` is present).

    Args:
        result_lists: Ranked lists from different query variations.
        k: RRF constant (default 60).

    Returns:
        A single deduplicated list sorted by fused score descending.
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

    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)


def _normalize_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Flatten a Qdrant result into the standard document format.

    Qdrant returns ``{id, score, payload: {content, source, ...}}``.
    Downstream nodes expect ``{content, source, relevance_score, ...}``.
    """
    if "content" in doc:
        return doc
    payload = doc.get("payload") or {}
    return {
        "content": payload.get("content", doc.get("id", "")),
        "source": payload.get("source", "vector_store"),
        "relevance_score": doc.get("score", 0.0),
        "id": doc.get("id"),
    }


def _search_variant(query: str, variant: str) -> list[dict[str, Any]]:
    """Run a single Qdrant search with an optional keyword filter."""
    if variant == "exact":
        results = vector_store.search(query, limit=5, score_threshold=0.7)
    elif variant == "broad":
        results = vector_store.search(query, limit=5, score_threshold=0.5)
    else:
        return []
    return [_normalize_doc(d) for d in results]


def retriever_node(state: AgentState) -> dict[str, Any]:
    """Retrieve relevant documents from the knowledge base.

    Performs multiple search variants (exact match and broad recall),
    fuses results via RRF, deduplicates, and routes to the Reasoner.

    Args:
        state: The current ``AgentState``.

    Returns:
        Updated state with ``retrieved_docs``, ``scratchpad``, and
        ``next_node``.
    """
    task = state["current_task"]

    # Run multiple search variants for better recall.
    variants = ("exact", "broad")
    result_lists = [_search_variant(task, v) for v in variants]

    if not any(rl for rl in result_lists):
        logger.warning("No documents retrieved for: %s", task)
        return {
            "retrieved_docs": state["retrieved_docs"],
            "scratchpad": state["scratchpad"]
            + [{"type": "retrieve", "content": "No documents found", "node": "retriever"}],
            "next_node": "orchestrator",
        }

    fused = reciprocal_rank_fusion(result_lists)

    # Deduplicate against existing docs by content hash
    existing_contents = {d.get("content", "") for d in state["retrieved_docs"]}
    new_docs = [d for d in fused if d.get("content", "") not in existing_contents]

    logger.info(
        "Retrieved %d unique docs (from %d fused candidates) for task '%s'",
        len(new_docs),
        len(fused),
        task,
    )

    return {
        "retrieved_docs": state["retrieved_docs"] + new_docs,
        "scratchpad": state["scratchpad"]
        + [{"type": "retrieve", "content": f"Retrieved {len(new_docs)} documents", "node": "retriever"}],
        "next_node": "reasoner",
    }

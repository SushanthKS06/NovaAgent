"""Shared pytest fixtures for the NovaAgent test suite.

Provides mocked LLM engines, in-memory Qdrant instances, and a
fully wired FastAPI test application so that integration tests
require zero external dependencies.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Optional

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from backend.app.agents.graph import NovaGraph
from backend.app.agents.state import AgentState
from backend.app.api.routes.chat import router as chat_router
from backend.app.services.llm_engine import LLMEngine, LLMResponse

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TEST_QUERIES = {
    "retrieval": "What is the capital of France?",
    "reasoning": "Explain quantum entanglement in simple terms.",
    "code": "Write a Python function to sort a list.",
    "empty_docs": "zzzzzzzznonexistent",
}

# ---------------------------------------------------------------------------
# Mock LLM Engine
# ---------------------------------------------------------------------------


class MockLLMProvider:
    """A deterministic LLM provider that returns canned JSON responses.

    Detects which agent node is calling based on unique markers in the
    **system prompt** (not the formatted template), then routes to the
    appropriate response generator.  This avoids false matches caused
    by template text keywords.
    """

    # Unique node identifiers present in each node's ``system_prompt``.
    _NODE_MARKERS: dict[str, str] = {
        "orchestrator": "task orchestrator",
        "reasoner": "deep reasoning engine",
        "judge": "quality assurance judge",
    }

    def __init__(self, responses: Optional[dict[str, str]] = None) -> None:
        self.responses = responses or {}

    async def generate(
        self,
        prompt: str = "",
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stream: bool = False,
        **kwargs: Any,
    ) -> LLMResponse:
        content = self.responses.get(prompt)
        if content is not None:
            return LLMResponse(
                content=content, input_tokens=50, output_tokens=30,
                model="mock-model", provider="mock",
            )

        sp_lower = system_prompt.lower()

        # --- Orchestrator ---
        if self._NODE_MARKERS["orchestrator"] in sp_lower:
            return self._handle_orchestrator(prompt)

        # --- Reasoner ---
        if self._NODE_MARKERS["reasoner"] in sp_lower:
            return self._handle_reasoner(prompt)

        # --- Judge ---
        if self._NODE_MARKERS["judge"] in sp_lower:
            return self._handle_judge()

        return self._handle_fallback()

    # ------------------------------------------------------------------
    # Response generators (each receives the formatted prompt)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_orch_query(prompt: str) -> str:
        """Extract the raw user query from the formatted orchestrator prompt."""
        marker = "user query carefully:"
        idx = prompt.lower().find(marker)
        if idx != -1:
            return prompt[idx + len(marker):].split("\n")[0].strip()
        return prompt

    @staticmethod
    def _extract_reasoner_task(prompt: str) -> str:
        """Extract the current task from the formatted reasoner prompt.

        After the V2 fix, the prompt contains ``Current task: <task>``.
        """
        marker = "current task:"
        idx = prompt.lower().find(marker)
        if idx != -1:
            return prompt[idx + len(marker):].split("\n")[0].strip()
        return prompt

    def _handle_orchestrator(self, prompt: str) -> LLMResponse:
        """Return a sub-task decomposition appropriate for the user query."""
        pl = self._extract_orch_query(prompt)
        if any(kw in pl for kw in ("code", "function", "sort", "implement")):
            content = json.dumps({
                "sub_tasks": [
                    {"task": "Write code to fulfill the request", "type": "execute"},
                ],
                "next_node": "executor",
            })
        elif any(kw in pl for kw in ("search", "find", "capital", "retrieve", "document")):
            content = json.dumps({
                "sub_tasks": [
                    {"task": "Retrieve relevant information", "type": "retrieve"},
                    {"task": "Synthesize the answer", "type": "reason"},
                ],
                "next_node": "retriever",
            })
        else:
            content = json.dumps({
                "sub_tasks": [
                    {"task": "Reason about the query", "type": "reason"},
                ],
                "next_node": "reasoner",
            })
        return self._response(content)

    def _handle_reasoner(self, prompt: str) -> LLMResponse:
        """Return a CoT reasoning result appropriate for the current task."""
        pl = self._extract_reasoner_task(prompt)
        if any(kw in pl for kw in ("code", "function", "implement")):
            content = json.dumps({
                "scratchpad_entry": "Writing Python code...",
                "code_block": "def add(a,b): return a+b\n\nresult = add(1,2)",
                "final_answer": "",
                "next_node": "executor",
            })
        elif "quantum" in pl:
            content = json.dumps({
                "scratchpad_entry": "Reasoning step-by-step...",
                "code_block": "",
                "final_answer": "Quantum entanglement is a physical phenomenon between particles...",
                "next_node": "judge",
            })
        else:
            content = json.dumps({
                "scratchpad_entry": "General reasoning...",
                "code_block": "",
                "final_answer": "Here is the answer to your query.",
                "next_node": "judge",
            })
        return self._response(content)

    def _handle_judge(self) -> LLMResponse:
        """Always accept with a high confidence score."""
        return self._response(json.dumps({
            "confidence_score": 0.95,
            "verdict": "accept",
            "reasoning": "Answer meets quality criteria.",
        }))

    def _handle_fallback(self) -> LLMResponse:
        return self._response(json.dumps({
            "scratchpad_entry": "Fallback reasoning.",
            "code_block": "",
            "final_answer": "Fallback answer.",
            "next_node": "judge",
        }))

    @staticmethod
    def _response(content: str) -> LLMResponse:
        return LLMResponse(
            content=content,
            input_tokens=50,
            output_tokens=30,
            model="mock-model",
            provider="mock",
        )


@pytest.fixture
def mock_llm_provider() -> MockLLMProvider:
    """Fixture returning a fresh ``MockLLMProvider`` instance."""
    return MockLLMProvider()


@pytest.fixture
def mock_llm_engine(mock_llm_provider: MockLLMProvider) -> LLMEngine:
    """Fixture building an ``LLMEngine`` with a single mock provider.

    The engine is configured so that ``generate()`` delegates to
    ``MockLLMProvider`` exclusively.
    """
    from backend.app.services.llm_engine import LLMConfig

    engine = LLMEngine.__new__(LLMEngine)
    engine._providers = {"mock": mock_llm_provider}
    engine._fallback_order = ["mock"]
    return engine


# ---------------------------------------------------------------------------
# In-Memory Qdrant
# ---------------------------------------------------------------------------


@pytest.fixture
def qdrant_memory() -> QdrantClient:
    """Fixture creating an in-memory Qdrant instance.

    Uses the ``":memory:"`` path so no external Qdrant process is needed.
    A collection named ``"test_novaagent"`` is created with 4-dimensional
    vectors for lightweight testing.
    """
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="test_novaagent",
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    # Insert a few sample points
    points = [
        PointStruct(
            id=1,
            vector=[0.1, 0.2, 0.3, 0.4],
            payload={
                "content": "Paris is the capital of France.",
                "source": "geography_db",
            },
        ),
        PointStruct(
            id=2,
            vector=[0.5, 0.6, 0.7, 0.8],
            payload={
                "content": "Quantum entanglement describes correlated particles.",
                "source": "physics_db",
            },
        ),
        PointStruct(
            id=3,
            vector=[0.9, 0.1, 0.2, 0.3],
            payload={
                "content": "Python is a high-level programming language.",
                "source": "programming_db",
            },
        ),
    ]
    client.upsert(collection_name="test_novaagent", points=points)
    return client


# ---------------------------------------------------------------------------
# NovaGraph with mock LLM injections
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def nova_graph(mock_llm_engine: LLMEngine) -> AsyncGenerator[NovaGraph, None]:
    """Fixture providing a compiled ``NovaGraph`` with mocked LLM responses.

    The ``LLMEngine`` is injected with a ``MockLLMProvider`` that returns
    node-appropriate JSON based on prompt content keywords.
    ``vector_store`` is already mocked by the ``_mock_vector_store``
    autouse fixture.
    """
    graph = NovaGraph(llm_engine=mock_llm_engine).build()
    yield graph


# ---------------------------------------------------------------------------
# Test FastAPI Application
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def test_app(nova_graph: NovaGraph) -> AsyncGenerator[FastAPI, None]:
    """Fixture building a minimal FastAPI app with the chat router wired.

    The global ``_graph`` singleton in the chat module is replaced with
    the test's ``nova_graph`` before yielding the app.
    """
    from fastapi import FastAPI
    import backend.app.api.routes.chat as chat_mod

    app = FastAPI(title="NovaAgent Test")

    # Override the singleton graph used by the chat endpoint
    chat_mod._graph = nova_graph

    app.include_router(chat_router, prefix="/api/v1")

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": "test"}

    yield app


# ---------------------------------------------------------------------------
# Auto-use: mock vector_store for ALL tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_vector_store() -> Generator[None, None, None]:
    """Patch ``vector_store.search`` so no Qdrant server is needed.

    Applies to every test in the suite automatically.
    """
    from unittest.mock import patch
    import backend.app.services.vector_store as vs_mod

    def _search(
        query: str,
        limit: int = 10,
        score_threshold: float = 0.0,
        filter_conditions: dict | None = None,
    ) -> list[dict]:
        return [
            {
                "id": "mock-1",
                "score": 0.95,
                "payload": {
                    "content": f"Mock result for: {query}",
                    "source": "test_db",
                },
            },
        ]

    with patch.object(vs_mod.vector_store, "search", side_effect=_search):
        yield


from fastapi import FastAPI


@pytest_asyncio.fixture
async def async_client(test_app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    """Fixture providing an ``httpx.AsyncClient`` pointed at the test app.

    Uses ``ASGITransport`` so no server process needs to be running.
    """
    transport = ASGITransport(app=test_app)  # type: ignore[arg-type]
    async with AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client


# ---------------------------------------------------------------------------
# Sample AgentState factory
# ---------------------------------------------------------------------------


def make_agent_state(**overrides: Any) -> AgentState:
    """Build a default ``AgentState`` with optional overrides.

    Args:
        **overrides: Fields to override in the default state.

    Returns:
        An ``AgentState`` dict suitable for testing individual nodes.
    """
    state: AgentState = {
        "user_query": "What is the capital of France?",
        "current_task": "Research the capital of France",
        "retrieved_docs": [
            {
                "content": "Paris is the capital of France.",
                "source": "geography_db",
                "relevance_score": 0.95,
            },
        ],
        "scratchpad": [
            {
                "type": "orchestrate",
                "content": "Decomposed query into sub-tasks.",
                "node": "orchestrator",
            },
        ],
        "final_answer": None,
        "confidence_score": 0.0,
        "iteration": 0,
        "next_node": "orchestrator",
    }
    state.update(**overrides)
    return state

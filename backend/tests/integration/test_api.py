"""Integration tests for the NovaAgent API ``/stream`` SSE endpoint.

Uses ``httpx.AsyncClient`` with ``ASGITransport`` to test the FastAPI
app in-process.  No external server or dependencies required.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from httpx import AsyncClient

from backend.tests.conftest import TEST_QUERIES


class TestChatStreamSSE:
    """Integration test suite for ``POST /api/v1/chat/stream``."""

    STREAM_URL = "/api/v1/chat/stream"

    @pytest.mark.asyncio
    async def test_stream_returns_sse_events(self, async_client: AsyncClient) -> None:
        """The SSE stream should yield at least a ``done`` event."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["reasoning"]},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        events = _parse_sse(response.text)
        event_types = [e["event"] for e in events]
        assert "done" in event_types, f"Expected 'done' event, got {event_types}"

    @pytest.mark.asyncio
    async def test_stream_contains_final_answer(self, async_client: AsyncClient) -> None:
        """The final answer should be present in the ``done`` event."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["reasoning"]},
        )
        done_event = _last_event_of_type(response.text, "done")
        assert done_event is not None, "No done event found"
        assert done_event["data"]["final_answer"] is not None
        assert len(done_event["data"]["final_answer"]) > 0

    @pytest.mark.asyncio
    async def test_stream_contains_step_events(self, async_client: AsyncClient) -> None:
        """The stream should yield at least one ``step`` event."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["reasoning"]},
        )
        events = _parse_sse(response.text)
        step_events = [e for e in events if e["event"] == "step"]
        assert len(step_events) >= 1, "Expected at least 1 step event"

    @pytest.mark.asyncio
    async def test_stream_contains_token_events(self, async_client: AsyncClient) -> None:
        """The stream should yield ``token`` events forming the answer."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["reasoning"]},
        )
        events = _parse_sse(response.text)
        token_events = [e for e in events if e["event"] == "token"]
        assert len(token_events) >= 1, "Expected at least 1 token event"

        # Concatenate tokens and verify they match the final answer
        full_text = "".join(e["data"] for e in token_events)
        done_event = _last_event_of_type(response.text, "done")
        if done_event and done_event["data"]["final_answer"]:
            assert full_text.strip() == done_event["data"]["final_answer"].strip()

    @pytest.mark.asyncio
    async def test_stream_confidence_score(self, async_client: AsyncClient) -> None:
        """The done event must contain a confidence score between 0 and 1."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["reasoning"]},
        )
        done_event = _last_event_of_type(response.text, "done")
        assert done_event is not None
        score = done_event["data"]["confidence_score"]
        assert 0.0 <= score <= 1.0, f"Score {score} out of [0, 1] range"

    @pytest.mark.asyncio
    async def test_stream_with_retrieval_query(self, async_client: AsyncClient) -> None:
        """A retrieval-style query should still complete successfully."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["retrieval"]},
        )
        assert response.status_code == 200
        done_event = _last_event_of_type(response.text, "done")
        assert done_event is not None
        assert done_event["data"]["final_answer"] is not None

    @pytest.mark.asyncio
    async def test_stream_with_code_query(self, async_client: AsyncClient) -> None:
        """A code-generation query should route through Executor node."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": TEST_QUERIES["code"]},
        )
        assert response.status_code == 200
        events = _parse_sse(response.text)
        nodes_visited = {
            e["data"]["node"]
            for e in events
            if e["event"] == "step" and isinstance(e["data"], dict) and "node" in e["data"]
        }
        assert "executor" in nodes_visited, (
            f"Expected 'executor' node in steps, got {nodes_visited}"
        )

    @pytest.mark.asyncio
    async def test_thread_id_isolation(self, async_client: AsyncClient) -> None:
        """Different thread_ids should produce independent results."""
        response_a = await async_client.post(
            self.STREAM_URL,
            json={"query": "Hello", "thread_id": "thread-a"},
        )
        response_b = await async_client.post(
            self.STREAM_URL,
            json={"query": "World", "thread_id": "thread-b"},
        )
        assert response_a.status_code == 200
        assert response_b.status_code == 200

    @pytest.mark.asyncio
    async def test_empty_query_rejected(self, async_client: AsyncClient) -> None:
        """An empty query should return 422 validation error."""
        response = await async_client.post(
            self.STREAM_URL,
            json={"query": ""},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_query_rejected(self, async_client: AsyncClient) -> None:
        """A request without a query field should return 422."""
        response = await async_client.post(
            self.STREAM_URL,
            json={},
        )
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_health_endpoint(self, async_client: AsyncClient) -> None:
        """The /health endpoint should return ok status."""
        response = await async_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data


# ===================================================================
# SSE Parsing Helpers
# ===================================================================


def _parse_sse(raw_text: str) -> list[dict[str, Any]]:
    """Parse SSE-formatted text into a list of event dicts.

    Each line starting with ``data: `` is parsed as JSON.  Events are
    separated by blank lines.

    Args:
        raw_text: The raw response text from the SSE stream.

    Returns:
        A list of parsed event dicts, each with ``"event"`` and
        ``"data"`` keys.
    """
    events: list[dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                try:
                    parsed = json.loads(line[6:])
                    events.append(parsed)
                except json.JSONDecodeError:
                    continue
    return events


def _last_event_of_type(raw_text: str, event_type: str) -> dict[str, Any] | None:
    """Find the last event of a given type in the SSE stream.

    Args:
        raw_text: The raw SSE response text.
        event_type: The event type to search for (e.g. ``"done"``).

    Returns:
        The event dict, or ``None`` if not found.
    """
    for event in reversed(_parse_sse(raw_text)):
        if event["event"] == event_type:
            return event
    return None

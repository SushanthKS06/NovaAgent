"""Chat API routes for the NovaAgent multi-agent system.

Provides a Server-Sent Events (SSE) streaming endpoint that invokes the
LangGraph, emits step-level progress events, and streams the final answer
token-by-token.
"""

import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.agents.graph import NovaGraph
from backend.app.utils.telemetry import track_graph_run

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# ---------------------------------------------------------------------------
# Singleton graph instance (lazy-initialised)
# ---------------------------------------------------------------------------

_graph: Optional[NovaGraph] = None


def get_graph() -> NovaGraph:
    """Return the global ``NovaGraph`` singleton.

    Creates an ``LLMEngine`` from environment variables on first call and
    injects it into the graph.  Subsequent calls return the cached instance.

    Returns:
        The compiled ``NovaGraph`` instance.
    """
    global _graph
    if _graph is None:
        from backend.app.services.llm_engine import LLMEngine
        engine = LLMEngine()
        _graph = NovaGraph(llm_engine=engine).build()
    return _graph


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Request body for the ``POST /chat/stream`` endpoint.

    Attributes:
        query: The user's question or instruction.
        thread_id: Unique conversation identifier.  Pass the same value
            on subsequent turns to maintain conversation continuity.
        max_iterations: Maximum graph node transitions before forced
            termination (safety guard).
    """

    query: str = Field(
        ...,
        min_length=1,
        max_length=32_768,
        description="The user's question or instruction.",
        examples=["What is the capital of France?"],
    )
    thread_id: str = Field(
        default="default",
        description="Unique conversation thread ID for checkpointing.",
        examples=["conv_abc123"],
    )
    max_iterations: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of graph node transitions.",
    )


class SSEEvent(BaseModel):
    """A single Server-Sent Event payload.

    Attributes:
        event: The event type (``"step"``, ``"token"``, ``"done"``,
            ``"error"``).
        data: The event payload as a JSON-encodable value.
    """

    event: str
    data: Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_STEP_LABELS: dict[str, str] = {
    "orchestrator": "Analysing and decomposing query...",
    "retriever": "Searching knowledge base...",
    "reasoner": "Reasoning step-by-step...",
    "executor": "Executing code...",
    "judge": "Evaluating quality...",
}


def _format_sse(event: str, data: Any) -> str:
    """Format a JSON payload as an SSE ``data:`` line.

    Args:
        event: The SSE event type.
        data: A JSON-serialisable value.

    Returns:
        A string like ``data: {"event":"step","data":"..."}\n\n``.
    """
    payload = json.dumps({"event": event, "data": data}, ensure_ascii=False)
    return f"data: {payload}\n\n"


# ---------------------------------------------------------------------------
# Streaming generator
# ---------------------------------------------------------------------------

async def _stream_graph(
    query: str,
    thread_id: str,
    max_iterations: int,
) -> AsyncGenerator[str, None]:
    """Run the graph and yield SSE-formatted events.

    Yields:
        - ``step`` events for each agent node transition.
        - ``token`` events for chunks of the final answer.
        - ``done`` event with summary metadata.
        - ``error`` event if something goes wrong.
    """
    graph = get_graph()

    # Pre-graph step
    yield _format_sse("step", _STEP_LABELS.get("orchestrator", "Starting..."))

    full_answer: Optional[str] = None
    steps_taken: list[dict[str, Any]] = []
    start_time = time.monotonic()

    try:
        with track_graph_run():
            result = await graph.ainvoke(
                query=query,
                thread_id=thread_id,
                max_iterations=max_iterations,
            )
    except Exception as exc:
        logger.exception("Graph invocation failed")
        yield _format_sse("error", {"message": str(exc)})
        return

    elapsed = time.monotonic() - start_time

    # --- Extract steps from scratchpad ---
    scratchpad = result.get("scratchpad", [])
    for entry in scratchpad:
        if isinstance(entry, dict):
            node = entry.get("node", "unknown")
            content = entry.get("content", "")
            step_event = {
                "node": node,
                "label": _STEP_LABELS.get(node, f"Running {node}..."),
                "detail": content,
            }
            steps_taken.append(step_event)
            yield _format_sse("step", step_event)

    # --- Stream final answer as tokens ---
    final_answer = result.get("final_answer")
    if final_answer:
        full_answer = final_answer
        # Simulate token-level streaming (split on whitespace)
        tokens = final_answer.split(" ")
        for i, token in enumerate(tokens):
            prefix = " " if i > 0 else ""
            yield _format_sse("token", f"{prefix}{token}")
            # Small delay to simulate streaming; remove in production
            # or replace with actual token generation from the LLM.
            await asyncio.sleep(0.02)
    else:
        yield _format_sse("token", "I could not produce a confident answer.")

    # --- Done event ---
    done_event = {
        "final_answer": full_answer,
        "confidence_score": result.get("confidence_score", 0.0),
        "steps_taken": steps_taken,
        "iteration": result.get("iteration", 0),
        "elapsed_seconds": round(elapsed, 3),
    }
    yield _format_sse("done", done_event)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/stream")
async def chat_stream(body: ChatRequest) -> StreamingResponse:
    """Stream the multi-agent reasoning process as Server-Sent Events.

    Accepts a user query and returns an SSE stream with three event types:

    - **step**: Emitted when an agent node starts or completes.
      ``data`` contains ``node``, ``label``, and ``detail`` fields.

    - **token**: Emitted for each token of the final answer.
      ``data`` is a string fragment.  Concatenate all tokens to get the
      complete answer.

    - **done**: Terminal event.  ``data`` contains ``final_answer``,
      ``confidence_score``, ``steps_taken``, ``iteration``, and
      ``elapsed_seconds``.

    - **error**: Emitted if the graph invocation fails.  ``data``
      contains an ``message`` field.

    Example client (JavaScript)::

        const eventSource = new EventSource('/chat/stream');
        eventSource.onmessage = (e) => {
            const { event, data } = JSON.parse(e.data);
            if (event === 'token') console.log(data);
            if (event === 'done') console.log('Finished', data);
        };

    Args:
        body: The ``ChatRequest`` with ``query``, ``thread_id``, and
            ``max_iterations``.

    Returns:
        A ``StreamingResponse`` with ``media_type="text/event-stream"``.

    Raises:
        HTTPException(422): If the query is empty or too long.
    """
    logger.info(
        "chat/stream called: query_len=%d, thread=%s",
        len(body.query),
        body.thread_id,
    )

    return StreamingResponse(
        _stream_graph(
            query=body.query,
            thread_id=body.thread_id,
            max_iterations=body.max_iterations,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

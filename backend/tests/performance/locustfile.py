"""Locust load-testing script for the NovaAgent `/stream` endpoint.

Simulates 50 concurrent users sending queries to the SSE streaming
endpoint and measures:

- Request success rate
- P50 / P95 / P99 response latency
- Events per second (step, token, done)
- End-to-end time from first byte to ``done`` event

Usage::

    locust -f backend/tests/performance/locustfile.py \\
        --host http://localhost:8000 \\
        --users 50 \\
        --spawn-rate 5 \\
        --run-time 5m \\
        --headless \\
        --csv=nova_perf

Or via the web UI (no ``--headless``)::

    locust -f backend/tests/performance/locustfile.py \\
        --host http://localhost:8000
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from locust import HttpUser, events, task, between

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Test Data
# ---------------------------------------------------------------------------

QUERIES = [
    "What is the capital of France?",
    "Explain quantum entanglement in simple terms.",
    "Write a Python function to sort a list of integers.",
    "What are the differences between TCP and UDP?",
    "Summarise the theory of general relativity.",
    "How does a transformer model work?",
    "Write a bash script to find large files.",
    "What is the meaning of life?",
    "Explain the concept of recursion with examples.",
    "How do I optimise a PostgreSQL query?",
]

# ---------------------------------------------------------------------------
# Custom event hooks for SSE metrics
# ---------------------------------------------------------------------------

# We track e2e duration per request via a custom event
sse_latencies: list[float] = []


@events.quitting.add_listener
def _log_summary(**kwargs: Any) -> None:
    """Print SSE-specific metrics when Locust finishes."""
    if sse_latencies:
        sorted_lats = sorted(sse_latencies)
        n = len(sorted_lats)
        p50 = sorted_lats[int(n * 0.50)]
        p95 = sorted_lats[int(n * 0.95)]
        p99 = sorted_lats[int(n * 0.99)]
        logger.info(
            "=== SSE End-to-End Latency Summary ===\n"
            "  Samples : %d\n"
            "  P50     : %.3fs\n"
            "  P95     : %.3fs\n"
            "  P99     : %.3fs\n"
            "  Max     : %.3fs",
            n,
            p50,
            p95,
            p99,
            max(sorted_lats),
        )


# ---------------------------------------------------------------------------
# Locust User
# ---------------------------------------------------------------------------


class NovaAgentUser(HttpUser):
    """Simulated user that sends queries to the NovaAgent SSE stream.

    Attributes:
        wait_time: Random wait between requests (1–5 seconds).
    """

    wait_time = between(1, 5)

    @task
    def stream_query(self) -> None:
        """Send a query to ``POST /api/v1/chat/stream`` and consume the SSE stream.

        Measures:
        - Time to first ``data:`` line (TTFB).
        - Number of step / token / done events received.
        - Full end-to-end duration until the ``done`` event.
        """
        import random

        query = random.choice(QUERIES)
        start_time = time.monotonic()
        ttfb: float | None = None

        step_count = 0
        token_count = 0
        final_answer: str | None = None
        confidence: float | None = None

        with self.client.post(
            "/api/v1/chat/stream",
            json={"query": query, "thread_id": f"locust-{random.randint(0, 99999)}"},
            stream=True,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected status: {response.status_code}")
                return

            buffer = ""
            try:
                for chunk in response.iter_bytes():
                    if ttfb is None:
                        ttfb = time.monotonic() - start_time

                    buffer += chunk.decode("utf-8", errors="replace")

                    # Process complete SSE blocks (delimited by \n\n)
                    while "\n\n" in buffer:
                        block, buffer = buffer.split("\n\n", 1)
                        for line in block.split("\n"):
                            if line.startswith("data: "):
                                payload = line[6:]
                                try:
                                    parsed = json.loads(payload)
                                except json.JSONDecodeError:
                                    continue

                                event_type = parsed.get("event")
                                data = parsed.get("data")

                                if event_type == "step":
                                    step_count += 1
                                elif event_type == "token":
                                    token_count += 1
                                elif event_type == "done":
                                    final_answer = data.get("final_answer")
                                    confidence = data.get("confidence_score")
                                elif event_type == "error":
                                    response.failure(
                                        f"SSE error: {data.get('message', 'unknown')}"
                                    )
                                    return
            except Exception as exc:
                response.failure(f"Stream read error: {exc}")
                return

            elapsed = time.monotonic() - start_time
            sse_latencies.append(elapsed)

            # Report custom metrics to Locust
            response.success()

            # Log detailed metrics for debugging (visible in Locust output)
            self.environment.runner.stats.log_request(
                request_type="SSE",
                name="/api/v1/chat/stream",
                response_time=int(elapsed * 1000),
                response_length=len(buffer),
            )

            if final_answer is None:
                logger.warning("Query '%s...' produced no final_answer", query[:40])

            # Fire custom events for granular tracking
            events.request.fire(
                **{
                    "request_type": "SSE_META",
                    "name": "token_count",
                    "response_time": token_count,
                    "response_length": 0,
                    "exception": None,
                    "context": {},
                }
            )
            events.request.fire(
                **{
                    "request_type": "SSE_META",
                    "name": "step_count",
                    "response_time": step_count,
                    "response_length": 0,
                    "exception": None,
                    "context": {},
                }
            )
            if confidence is not None:
                events.request.fire(
                    **{
                        "request_type": "SSE_META",
                        "name": "confidence",
                        "response_time": int(confidence * 100),
                        "response_length": 0,
                        "exception": None,
                        "context": {},
                    }
                )
            if ttfb is not None:
                events.request.fire(
                    **{
                        "request_type": "SSE_META",
                        "name": "ttfb",
                        "response_time": int(ttfb * 1000),
                        "response_length": 0,
                        "exception": None,
                        "context": {},
                    }
                )


# ---------------------------------------------------------------------------
# Command-line shortcut (optional)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print(
        "Run Locust with:\n"
        "  locust -f backend/tests/performance/locustfile.py --host http://localhost:8000",
        file=sys.stderr,
    )

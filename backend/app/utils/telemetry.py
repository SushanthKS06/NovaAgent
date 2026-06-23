"""Telemetry layer for the NovaAgent inference system.

Provides Prometheus-based decorators and metrics collectors for tracking
LLM call latencies and token usage across the multi-agent graph.
"""

import functools
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Histogram, Gauge
except ImportError:
    logger.warning("prometheus_client not installed. Using no-op metric stubs.")

    class _NoOpMetric:
        def labels(self, **kwargs: Any) -> "_NoOpMetric":
            return self

        def inc(self, amount: float = 1) -> None:
            pass

        def observe(self, amount: float) -> None:
            pass

        def set(self, value: float) -> None:
            pass

    Counter = Histogram = Gauge = _NoOpMetric  # type: ignore


# ---------------------------------------------------------------------------
# Prometheus Metric Definitions
# ---------------------------------------------------------------------------

LLM_REQUEST_DURATION = Histogram(
    name="nova_llm_request_duration_seconds",
    documentation="Histogram of LLM request latencies in seconds.",
    labelnames=["provider", "model", "status"],
    buckets=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
)

LLM_REQUEST_TOTAL = Counter(
    name="nova_llm_requests_total",
    documentation="Total number of LLM requests made.",
    labelnames=["provider", "model", "status"],
)

LLM_TOKENS_TOTAL = Counter(
    name="nova_llm_tokens_total",
    documentation="Total number of tokens processed (input + output).",
    labelnames=["provider", "model", "direction"],
)

LLM_CACHE_HITS = Counter(
    name="nova_llm_cache_hits_total",
    documentation="Total number of LLM response cache hits.",
)

NODE_EXECUTION_DURATION = Histogram(
    name="nova_node_execution_duration_seconds",
    documentation="Histogram of agent node execution latencies.",
    labelnames=["node_name"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

ACTIVE_GRAPH_RUNS = Gauge(
    name="nova_active_graph_runs",
    documentation="Number of currently active graph invocations.",
)


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------

def track_latency(
    provider: str = "unknown",
    model: str = "unknown",
) -> Callable:
    """Decorator that measures and records LLM call latency to Prometheus.

    Wraps an async callable and observes the duration on
    ``LLM_REQUEST_DURATION``. Regardless of success or failure, the
    histogram is updated with the appropriate status label.

    Args:
        provider: The LLM provider name (e.g. ``"vllm"``, ``"openai"``,
            ``"deepseek"``).
        model: The model identifier (e.g. ``"gpt-4o"``, ``"deepseek-chat"``).

    Returns:
        The decorated async function.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.monotonic()
            status = "success"
            try:
                result = await func(*args, **kwargs)
                return result
            except Exception:
                status = "error"
                raise
            finally:
                elapsed = time.monotonic() - start
                LLM_REQUEST_DURATION.labels(
                    provider=provider, model=model, status=status
                ).observe(elapsed)
                LLM_REQUEST_TOTAL.labels(
                    provider=provider, model=model, status=status
                ).inc()

        return wrapper

    return decorator


def track_tokens(
    provider: str = "unknown",
    model: str = "unknown",
) -> Callable:
    """Decorator that records LLM token counts to Prometheus.

    Expects the wrapped function to return a dict with keys
    ``"input_tokens"`` and ``"output_tokens"`` (or a response object
    with those attributes). The counts are recorded on
    ``LLM_TOKENS_TOTAL``.

    Args:
        provider: The LLM provider name.
        model: The model identifier.

    Returns:
        The decorated async function.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = await func(*args, **kwargs)

            if isinstance(result, dict):
                input_tokens = result.get("input_tokens", 0) or 0
                output_tokens = result.get("output_tokens", 0) or 0
            elif hasattr(result, "usage"):
                input_tokens = getattr(result.usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(result.usage, "completion_tokens", 0) or 0
            else:
                input_tokens = 0
                output_tokens = 0

            if input_tokens:
                LLM_TOKENS_TOTAL.labels(
                    provider=provider, model=model, direction="input"
                ).inc(input_tokens)
            if output_tokens:
                LLM_TOKENS_TOTAL.labels(
                    provider=provider, model=model, direction="output"
                ).inc(output_tokens)

            return result

        return wrapper

    return decorator


def track_node_execution(node_name: str) -> Callable:
    """Decorator that measures the execution time of an agent node.

    Records duration on ``NODE_EXECUTION_DURATION`` histogram.

    Args:
        node_name: The logical name of the agent node (e.g.
            ``"orchestrator"``, ``"reasoner"``).

    Returns:
        The decorated function (sync or async).
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.monotonic()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.monotonic() - start
                NODE_EXECUTION_DURATION.labels(node_name=node_name).observe(elapsed)

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.monotonic()
            try:
                return await func(*args, **kwargs)
            finally:
                elapsed = time.monotonic() - start
                NODE_EXECUTION_DURATION.labels(node_name=node_name).observe(elapsed)

        if __import__("asyncio").iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# ---------------------------------------------------------------------------
# Context Manager
# ---------------------------------------------------------------------------

@contextmanager
def track_graph_run():
    """Context manager that increments ``ACTIVE_GRAPH_RUNS`` during execution.

    Usage::

        with track_graph_run():
            await graph.ainvoke(...)
    """
    ACTIVE_GRAPH_RUNS.inc()
    try:
        yield
    finally:
        ACTIVE_GRAPH_RUNS.dec()

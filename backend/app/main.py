"""FastAPI application entrypoint for the NovaAgent multi-agent system.

Registers routers, enables CORS, exposes a ``/health`` endpoint, and
optionally exposes Prometheus metrics at ``/metrics``.
"""

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.chat import router as chat_router

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------

APP_TITLE = "NovaAgent API"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Multi-agent reasoning system powered by LangGraph. "
    "Supports query decomposition, retrieval-augmented reasoning, "
    "code execution, and quality-gated answer generation."
)

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events.

    Startup:
        - Records the application start time (used by ``/health``).
        - Initialises the global graph singleton (lazy, on first request).

    Shutdown:
        - Cleanup placeholder for future resource teardown.
    """
    global _start_time
    _start_time = time.monotonic()
    logger.info("NovaAgent API starting (version=%s)", APP_VERSION)
    yield
    logger.info("NovaAgent API shutting down")


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://localhost:8000",
    ).split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Accel-Buffering"],
)

# ---------------------------------------------------------------------------
# Router Registration
# ---------------------------------------------------------------------------

app.include_router(chat_router, prefix="/api/v1")

# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
async def health_check() -> JSONResponse:
    """Health check endpoint for load balancers and monitoring.

    Returns:
        A JSON response with:
        - ``status``: ``"ok"``
        - ``version``: Application version.
        - ``uptime_seconds``: Seconds since application start.
    """
    uptime = time.monotonic() - _start_time
    return JSONResponse(
        content={
            "status": "ok",
            "version": APP_VERSION,
            "uptime_seconds": round(uptime, 3),
        }
    )


# ---------------------------------------------------------------------------
# Metrics (Prometheus)
# ---------------------------------------------------------------------------

try:
    from prometheus_client import make_asgi_app

    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)
    logger.info("Prometheus metrics mounted at /metrics")
except ImportError:
    logger.info(
        "prometheus_client not installed. /metrics endpoint disabled. "
        "Install with: pip install prometheus-client"
    )


# ---------------------------------------------------------------------------
# Global Exception Handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all exception handler to return structured error JSON.

    Args:
        request: The incoming HTTP request.
        exc: The unhandled exception.

    Returns:
        A 500 JSON response with ``detail`` and ``type`` fields.
    """
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal error occurred.",
            "type": type(exc).__name__,
        },
    )

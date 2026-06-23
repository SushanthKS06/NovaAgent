"""Semantic cache using Redis with cosine similarity matching.

Stores query embeddings alongside responses and retrieves them via
approximate nearest-neighbour search over cached embeddings.  Uses
``SCAN`` (not ``KEYS``) for production-safe iteration, and a sorted-set
based LRU eviction scheme.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from typing import Any, Dict, List, Optional

import redis.asyncio as redis
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from backend.app.core.config import settings
from backend.app.core.exceptions import CacheMissError, RetrievalError
from backend.app.services.embedding import embedder

logger = logging.getLogger(__name__)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Pure-Python cosine similarity (avoids numpy dependency in hot path)."""
    if len(a) != len(b):
        return 0.0
    dot = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai * ai for ai in a))
    norm_b = math.sqrt(sum(bi * bi for bi in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticCache:
    """Redis-backed semantic similarity cache.

    Each cached entry stores the query text, its embedding vector, the
    response payload, and a monotonic timestamp for LRU eviction.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        similarity_threshold: float = 0.92,
        ttl: int = 3600,
        max_entries: int = 10000,
    ) -> None:
        self.redis_url = redis_url or settings.REDIS_URL
        self.similarity_threshold = similarity_threshold
        self.ttl = ttl
        self.max_entries = max_entries
        self._client: redis.Redis | None = None
        self._prefix = "nova:cache:"
        self._lru_set = "nova:cache:lru"

    async def _get_client(self) -> redis.Redis:
        if self._client is None:
            logger.info("Connecting to Redis at %s", self.redis_url)
            try:
                self._client = redis.from_url(self.redis_url, decode_responses=True)
                await self._client.ping()
            except Exception as e:
                logger.error("Redis connection failed: %s", e)
                raise RetrievalError(f"Failed to connect to Redis: {e}") from e
        return self._client

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Look up a semantically similar cached response.

        Uses ``SCAN`` to iterate over cached entries and compares
        embedding cosine similarity.  Returns the best match if it
        exceeds ``similarity_threshold``, otherwise raises
        ``CacheMissError``.
        """
        client = await self._get_client()
        query_embedding = embedder.encode([query])[0]
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]

        cursor = 0
        best_match: dict[str, Any] | None = None
        best_score = 0.0

        try:
            while True:
                cursor, keys = await client.scan(
                    cursor=cursor, match=f"{self._prefix}*", count=100
                )
                if not keys:
                    if cursor == 0:
                        break
                    continue

                for key in keys:
                    raw = await client.get(key)
                    if not raw:
                        continue
                    try:
                        entry = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    cached_emb = entry.get("embedding")
                    if not cached_emb:
                        continue

                    score = _cosine_similarity(query_embedding, cached_emb)
                    if score > best_score:
                        best_score = score
                        best_match = entry

                if cursor == 0:
                    break

            if best_match and best_score >= self.similarity_threshold:
                # Touch LRU timestamp
                now = time.monotonic()
                await client.zadd(self._lru_set, {key: now})

                logger.info(
                    "Cache hit (score=%.3f, hash=%s)", best_score, query_hash
                )
                return {
                    "response": best_match["response"],
                    "score": best_score,
                    "cached_query": best_match.get("query", ""),
                }

            logger.debug(
                "Cache miss (best=%.3f, threshold=%.3f, hash=%s)",
                best_score,
                self.similarity_threshold,
                query_hash,
            )
            raise CacheMissError(
                f"No entry above threshold {self.similarity_threshold}",
                {"best_score": best_score},
            )

        except CacheMissError:
            raise
        except Exception as e:
            logger.error("Cache get failed: %s", e)
            raise RetrievalError(f"Cache get failed: {e}") from e

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def set(self, query: str, response: Dict[str, Any]) -> None:
        """Store a query and its response in the cache."""
        client = await self._get_client()
        query_embedding = embedder.encode([query])[0]
        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        cache_key = f"{self._prefix}{query_hash}"

        entry = {
            "query": query,
            "embedding": query_embedding,
            "response": response,
        }

        try:
            await client.setex(cache_key, self.ttl, json.dumps(entry))
            now = time.monotonic()
            await client.zadd(self._lru_set, {cache_key: now})
            await self._evict_if_needed(client)
            logger.info("Cache stored (hash=%s, ttl=%d)", query_hash, self.ttl)
        except Exception as e:
            logger.error("Cache set failed: %s", e)
            raise RetrievalError(f"Cache set failed: {e}") from e

    async def _evict_if_needed(self, client: redis.Redis) -> None:
        """Evict the oldest entries if the cache exceeds ``max_entries``."""
        count = await client.zcard(self._lru_set)
        if count <= self.max_entries:
            return
        excess = count - self.max_entries
        # Remove the oldest entries (lowest scores = earliest timestamps)
        oldest = await client.zrange(self._lru_set, 0, excess - 1)
        if oldest:
            await client.delete(*oldest)
            await client.zrem(self._lru_set, *oldest)
            logger.info("Evicted %d oldest cache entries", len(oldest))

    async def clear(self) -> None:
        """Remove all cached entries."""
        client = await self._get_client()
        cursor = 0
        deleted = 0
        try:
            while True:
                cursor, keys = await client.scan(
                    cursor=cursor, match=f"{self._prefix}*", count=100
                )
                if keys:
                    await client.delete(*keys)
                    deleted += len(keys)
                if cursor == 0:
                    break
            await client.delete(self._lru_set)
            logger.info("Cache cleared (%d entries)", deleted)
        except Exception as e:
            logger.error("Cache clear failed: %s", e)
            raise RetrievalError(f"Cache clear failed: {e}") from e


semantic_cache = SemanticCache()

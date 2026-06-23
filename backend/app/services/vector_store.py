"""Vector store service using Qdrant."""

import logging
import uuid
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from backend.app.core.config import settings
from backend.app.core.exceptions import VectorStoreError, RetrievalError
from backend.app.services.embedding import embedder

logger = logging.getLogger(__name__)

# BGE-M3 embedding dimension
_EMBEDDING_DIM = 1024


class QdrantClientWrapper:
    """Wrapper for Qdrant client with retry logic and hybrid search."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str = "novaagent",
    ) -> None:
        self.host = host or settings.QDRANT_HOST
        self.port = port or settings.QDRANT_PORT
        self.collection_name = collection_name
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            logger.info("Connecting to Qdrant at %s:%s", self.host, self.port)
            self._client = QdrantClient(host=self.host, port=self.port)
            self._ensure_collection()
        return self._client

    def _ensure_collection(self) -> None:
        try:
            self.client.get_collection(self.collection_name)
        except Exception:
            logger.info("Creating collection: %s", self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=_EMBEDDING_DIM,
                    distance=Distance.COSINE,
                ),
            )

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def upsert(
        self,
        documents: List[str],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        if len(documents) != len(payloads):
            raise VectorStoreError("Documents and payloads length mismatch")
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        try:
            embeddings = embedder.encode(documents)
            points = [
                PointStruct(id=id_, vector=embedding, payload=payload)
                for id_, embedding, payload in zip(ids, embeddings, payloads)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info("Upserted %d documents to %s", len(points), self.collection_name)
            return ids
        except Exception as e:
            logger.error("Upsert failed: %s", e)
            raise VectorStoreError(f"Failed to upsert documents: {e}") from e

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def search(
        self,
        query: str,
        limit: int = 10,
        score_threshold: float = 0.0,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        try:
            query_vector = embedder.encode([query])[0]
            query_filter = None
            if filter_conditions:
                must_conditions = [
                    FieldCondition(key=key, match=MatchValue(value=value))
                    for key, value in filter_conditions.items()
                ]
                if must_conditions:
                    query_filter = Filter(must=must_conditions)
            from qdrant_client.models import QueryResponse
            result: QueryResponse = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return [
                {
                    "id": str(point.id),
                    "score": point.score,
                    "payload": point.payload,
                }
                for point in result.points
            ]
        except Exception as e:
            logger.error("Search failed: %s", e)
            raise RetrievalError(f"Failed to search: {e}") from e

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def delete(self, ids: List[str]) -> None:
        try:
            self.client.delete(collection_name=self.collection_name, points_selector=ids)
            logger.info("Deleted %d documents from %s", len(ids), self.collection_name)
        except Exception as e:
            logger.error("Delete failed: %s", e)
            raise VectorStoreError(f"Failed to delete documents: {e}") from e


vector_store = QdrantClientWrapper()

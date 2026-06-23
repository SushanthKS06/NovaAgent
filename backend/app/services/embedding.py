"""Embedding service using BGE-M3 via sentence-transformers."""

import asyncio
import logging
from typing import List

from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from backend.app.core.config import settings
from backend.app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class BGEEmbedder:
    """BGE-M3 embedder with sync and async interfaces.

    The model name is read from ``settings.EMBEDDING_MODEL`` at
    construction time, with a fallback to ``BAAI/bge-m3``.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL or "BAAI/bge-m3"
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> List[List[float]]:
        try:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=False,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            raise EmbeddingError(f"Failed to generate embeddings: {e}") from e

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def aembed(self, texts: List[str], normalize_embeddings: bool = True) -> List[List[float]]:
        try:
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None,
                lambda: self.model.encode(
                    texts,
                    normalize_embeddings=normalize_embeddings,
                    show_progress_bar=False,
                ),
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error("Async embedding generation failed: %s", e)
            raise EmbeddingError(f"Failed to generate embeddings: {e}") from e


embedder = BGEEmbedder()

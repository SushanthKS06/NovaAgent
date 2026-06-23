import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

import structlog
from pypdf import PdfReader
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.embedding import embedder
from app.services.vector_store import vector_store
from app.core.exceptions import EmbeddingError, VectorStoreError

logger = structlog.get_logger(__name__)

CHUNK_SIZE = 512
CHUNK_OVERLAP = 200


def read_text_file(file_path: Path) -> str:
    logger.info("reading_text_file", path=str(file_path))
    try:
        return file_path.read_text(encoding="utf-8")
    except Exception as e:
        logger.error("text_file_read_failed", path=str(file_path), error=str(e))
        raise EmbeddingError(f"Failed to read text file: {e}", {"path": str(file_path)})


def read_pdf_file(file_path: Path) -> str:
    logger.info("reading_pdf_file", path=str(file_path))
    try:
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return "\n\n".join(text_parts)
    except Exception as e:
        logger.error("pdf_file_read_failed", path=str(file_path), error=str(e))
        raise EmbeddingError(f"Failed to read PDF file: {e}", {"path": str(file_path)})


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    logger.info("text_chunked", total_chunks=len(chunks), chunk_size=chunk_size, overlap=overlap)
    return chunks


def prepare_payloads(chunks: List[str], source: str) -> List[Dict[str, Any]]:
    payloads = []
    for i, chunk in enumerate(chunks):
        payloads.append({
            "content": chunk,
            "source": source,
            "chunk_index": i,
            "total_chunks": len(chunks),
        })
    return payloads


@retry(
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def upsert_chunks(chunks: List[str], payloads: List[Dict[str, Any]]) -> List[str]:
    if not chunks:
        logger.warning("no_chunks_to_upsert")
        return []

    logger.info("upserting_chunks", count=len(chunks))
    try:
        ids = vector_store.upsert(texts=chunks, payloads=payloads)
        logger.info("chunks_upserted", count=len(ids))
        return ids
    except VectorStoreError:
        raise
    except Exception as e:
        logger.error("upsert_chunks_failed", error=str(e))
        raise VectorStoreError(f"Failed to upsert chunks: {e}", {"count": len(chunks)})


def process_file(file_path: Path, collection_name: str | None = None) -> None:
    logger.info("processing_file", path=str(file_path))

    if collection_name:
        vector_store.collection_name = collection_name
        vector_store._ensure_collection()

    if file_path.suffix.lower() == ".pdf":
        text = read_pdf_file(file_path)
    else:
        text = read_text_file(file_path)

    if not text.strip():
        logger.warning("file_empty", path=str(file_path))
        return

    chunks = chunk_text(text)
    if not chunks:
        logger.warning("no_chunks_generated", path=str(file_path))
        return

    payloads = prepare_payloads(chunks, source=file_path.name)
    upsert_chunks(chunks, payloads)

    logger.info("file_processed_successfully", path=str(file_path), chunks=len(chunks))


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed documents into Qdrant vector store")
    parser.add_argument("file_path", type=str, help="Path to PDF or text file")
    parser.add_argument("--collection", type=str, default="novaagent_docs", help="Qdrant collection name")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="Chunk size in characters")
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP, help="Chunk overlap in characters")

    args = parser.parse_args()

    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    file_path = Path(args.file_path)
    if not file_path.exists():
        logger.error("file_not_found", path=str(file_path))
        sys.exit(1)

    global CHUNK_SIZE, CHUNK_OVERLAP
    CHUNK_SIZE = args.chunk_size
    CHUNK_OVERLAP = args.overlap

    try:
        process_file(file_path, args.collection)
        logger.info("seeding_completed", file=str(file_path))
    except Exception as e:
        logger.error("seeding_failed", error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
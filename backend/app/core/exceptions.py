"""Custom exceptions for NovaAgent."""


class NovaAgentError(Exception):
    """Base exception for NovaAgent."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class RetrievalError(NovaAgentError):
    """Raised when document retrieval fails."""

    pass


class CacheMissError(NovaAgentError):
    """Raised when semantic cache lookup misses."""

    pass


class EmbeddingError(NovaAgentError):
    """Raised when embedding generation fails."""

    pass


class VectorStoreError(NovaAgentError):
    """Raised when vector store operations fail."""

    pass


class ConfigurationError(NovaAgentError):
    """Raised when configuration is invalid."""

    pass
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    ENVIRONMENT: str = Field(default="development", description="Application environment")
    LLM_PROVIDER: str = Field(default="openai", description="LLM provider: openai, deepseek, vllm")
    QDRANT_HOST: str = Field(default="localhost", description="Qdrant host")
    QDRANT_PORT: int = Field(default=6333, description="Qdrant port")
    REDIS_URL: str = Field(default="redis://localhost:6379/0", description="Redis connection URL")
    EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", description="Embedding model name")
    OPENAI_API_KEY: str | None = Field(default=None, description="OpenAI API key")
    DEEPSEEK_API_KEY: str | None = Field(default=None, description="DeepSeek API key")
    VLLM_BASE_URL: str | None = Field(default=None, description="vLLM base URL")


settings = Settings()
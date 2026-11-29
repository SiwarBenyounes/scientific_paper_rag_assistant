"""Centralized runtime configuration loaded from environment variables."""

# One source of truth for indexing, production retrieval, and evaluation.
RAG_CHUNK_SIZE = 900
RAG_CHUNK_OVERLAP = 150
RAG_INCLUDE_REFERENCES = False

from functools import lru_cache
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for Groq generation and local embeddings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Active providers
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_generation_model: str = Field(
        default="llama-3.3-70b-versatile", alias="GROQ_MODEL"
    )
    groq_judge_model: str = Field(
        default="llama3-8b-8192", alias="GROQ_JUDGE_MODEL"
    )
    local_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="LOCAL_EMBEDDING_MODEL"
    )

    # Vector DB
    chroma_persist_dir: Path = Field(
        default=Path("./data/chroma_db"), alias="CHROMA_PERSIST_DIR"
    )
    chroma_collection_name: str = Field(
        default="scientific_papers_minilm_l6_v2", alias="CHROMA_COLLECTION_NAME"
    )

    @field_validator("chroma_collection_name")
    @classmethod
    def isolate_minilm_collection(cls, value: str) -> str:
        """Keep the old collection name separate from MiniLM vectors."""
        if value == "scientific_papers":
            return "scientific_papers_minilm_l6_v2"
        return value

    # Server / Client
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")
    cors_allow_origins: str = Field(default="*", alias="CORS_ALLOW_ORIGINS")

    def validate_api_key(self) -> str:
        """Ensure GROQ_API_KEY is present and not an unedited placeholder."""
        key = self.groq_api_key.strip()
        if not key or key in {"MY_GROQ_API_KEY", "YOUR_GROQ_API_KEY"}:
            raise ValueError(
                "GROQ_API_KEY is missing or still a placeholder. Add your Groq key to .env."
            )
        return key


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

"""Central configuration. Override any field with an env var (VIDEORAG_<FIELD>) or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VIDEORAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    # ASR
    asr_provider: str = "mlx-whisper"
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    language: str | None = None  # None = auto-detect

    # Chunking (step 2)
    chunk_min_s: float = 30.0
    chunk_max_s: float = 60.0
    chunk_overlap_s: float = 10.0
    chunk_max_sentence_s: float = 20.0  # force-break unpunctuated run-ons

    # Embeddings + vector store (step 3)
    embed_provider: str = "sentence-transformers"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"

    def video_dir(self, video_id: str) -> Path:
        return self.data_dir / video_id


@lru_cache
def get_settings() -> Settings:
    return Settings()

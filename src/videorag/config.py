"""Central configuration. Override any field with an env var (VIDEORAG_<FIELD>) or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VIDEORAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    db_path: Path = Path("data/videorag.db")  # SQLite: video catalog + ingest jobs (step 5)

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

    # Hybrid retrieval + reranking (step 4)
    retrieval_mode: str = "rerank"  # default for `ask`/`search`: dense | bm25 | hybrid | rerank
    hybrid_candidates: int = 30  # per retriever, before fusion
    rrf_k: int = 60
    rerank_provider: str = "cross-encoder"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"  # base: Hit@1 .729 vs .771, 3x faster
    rerank_candidates: int = 20  # hybrid hits handed to the cross-encoder
    # Skip the LLM and refuse when the best reranker score is below this. Measured on the eval
    # set: off-topic questions top out at <=0.0001 (5/6), the lowest answerable one is 0.0006.
    # On-topic-but-unanswered questions score up to 0.32, so the LLM remains the main refusal.
    refuse_below_rerank: float = 0.0003

    # Answer generation (step 3)
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:14b"
    ollama_url: str = "http://localhost:11434"
    llm_num_ctx: int = 8192  # Ollama silently truncates prompts longer than this
    llm_temperature: float = 0.0
    llm_max_tokens: int = 768

    # API + background jobs (step 5)
    redis_url: str = "redis://localhost:6379"
    api_default_k: int = 5

    def video_dir(self, video_id: str) -> Path:
        return self.data_dir / video_id


@lru_cache
def get_settings() -> Settings:
    return Settings()

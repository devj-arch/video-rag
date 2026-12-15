"""Text embedding providers. Pick one via settings.embed_provider."""

from typing import Protocol

import numpy as np

from videorag.config import Settings

# bge v1.5 was trained with this prefix on short retrieval queries (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """(n, dim) float32, L2-normalised."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """(dim,) float32, L2-normalised."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        import torch
        from sentence_transformers import SentenceTransformer  # lazy: pulls in torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.name = model
        self._model = SentenceTransformer(model, device=device)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode(
            self._query_prefix + text, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)


def get_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embed_model)
    raise ValueError(f"Unknown embed provider: {settings.embed_provider!r}")

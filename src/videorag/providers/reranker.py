"""Cross-encoder rerankers. Pick one via settings.rerank_provider.

A bi-encoder (the embedder) encodes query and chunk separately and compares vectors; a
cross-encoder reads (query, chunk) together through one transformer, so it can judge "does this
passage answer this question" rather than "are these about the same topic". Too slow for the
whole corpus, so it only reorders a short candidate list from the first-stage retriever.
"""

from typing import Protocol

from videorag.config import Settings


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance of each passage to the query, in [0, 1], same order as `passages`."""
        ...


class CrossEncoderReranker:
    def __init__(self, model: str, max_length: int = 512):
        import torch
        from sentence_transformers import CrossEncoder  # lazy: pulls in torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.name = model
        self._model = CrossEncoder(model, device=device, max_length=max_length)
        self._sigmoid = torch.nn.Sigmoid()  # logits -> [0, 1] so a refusal threshold is readable

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        out = self._model.predict(
            [(query, p) for p in passages],
            batch_size=16,
            activation_fn=self._sigmoid,
            convert_to_numpy=True,
        )
        return [float(x) for x in out]


def get_reranker(settings: Settings) -> Reranker:
    if settings.rerank_provider == "cross-encoder":
        return CrossEncoderReranker(settings.rerank_model)
    raise ValueError(f"Unknown rerank provider: {settings.rerank_provider!r}")

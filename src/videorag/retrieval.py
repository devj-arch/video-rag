"""One entry point for every retrieval strategy, so the CLI and the eval runners can switch with
a flag (--mode) and be measured on identical questions.

All modes return qdrant ScoredPoint objects (payload + score), so answer generation does not care
which retriever produced them. Scores are NOT comparable across modes (cosine vs BM25).
"""

from qdrant_client import QdrantClient, models

from videorag.bm25 import BM25, tokenize
from videorag.config import Settings
from videorag.fusion import rrf
from videorag.index import get_client
from videorag.index import search as dense_search
from videorag.providers.embedder import Embedder

MODES = ("dense", "bm25", "hybrid", "rerank")


class Retriever:
    def __init__(self, settings: Settings, client: QdrantClient | None = None):
        self.settings = settings
        self.client = client or get_client(settings)
        self._embedder: Embedder | None = None
        self._bm25: BM25 | None = None
        self._points: list[models.Record] = []
        self._reranker = None

    # ------------------------------------------------------------------ dense
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:  # lazy: bm25-only runs never load the model
            from videorag.providers.embedder import get_embedder

            self._embedder = get_embedder(self.settings)
        return self._embedder

    def dense(self, query: str, k: int, video_id: str | None = None) -> list[models.ScoredPoint]:
        return dense_search(query, k, self.settings, self.embedder, video_id, client=self.client)

    # ------------------------------------------------------------------- bm25
    def _load_bm25(self) -> BM25:
        """Build the keyword index from the chunk texts stored in Qdrant (the single source of
        truth). Built once per process: a long-running server must call refresh() after ingest."""
        if self._bm25 is None:
            points, offset = [], None
            while True:
                batch, offset = self.client.scroll(
                    self.settings.qdrant_collection,
                    limit=1000,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend(batch)
                if offset is None:
                    break
            self._points = points
            self._bm25 = BM25([tokenize(p.payload["text"]) for p in points])
        return self._bm25

    def refresh(self) -> None:
        self._bm25 = None

    def bm25(self, query: str, k: int, video_id: str | None = None) -> list[models.ScoredPoint]:
        bm = self._load_bm25()
        # with a video filter, rank everything and filter afterwards (corpus is small)
        ranked = bm.top_k(tokenize(query), bm.n_docs if video_id else k)
        hits = [
            models.ScoredPoint(
                id=self._points[i].id, version=0, score=s, payload=self._points[i].payload
            )
            for i, s in ranked
            if video_id is None or self._points[i].payload["video_id"] == video_id
        ]
        return hits[:k]

    # ----------------------------------------------------------------- hybrid
    def hybrid(self, query: str, k: int, video_id: str | None = None) -> list[models.ScoredPoint]:
        """Dense + BM25 fused with RRF. Each retriever contributes its top `hybrid_candidates`;
        the returned score is the RRF score (only meaningful for ordering)."""
        n = max(k, self.settings.hybrid_candidates)
        lists = [self.dense(query, n, video_id), self.bm25(query, n, video_id)]
        by_id = {h.id: h for hits in lists for h in hits}
        fused = rrf([[h.id for h in hits] for hits in lists], k=self.settings.rrf_k)
        return [
            models.ScoredPoint(id=pid, version=0, score=score, payload=by_id[pid].payload)
            for pid, score in fused[:k]
        ]

    # ----------------------------------------------------------------- rerank
    @property
    def reranker(self):
        if self._reranker is None:
            from videorag.providers.reranker import get_reranker

            self._reranker = get_reranker(self.settings)
        return self._reranker

    def rerank(self, query: str, k: int, video_id: str | None = None) -> list[models.ScoredPoint]:
        """Hybrid candidates reordered by the cross-encoder; score = reranker relevance in [0, 1]
        (comparable across queries, unlike cosine/BM25/RRF scores)."""
        cands = self.hybrid(query, max(k, self.settings.rerank_candidates), video_id)
        scores = self.reranker.score(query, [h.payload["text"] for h in cands])
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
        return [
            models.ScoredPoint(id=cands[i].id, version=0, score=scores[i], payload=cands[i].payload)
            for i in order[:k]
        ]

    def refuse_below(self, mode: str | None = None) -> float | None:
        """Score threshold for refusing without the LLM; only reranker scores are calibrated."""
        mode = mode or self.settings.retrieval_mode
        return self.settings.refuse_below_rerank if mode == "rerank" else None

    # ---------------------------------------------------------------- dispatch
    def search(
        self, query: str, k: int, mode: str | None = None, video_id: str | None = None
    ) -> list[models.ScoredPoint]:
        mode = mode or self.settings.retrieval_mode
        if mode == "dense":
            return self.dense(query, k, video_id)
        if mode == "bm25":
            return self.bm25(query, k, video_id)
        if mode == "hybrid":
            return self.hybrid(query, k, video_id)
        if mode == "rerank":
            return self.rerank(query, k, video_id)
        raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {MODES}")

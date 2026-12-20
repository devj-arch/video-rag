"""Reciprocal Rank Fusion (Cormack et al., 2009).

Dense cosine scores (~0.4-0.9) and BM25 scores (0-∞) live on different scales, so they cannot be
added. RRF ignores scores and uses only ranks: every ranking gives an item 1 / (k + rank), and the
contributions are summed. k=60 (the paper's value) damps the difference between rank 1 and rank 2
so one retriever's top hit cannot dominate; an item ranked well by BOTH lists rises to the top.
"""

from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Fuse ranked id lists (best first) into one list of (id, score), best first.

    An id missing from a list simply gets nothing from it. Ties keep first-seen order, so the
    result is deterministic. A duplicate id inside one list counts only at its best rank.
    """
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking, 1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])

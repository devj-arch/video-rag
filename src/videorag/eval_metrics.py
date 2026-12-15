"""Retrieval metrics for the eval set (step 2).

Gold labels are TIME SPANS in a video, not chunk ids: chunk boundaries change whenever we
re-tune the chunker, but "the answer is said at 1:40-1:48" stays true. A retrieved chunk is
judged relevant by overlapping a gold span in time.

Per question we turn the ranked hits into a list of booleans `rels` (rels[i] = is the
rank-(i+1) hit relevant?) and score that list. Averaging over questions gives the headline
numbers: Hit@k (did ANY relevant chunk make the top k?) and MRR (how high was the first one?).
"""

from pydantic import BaseModel, model_validator


class EvalItem(BaseModel):
    """One line of eval/questions.jsonl."""

    id: str
    question: str
    video_id: str  # the video that holds the answer (search still runs over ALL videos)
    gold: list[tuple[float, float]] = []  # [(start_s, end_s), ...] where the answer is spoken/shown
    answerable: bool = True  # False = not in any video; used in step 3 to test refusals
    kind: str = "fact"  # fact | concept | paraphrase | asr-noise | visual ... (for slicing results)

    @model_validator(mode="after")
    def _check(self) -> "EvalItem":
        for start, end in self.gold:
            if not end > start >= 0:
                raise ValueError(f"{self.id}: gold span ({start}, {end}) must have 0 <= start < end")
        if self.answerable and not (self.video_id and self.gold):
            raise ValueError(f"{self.id}: answerable items need a video_id and >= 1 gold span")
        return self


def overlap_s(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Seconds of overlap between two [start, end] intervals (0.0 if disjoint)."""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def is_relevant(
    hit_video_id: str,
    hit_span: tuple[float, float],
    item: EvalItem,
    min_overlap_s: float = 3.0,
) -> bool:
    """A hit is relevant iff it is from item.video_id AND overlaps some gold span by at least
    min(min_overlap_s, length of that gold span) seconds.

    The min(...) matters: a 2s gold span ("the CRR is 4%") can never overlap by 3s, so for short
    spans we require the chunk to cover the whole span instead. EvalItem guarantees every gold
    span has positive length, so a 0s overlap can never count.
    """
    if hit_video_id != item.video_id or not item.gold:
        return False
    return any(
        overlap_s(hit_span, g) >= min(min_overlap_s, g[1] - g[0])
        for g in item.gold
    )


def hit_at_k(rels: list[bool], k: int) -> float:
    """1.0 if any of the first k entries is True, else 0.0."""
    return 1.0 if any(rels[: max(0, k)]) else 0.0


def reciprocal_rank(rels: list[bool]) -> float:
    """1 / (1-based rank of the first True); 0.0 if there is none."""
    for rank, rel in enumerate(rels, start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def summarize(per_question: list[list[bool]], ks: list[int]) -> dict[str, float]:
    """Average the per-question metrics: {"hit@1": .., "hit@3": .., ..., "mrr": .., "n": ..}."""
    n = len(per_question)
    if n == 0:
        return {"n": 0}
    out: dict[str, float] = {f"hit@{k}": sum(hit_at_k(r, k) for r in per_question) / n for k in ks}
    out["mrr"] = sum(reciprocal_rank(r) for r in per_question) / n
    out["n"] = n
    return out

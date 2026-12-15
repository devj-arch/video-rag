"""Spec for the retrieval metrics. These define the behaviour; make them pass."""

import pytest

from videorag.eval_metrics import EvalItem, hit_at_k, is_relevant, reciprocal_rank, summarize


def item(gold, video_id="v1") -> EvalItem:
    return EvalItem(id="q", question="?", video_id=video_id, gold=gold)


# ----------------------------------------------------------------- is_relevant


class TestIsRelevant:
    def test_chunk_containing_gold_span(self):
        assert is_relevant("v1", (0.0, 60.0), item([(10.0, 20.0)]))

    def test_wrong_video_is_never_relevant(self):
        assert not is_relevant("v2", (0.0, 60.0), item([(10.0, 20.0)]))

    def test_disjoint_is_not_relevant(self):
        assert not is_relevant("v1", (30.0, 60.0), item([(10.0, 20.0)]))

    def test_touching_edges_is_not_relevant(self):
        assert not is_relevant("v1", (20.0, 60.0), item([(10.0, 20.0)]))

    def test_partial_overlap_at_threshold(self):
        # 3s overlap with default min_overlap_s=3
        assert is_relevant("v1", (17.0, 60.0), item([(10.0, 20.0)]))

    def test_partial_overlap_below_threshold(self):
        assert not is_relevant("v1", (18.0, 60.0), item([(10.0, 20.0)]))

    def test_short_gold_span_must_be_fully_covered(self):
        # gold is 2s long (< 3s): need the full 2s of overlap
        assert is_relevant("v1", (0.0, 30.0), item([(10.0, 12.0)]))
        assert not is_relevant("v1", (11.0, 30.0), item([(10.0, 12.0)]))

    def test_any_of_several_gold_spans(self):
        assert is_relevant("v1", (100.0, 150.0), item([(10.0, 20.0), (120.0, 130.0)]))

    def test_custom_threshold(self):
        assert not is_relevant("v1", (15.0, 60.0), item([(0.0, 20.0)]), min_overlap_s=10.0)
        assert is_relevant("v1", (10.0, 60.0), item([(0.0, 20.0)]), min_overlap_s=10.0)

    def test_empty_gold_is_never_relevant(self):
        empty = EvalItem(id="q", question="?", video_id="v1", gold=[], answerable=False)
        assert not is_relevant("v1", (0.0, 60.0), empty)


# ---------------------------------------------------------------- hit / rr


class TestHitAtK:
    @pytest.mark.parametrize(
        ("rels", "k", "want"),
        [
            ([True, False, False], 1, 1.0),
            ([False, True, False], 1, 0.0),
            ([False, True, False], 2, 1.0),
            ([False, False, False], 3, 0.0),
            ([False, False, True], 10, 1.0),  # k beyond the list
            ([], 5, 0.0),
        ],
    )
    def test_cases(self, rels, k, want):
        assert hit_at_k(rels, k) == want


class TestReciprocalRank:
    @pytest.mark.parametrize(
        ("rels", "want"),
        [
            ([True], 1.0),
            ([False, True], 0.5),
            ([False, False, False, True], 0.25),
            ([False, True, True], 0.5),  # only the FIRST relevant hit counts
            ([False, False], 0.0),
            ([], 0.0),
        ],
    )
    def test_cases(self, rels, want):
        assert reciprocal_rank(rels) == pytest.approx(want)


def test_summarize_averages_over_questions():
    s = summarize([[True, False], [False, True], [False, False], [False, False]], ks=[1, 2])
    assert s["hit@1"] == pytest.approx(0.25)
    assert s["hit@2"] == pytest.approx(0.5)
    assert s["mrr"] == pytest.approx((1 + 0.5) / 4)
    assert s["n"] == 4


@pytest.mark.parametrize("gold", [[(50.0, 50.0)], [(60.0, 50.0)], [(-1.0, 5.0)]])
def test_degenerate_gold_spans_are_rejected(gold):
    # A 0s span would make min(min_overlap_s, 0) == 0, so EVERY chunk of the video would match.
    with pytest.raises(ValueError):
        item(gold)


def test_answerable_item_needs_gold():
    with pytest.raises(ValueError):
        EvalItem(id="q", question="?", video_id="v1", gold=[])
    EvalItem(id="q", question="?", video_id="", answerable=False)  # fine

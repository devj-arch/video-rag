import pytest

from videorag.fusion import rrf


def test_exact_scores():
    out = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["c"] == pytest.approx(1 / 62)


def test_agreement_beats_single_top_hit():
    # "b" is 2nd in both lists, "a" is 1st in only one
    ids = [i for i, _ in rrf([["a", "b", "x"], ["y", "b", "z"]])]
    assert ids[0] == "b"


def test_ties_keep_first_seen_order():
    ids = [i for i, _ in rrf([["a"], ["b"]])]
    assert ids == ["a", "b"]


def test_duplicate_in_one_list_counts_once_at_best_rank():
    out = dict(rrf([["a", "a", "b"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 63)


def test_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []

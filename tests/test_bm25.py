"""Spec for BM25. These define the behaviour; make them pass."""

import math

import pytest

from videorag.bm25 import BM25, tokenize


def idf(n_docs: int, df: int) -> float:
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


class TestScore:
    def test_exact_value(self):
        # docs lengths 2, 3, 1 -> avgdl 2.  "c" occurs in doc 1 only, twice.
        bm = BM25([["a", "b"], ["a", "c", "c"], ["d"]], k1=1.5, b=0.75)
        tf, dl, avgdl = 2, 3, 2.0
        want = idf(3, 1) * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
        assert bm.score(["c"]) == pytest.approx([0.0, want, 0.0])

    def test_sums_over_query_terms(self):
        bm = BM25([["a", "b"], ["a", "c", "c"], ["d"]])
        a, c = bm.score(["a"]), bm.score(["c"])
        assert bm.score(["a", "c"]) == pytest.approx([x + y for x, y in zip(a, c)])

    def test_repeated_query_terms_count_once(self):
        bm = BM25([["a", "b"], ["c"]])
        assert bm.score(["a", "a", "a"]) == pytest.approx(bm.score(["a"]))

    def test_unknown_terms_and_empty_query_score_zero(self):
        bm = BM25([["a", "b"], ["c"]])
        assert bm.score(["zzz"]) == [0.0, 0.0]
        assert bm.score([]) == [0.0, 0.0]

    def test_rare_term_beats_common_term(self):
        # "x" is in every doc, "omo" in one: matching the rare term should score higher
        bm = BM25([["x", "omo"], ["x", "y"], ["x", "z"], ["x", "w"]])
        s_omo, s_x = bm.score(["omo"])[0], bm.score(["x"])[0]
        assert s_omo > s_x > 0  # Lucene idf stays positive even for df == N

    def test_term_frequency_saturates(self):
        # same length docs: 1 vs 2 occurrences
        bm = BM25([["t", "u", "v"], ["t", "t", "v"], ["p", "q", "r"]])
        one, two = bm.score(["t"])[0], bm.score(["t"])[1]
        assert one < two < 2 * one

    def test_longer_docs_are_penalised_unless_b_is_zero(self):
        docs = [["t", "u"], ["t", "u", "v", "w", "x", "y"], ["p"]]
        short, long_ = BM25(docs, b=0.75).score(["t"])[:2]
        assert short > long_
        short, long_ = BM25(docs, b=0.0).score(["t"])[:2]
        assert short == pytest.approx(long_)

    def test_empty_corpus(self):
        assert BM25([]).score(["a"]) == []


def test_top_k_skips_zero_scores_and_orders():
    bm = BM25([["a"], ["b", "b"], ["c"], ["b"]])
    top = bm.top_k(["b"], 10)
    assert [i for i, _ in top] == [1, 3]


def test_tokenize():
    assert tokenize("What is OMO? The RBI's Réti, 4%!") == ["omo", "rbi", "s", "réti", "4"]

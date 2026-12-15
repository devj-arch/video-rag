"""Spec for the answer metrics. These define the behaviour; make them pass."""

import pytest

from videorag.answer_metrics import AnswerRecord, citation_stats, refusal_stats


def rec(answerable=True, refused=False, cited=(), n_unknown=0, id="q", kind="fact"):
    return AnswerRecord(id=id, kind=kind, answerable=answerable, refused=refused,
                        cited_relevant=list(cited), n_unknown=n_unknown)


# ---------------------------------------------------------------- refusal_stats


class TestRefusalStats:
    def test_mixed(self):
        rs = [
            rec(answerable=False, refused=True),
            rec(answerable=False, refused=False),  # hallucinated an answer
            rec(answerable=False, refused=True),
            rec(answerable=False, refused=True),
            rec(answerable=True, refused=False, cited=[True]),
            rec(answerable=True, refused=True),  # false refusal
        ]
        s = refusal_stats(rs)
        assert s["refusal_recall"] == pytest.approx(3 / 4)
        assert s["false_refusal_rate"] == pytest.approx(1 / 2)
        assert s["n_answerable"] == 2
        assert s["n_unanswerable"] == 4

    def test_empty_denominators_are_zero(self):
        s = refusal_stats([rec(answerable=True)])
        assert s["refusal_recall"] == 0.0
        assert s["n_unanswerable"] == 0
        assert refusal_stats([])["false_refusal_rate"] == 0.0


# --------------------------------------------------------------- citation_stats


class TestCitationStats:
    def test_mixed(self):
        rs = [
            rec(cited=[True, False]),         # hit, precision 1/2
            rec(cited=[False]),               # miss, precision 0
            rec(cited=[]),                    # answered without citing anything
            rec(cited=[True], n_unknown=1),   # hit, precision 1, plus a made-up id
            rec(refused=True),                # refused: not part of citation stats
            rec(answerable=False, refused=False, n_unknown=2),  # answered a negative, bad ids
        ]
        s = citation_stats(rs)
        assert s["n_answered"] == 4
        assert s["cited_any"] == pytest.approx(3 / 4)
        assert s["citation_hit"] == pytest.approx(2 / 4)
        assert s["citation_precision"] == pytest.approx((0.5 + 0.0 + 1.0) / 3)
        assert s["invalid_rate"] == pytest.approx(2 / 5)  # 5 answered records in total

    def test_nothing_answered(self):
        s = citation_stats([rec(refused=True), rec(answerable=False, refused=True)])
        assert s == {"n_answered": 0, "cited_any": 0.0, "citation_hit": 0.0,
                     "citation_precision": 0.0, "invalid_rate": 0.0}

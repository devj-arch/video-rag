"""Spec for the chunker. These define the behaviour; make them pass."""

from itertools import pairwise

import pytest

from videorag.chunking import chunk_sentences, to_sentences
from videorag.models import Segment


def seg(start: float, end: float, text: str) -> Segment:
    return Segment(start_s=start, end_s=end, text=text)


def spans(chunks: list[Segment]) -> list[tuple[float, float]]:
    return [(c.start_s, c.end_s) for c in chunks]


def uniform(n: int, dur: float = 10.0) -> list[Segment]:
    """n back-to-back sentences, each `dur` seconds: S0. S1. S2. ..."""
    return [seg(i * dur, (i + 1) * dur, f"S{i}.") for i in range(n)]


# ---------------------------------------------------------------- to_sentences


class TestToSentences:
    def test_empty(self):
        assert to_sentences([]) == []

    def test_one_segment_one_sentence_is_unchanged(self):
        s = seg(3.0, 7.5, "Hello world.")
        assert to_sentences([s]) == [s]

    def test_two_sentences_in_one_segment_interpolate_by_chars(self):
        # 40 chars total; boundary after char 19/20 -> ~5s into a 10s segment.
        out = to_sentences([seg(0.0, 10.0, "One two three four. Five six seven eight.")])
        assert [o.text for o in out] == ["One two three four.", "Five six seven eight."]
        assert out[0].start_s == 0.0
        assert out[1].end_s == 10.0
        assert out[0].end_s == pytest.approx(5.0, abs=0.5)
        assert out[0].end_s == out[1].start_s  # contiguous, no gap

    def test_sentence_spanning_two_segments_is_merged(self):
        out = to_sentences([
            seg(5.56, 10.1, "Every time we deal with money,"),
            seg(10.62, 16.32, "there is an invisible force behind it. It is the RBI."),
        ])
        assert out[0].text == "Every time we deal with money, there is an invisible force behind it."
        assert out[0].start_s == 5.56
        assert 10.62 < out[0].end_s < 16.32
        assert out[1].text == "It is the RBI."
        assert out[1].end_s == 16.32

    def test_sentence_spanning_three_segments(self):
        out = to_sentences([seg(0, 2, "a long"), seg(2, 4, "running"), seg(4, 6, "sentence.")])
        assert out == [seg(0, 6, "a long running sentence.")]

    def test_unterminated_tail_is_still_emitted(self):
        out = to_sentences([seg(0, 4, "Done. And then"), seg(4, 6, "it was cut off")])
        assert [o.text for o in out] == ["Done.", "And then it was cut off"]
        assert out[-1].end_s == 6

    def test_unpunctuated_run_on_is_broken_at_segment_boundaries(self):
        # 5 x 10s segments, no punctuation. Merging stops before exceeding 25s.
        segs = [seg(i * 10, (i + 1) * 10, w) for i, w in enumerate("abcde")]
        out = to_sentences(segs, max_sentence_s=25)
        assert spans(out) == [(0, 20), (20, 40), (40, 50)]
        assert [o.text for o in out] == ["a b", "c d", "e"]

    def test_times_are_monotonic(self):
        out = to_sentences([
            seg(0, 9, "A. Bb. Ccc."), seg(9.5, 12, "Dddd eeee"), seg(12, 20, "ffff. G."),
        ])
        for o in out:
            assert o.start_s <= o.end_s
        for a, b in pairwise(out):
            assert a.end_s <= b.start_s


# ------------------------------------------------------------- chunk_sentences

MIN, MAX, OVL = 30.0, 60.0, 10.0


class TestChunkSentences:
    def test_empty(self):
        assert chunk_sentences([], MIN, MAX, OVL) == []

    def test_short_video_is_one_chunk(self):
        out = chunk_sentences(uniform(2), MIN, MAX, OVL)
        assert spans(out) == [(0, 20)]
        assert out[0].text == "S0. S1."

    def test_greedy_fill_and_overlap(self):
        # 0-60 is full; next starts at the sentence beginning at >= 60-10 = 50.
        out = chunk_sentences(uniform(10), MIN, MAX, OVL)
        assert spans(out) == [(0, 60), (50, 100)]

    def test_short_tail_is_extended_backwards(self):
        # Tail would be 50-70 (20s < MIN) -> pulled back to 40-70.
        out = chunk_sentences(uniform(7), MIN, MAX, OVL)
        assert spans(out) == [(0, 60), (40, 70)]

    def test_zero_overlap(self):
        out = chunk_sentences(uniform(12), MIN, MAX, 0.0)
        assert spans(out) == [(0, 60), (60, 120)]

    def test_long_sentence_is_its_own_chunk_and_never_split(self):
        sents = [seg(0, 10, "a."), seg(10, 85, "very long."), seg(85, 95, "b."), seg(95, 130, "c.")]
        out = chunk_sentences(sents, MIN, MAX, OVL)
        assert (10, 85) in spans(out)
        assert all(c.end_s - c.start_s <= MAX or c.text == "very long." for c in out)

    @pytest.mark.parametrize("n,dur", [(1, 5.0), (13, 7.0), (40, 4.5), (25, 11.0)])
    def test_invariants(self, n, dur):
        sents = uniform(n, dur)
        out = chunk_sentences(sents, MIN, MAX, OVL)
        starts = {s.start_s for s in sents}
        ends = {s.end_s for s in sents}
        # boundaries are sentence boundaries
        assert all(c.start_s in starts and c.end_s in ends for c in out)
        # full coverage, in order, always progressing
        assert out[0].start_s == sents[0].start_s
        assert out[-1].end_s == sents[-1].end_s
        for a, b in pairwise(out):
            assert a.start_s < b.start_s
            assert b.start_s <= a.end_s  # no gaps between chunks
        # size limits
        assert all(c.end_s - c.start_s <= MAX for c in out)
        total = sents[-1].end_s - sents[0].start_s
        if total >= MIN:
            assert all(c.end_s - c.start_s >= MIN for c in out)

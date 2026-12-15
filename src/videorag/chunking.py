"""Transcript -> overlapping, sentence-aligned chunks.

Two pure functions are yours to implement (see TODOs); tests/test_chunking.py is the spec.
Run:  uv run pytest tests/test_chunking.py -v
"""

import re
from pathlib import Path

from videorag.config import Settings
from videorag.models import Chunk, Segment, Transcript, VideoMeta

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TERMINAL = (".", "!", "?", '."', '?"', '!"')


def split_text(text: str) -> list[str]:
    """Split on whitespace that follows . ! or ?  (given; deliberately naive)."""
    return [p for p in _SENTENCE_END.split(text.strip()) if p]


def ends_sentence(text: str) -> bool:
    return text.rstrip().endswith(_TERMINAL)

def to_sentences(segments: list[Segment], max_sentence_s: float = 20.0) -> list[Segment]:
    """Re-cut ASR segments into timed sentences.

    Rules (each one has a test):
    - Split every segment's text with split_text().
    - Pieces inside one segment get times by LINEAR INTERPOLATION on character
      position. With L = len(segment text) and a = char offset where a piece starts,
      the piece starts at  start + (end-start) * a/L  and ends where the NEXT piece
      starts (the last piece ends at the segment's end_s). So no gaps inside a segment.
    - A piece that does not end a sentence (see ends_sentence) is carried over and
      joined (with a single space) onto the first piece of the next segment; the
      merged sentence keeps the carried piece's start_s and the joined piece's end_s.
      If the merged text still doesn't end a sentence, keep carrying it.
    - Safety valve: Whisper often drops punctuation in fast speech, which would make
      one "sentence" minutes long. If merging the carried piece with the next piece
      would make it longer than max_sentence_s (piece.end_s - carried.start_s), emit
      the carried piece as a sentence on its own and carry/emit the new piece instead.
      (So segment boundaries act as fallback sentence boundaries.)
    - Whatever is still carried over at the very end is emitted as a final sentence.
    """
    out: list[Segment] = []
    pending: Segment | None = None

    for seg in segments:
        text = seg.text.strip()
        pieces = split_text(text)
        if not pieces:
            continue

        # Compute character start offsets for linear interpolation
        L = len(text)
        dur = seg.end_s - seg.start_s
        offsets: list[int] = []
        cursor = 0
        for piece in pieces:
            pos = text.find(piece, cursor)
            offsets.append(pos)
            cursor = pos + len(piece)

        for idx, piece in enumerate(pieces):
            p_start = seg.start_s + dur * (offsets[idx] / L)
            p_end = (
                seg.start_s + dur * (offsets[idx + 1] / L)
                if idx + 1 < len(pieces)
                else seg.end_s
            )
            cur = Segment(start_s=p_start, end_s=p_end, text=piece)

            if pending is not None:
                # Safety valve: flush pending if merging would exceed max_sentence_s
                if cur.end_s - pending.start_s > max_sentence_s:
                    out.append(pending)
                    pending = None
                else:
                    cur = Segment(
                        start_s=pending.start_s,
                        end_s=cur.end_s,
                        text=f"{pending.text} {cur.text}",
                    )
                    pending = None

            if ends_sentence(cur.text):
                out.append(cur)
            else:
                pending = cur

    if pending is not None:
        out.append(pending)

    return out


def chunk_sentences(
    sentences: list[Segment], min_s: float, max_s: float, overlap_s: float
) -> list[Segment]:
    """Group consecutive sentences into overlapping windows.

    Rules (each one has a test):
    - Greedy fill: start a chunk at sentence i and keep appending sentences while
      (last.end_s - first.start_s) <= max_s. A single sentence longer than max_s
      becomes a chunk on its own (never split a sentence).
    - Overlap: the next chunk starts at the EARLIEST sentence of the previous chunk
      (excluding its first sentence, so we always make progress) whose
      start_s >= prev_chunk.end_s - overlap_s. If none qualifies, start right after
      the previous chunk (no overlap).
    - Stop once a chunk contains the last sentence.
    - Short tail: if the LAST chunk is shorter than min_s, move its start backwards
      one sentence at a time until it is >= min_s (or it reaches sentence 0).
    - Chunk text = sentence texts joined with a single space; start_s/end_s come
      from the first/last sentence.
    """
    if not sentences:
        return []

    def make(i: int, j: int) -> Segment:
        return Segment(
            start_s=sentences[i].start_s,
            end_s=sentences[j].end_s,
            text=" ".join(s.text for s in sentences[i: j + 1]),
        )

    out: list[Segment] = []
    n = len(sentences)
    i = 0

    while i < n:
        # Greedy fill up to max_s (always takes at least sentence i)
        j = i
        while j + 1 < n and (sentences[j + 1].end_s - sentences[i].start_s) <= max_s:
            j += 1

        # Last chunk: expand backwards if shorter than min_s, then stop
        if j == n - 1:
            while i > 0 and (sentences[j].end_s - sentences[i].start_s) < min_s:
                i -= 1
            out.append(make(i, j))
            break

        out.append(make(i, j))

        # Overlap: earliest sentence in (i+1..j) starting at or after (end_s - overlap_s)
        cutoff = sentences[j].end_s - overlap_s
        next_i = j + 1
        for k in range(i + 1, j + 1):
            if sentences[k].start_s >= cutoff:
                next_i = k
                break
        i = next_i

    return out

# --- plumbing (given) --------------------------------------------------------------


def build_chunks(transcript: Transcript, meta: VideoMeta, settings: Settings) -> list[Chunk]:
    sentences = to_sentences(
        transcript.segments, settings.chunk_max_sentence_s)
    windows = chunk_sentences(
        sentences, settings.chunk_min_s, settings.chunk_max_s, settings.chunk_overlap_s
    )
    return [
        Chunk(video_id=meta.video_id, title=meta.title, start_s=w.start_s, end_s=w.end_s,
              text=w.text, source="speech")
        for w in windows
    ]


def stage_chunk(meta: VideoMeta, transcript: Transcript, settings: Settings) -> Path:
    out = settings.video_dir(meta.video_id) / "chunks.json"
    if out.exists():
        return out
    chunks = build_chunks(transcript, meta, settings)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("[\n" + ",\n".join(c.model_dump_json()
                   for c in chunks) + "\n]\n")
    tmp.rename(out)
    return out

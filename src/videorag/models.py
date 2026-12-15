"""Data shapes that flow between pipeline stages (and get cached as JSON on disk)."""

from typing import Literal

from pydantic import BaseModel


def fmt_ts(t: float) -> str:
    """Seconds -> 'm:ss' or 'h:mm:ss'."""
    t = int(t)
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class VideoMeta(BaseModel):
    video_id: str
    title: str
    source: str  # original URL or absolute local path
    kind: Literal["youtube", "local"]
    duration_s: float | None = None

    def url_at(self, t: float) -> str:
        """Deep link that opens the video at second `t`."""
        s = int(t)
        if self.kind == "youtube":
            return f"https://www.youtube.com/watch?v={self.video_id}&t={s}s"
        # Media-fragment URI: browsers seek the <video> to t seconds.
        return f"file://{self.source}#t={s}"


class Segment(BaseModel):
    """One ASR segment (Whisper emits roughly sentence/phrase-sized pieces)."""

    start_s: float
    end_s: float
    text: str


class Transcript(BaseModel):
    video_id: str
    asr_model: str
    language: str | None
    segments: list[Segment]


class Chunk(BaseModel):
    """Unit of retrieval. Fields mirror the metadata contract in CLAUDE.md."""

    video_id: str
    title: str
    start_s: float
    end_s: float
    text: str
    source: Literal["speech", "ocr", "caption"] = "speech"

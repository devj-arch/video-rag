"""Speech-to-text providers. Pick one via settings.asr_provider."""

from pathlib import Path
from typing import Protocol

from videorag.config import Settings
from videorag.models import Segment


class ASRProvider(Protocol):
    name: str  # recorded in transcript.json so we know which model produced it

    def transcribe(self, audio_path: Path) -> tuple[list[Segment], str | None]:
        """Return (segments, detected_language)."""
        ...


class MLXWhisperASR:
    """Whisper on Apple Silicon via MLX (runs on the M-series GPU, no CUDA needed)."""

    def __init__(self, model: str, language: str | None = None):
        self.name = model
        self.language = language

    def transcribe(self, audio_path: Path) -> tuple[list[Segment], str | None]:
        import mlx_whisper  # lazy: heavy import, only needed for this stage

        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=self.name,
            language=self.language,
            verbose=False,  # shows a progress bar instead of printing every segment
        )
        segments = [
            Segment(start_s=round(s["start"], 2), end_s=round(s["end"], 2), text=s["text"].strip())
            for s in result["segments"]
            if s["text"].strip()
        ]
        return segments, result.get("language")


def get_asr(settings: Settings) -> ASRProvider:
    if settings.asr_provider == "mlx-whisper":
        return MLXWhisperASR(settings.whisper_model, settings.language)
    raise ValueError(f"Unknown ASR provider: {settings.asr_provider!r}")

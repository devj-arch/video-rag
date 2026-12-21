"""Ingest stages: resolve source -> audio.wav -> transcript.json.

Each stage checks for its cached output first, so re-running is cheap and safe.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from videorag.config import Settings
from videorag.models import Transcript, VideoMeta
from videorag.providers.asr import get_asr


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def expand_source(source: str) -> list[str]:
    """A playlist URL -> one watch URL per video; anything else -> [source].
    Only URLs with list= are looked up, so single videos cost no extra network call."""
    if not (is_url(source) and "list=" in source):
        return [source]
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": "in_playlist"}) as ydl:
        info = ydl.extract_info(source, download=False)
    if info.get("_type") != "playlist":
        return [source]
    return [f"https://www.youtube.com/watch?v={e['id']}" for e in info["entries"] if e]


def _file_id(path: Path) -> str:
    """Stable id from file *content*, so renaming/moving the file doesn't re-ingest it."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"local-{h.hexdigest()[:12]}"


def _probe_duration(path: Path) -> float | None:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=False, capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


def resolve(source: str, settings: Settings) -> VideoMeta:
    """Figure out video_id/title without downloading anything; write meta.json."""
    if is_url(source):
        import yt_dlp

        with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
            info = ydl.extract_info(source, download=False)
        meta = VideoMeta(
            video_id=info["id"], title=info.get("title") or info["id"], source=source,
            kind="youtube", duration_s=info.get("duration"),
        )
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        meta = VideoMeta(
            video_id=_file_id(path), title=path.stem, source=str(path),
            kind="local", duration_s=_probe_duration(path),
        )

    vdir = settings.video_dir(meta.video_id)
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "meta.json").write_text(meta.model_dump_json(indent=2))
    return meta


def _to_wav(src: Path, dst: Path) -> None:
    """16 kHz mono PCM: what Whisper expects, so no resampling happens later."""
    tmp = dst.with_suffix(".tmp.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(tmp)],
        check=True,
    )
    tmp.rename(dst)  # atomic: a crash mid-write never leaves a "finished-looking" audio.wav


def stage_audio(meta: VideoMeta, settings: Settings) -> Path:
    vdir = settings.video_dir(meta.video_id)
    wav = vdir / "audio.wav"
    if wav.exists():
        return wav

    if meta.kind == "local":
        _to_wav(Path(meta.source), wav)
        return wav

    import yt_dlp

    dl_dir = vdir / "download"
    opts = {
        "quiet": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "outtmpl": str(dl_dir / "source.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([meta.source])
    (downloaded,) = dl_dir.glob("source.*")
    _to_wav(downloaded, wav)
    shutil.rmtree(dl_dir)
    return wav


def stage_transcribe(meta: VideoMeta, wav: Path, settings: Settings) -> Path:
    out = settings.video_dir(meta.video_id) / "transcript.json"
    if out.exists():
        return out

    asr = get_asr(settings)
    segments, language = asr.transcribe(wav)
    transcript = Transcript(
        video_id=meta.video_id, asr_model=asr.name, language=language, segments=segments
    )
    tmp = out.with_suffix(".tmp")
    tmp.write_text(transcript.model_dump_json(indent=2))
    tmp.rename(out)
    return out


def load_transcript(path: Path) -> Transcript:
    return Transcript.model_validate(json.loads(path.read_text()))

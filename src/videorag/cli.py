import time

import typer

from videorag import ingest as ing
from videorag.chunking import stage_chunk
from videorag.config import get_settings
from videorag.index import QdrantUnavailable, get_client, stage_index
from videorag.index import search as dense_search

app = typer.Typer(help="Ask Your Videos: local RAG over video transcripts.", no_args_is_help=True)


@app.callback()
def _root() -> None:
    """Keeps typer in multi-command mode even while there is only one command."""


def _fmt(t: float) -> str:
    t = int(t)
    h, m, s = t // 3600, t % 3600 // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@app.command()
def ingest(source: str = typer.Argument(..., help="YouTube URL or path to a local video/audio file")):
    """Download/extract audio and transcribe it (cached under data/<video_id>/)."""
    settings = get_settings()

    meta = ing.resolve(source, settings)
    dur = f" ({_fmt(meta.duration_s)})" if meta.duration_s else ""
    typer.echo(f"[resolve]    {meta.video_id}  {meta.title!r}{dur}")

    t0 = time.perf_counter()
    wav = ing.stage_audio(meta, settings)
    typer.echo(f"[audio]      {wav}  ({time.perf_counter() - t0:.1f}s)")

    t0 = time.perf_counter()
    tpath = ing.stage_transcribe(meta, wav, settings)
    elapsed = time.perf_counter() - t0
    transcript = ing.load_transcript(tpath)
    rtf = f", {meta.duration_s / elapsed:.0f}x realtime" if meta.duration_s and elapsed > 1 else ""
    typer.echo(
        f"[transcribe] {tpath}  ({len(transcript.segments)} segments, "
        f"lang={transcript.language}, {elapsed:.1f}s{rtf})"
    )

    cpath = stage_chunk(meta, transcript, settings)
    n = cpath.read_text().count('"video_id"')
    typer.echo(f"[chunk]      {cpath}  ({n} chunks)")

    t0 = time.perf_counter()
    n_pts, did = stage_index(meta, cpath, settings)
    note = f"{time.perf_counter() - t0:.1f}s" if did else "already indexed"
    typer.echo(f"[index]      {settings.qdrant_collection} @ {settings.qdrant_url}  ({n_pts} points, {note})")


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language question"),
    k: int = typer.Option(5, "--k", "-k", help="Number of chunks to return"),
    video: str | None = typer.Option(None, "--video", help="Restrict to one video_id"),
    full: bool = typer.Option(False, "--full", help="Print full chunk text"),
):
    """Dense top-k retrieval over indexed chunks (no LLM)."""
    from videorag.providers.embedder import get_embedder

    settings = get_settings()
    client = get_client(settings)  # check Qdrant before the slow model load
    t0 = time.perf_counter()
    embedder = get_embedder(settings)
    t1 = time.perf_counter()
    hits = dense_search(query, k, settings, embedder, video_id=video, client=client)
    t2 = time.perf_counter()

    typer.echo(f"query: {query!r}  (model load {t1 - t0:.1f}s, search {(t2 - t1) * 1000:.0f}ms)\n")
    if not hits:
        typer.echo("No results. Did you run `videorag ingest` first?")
        return
    for rank, h in enumerate(hits, 1):
        p = h.payload
        text = p["text"] if full else (p["text"][:280] + ("…" if len(p["text"]) > 280 else ""))
        typer.secho(f"#{rank}  score={h.score:.3f}  {p['title']}", bold=True)
        typer.echo(f"    [{_fmt(p['start_s'])} – {_fmt(p['end_s'])}]  {p['url']}")
        typer.echo(f"    {text}\n")


def main() -> None:
    try:
        app()
    except QdrantUnavailable as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise SystemExit(1) from None

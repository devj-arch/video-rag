import time

import typer

from videorag import ingest as ing
from videorag.chunking import stage_chunk
from videorag.config import get_settings
from videorag.index import QdrantUnavailable, stage_index
from videorag.models import fmt_ts
from videorag.providers.llm import LLMUnavailable

app = typer.Typer(help="Ask Your Videos: local RAG over video transcripts.", no_args_is_help=True)


@app.callback()
def _root() -> None:
    """Keeps typer in multi-command mode even while there is only one command."""


@app.command()
def ingest(
    source: str = typer.Argument(..., help="YouTube URL or path to a local video/audio file"),
):
    """Download/extract audio and transcribe it (cached under data/<video_id>/)."""
    settings = get_settings()

    meta = ing.resolve(source, settings)
    dur = f" ({fmt_ts(meta.duration_s)})" if meta.duration_s else ""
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
    typer.echo(
        f"[index]      {settings.qdrant_collection} @ {settings.qdrant_url}  ({n_pts} points, {note})"
    )


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language question"),
    k: int = typer.Option(5, "--k", "-k", help="Number of chunks to return"),
    video: str | None = typer.Option(None, "--video", help="Restrict to one video_id"),
    full: bool = typer.Option(False, "--full", help="Print full chunk text"),
    mode: str | None = typer.Option(
        None, "--mode", help="dense | bm25 | hybrid | rerank (default: settings.retrieval_mode)"
    ),
):
    """Top-k retrieval over indexed chunks (no LLM)."""
    from videorag.retrieval import Retriever

    retriever = Retriever(get_settings())  # checks Qdrant before any slow model load
    t0 = time.perf_counter()
    retriever.search("warmup", 1, mode=mode)  # load model / build index outside the timing
    t1 = time.perf_counter()
    hits = retriever.search(query, k, mode=mode, video_id=video)
    t2 = time.perf_counter()

    typer.echo(
        f"query: {query!r}  [{mode or retriever.settings.retrieval_mode}]  (load {t1 - t0:.1f}s, search {(t2 - t1) * 1000:.0f}ms)\n"
    )
    if not hits:
        typer.echo("No results. Did you run `videorag ingest` first?")
        return
    for rank, h in enumerate(hits, 1):
        p = h.payload
        text = p["text"] if full else (p["text"][:280] + ("…" if len(p["text"]) > 280 else ""))
        typer.secho(f"#{rank}  score={h.score:.3f}  {p['title']}", bold=True)
        typer.echo(f"    [{fmt_ts(p['start_s'])} – {fmt_ts(p['end_s'])}]  {p['url']}")
        typer.echo(f"    {text}\n")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question"),
    k: int = typer.Option(5, "--k", "-k", help="Number of chunks given to the LLM"),
    video: str | None = typer.Option(None, "--video", help="Restrict to one video_id"),
    show_sources: bool = typer.Option(False, "--show-sources", help="Also list uncited sources"),
    mode: str | None = typer.Option(
        None, "--mode", help="dense | bm25 | hybrid | rerank (default: settings.retrieval_mode)"
    ),
):
    """Answer a question from the videos, citing timestamps (retrieval + local LLM)."""
    from videorag.answer import generate_answer
    from videorag.providers.llm import get_llm
    from videorag.retrieval import Retriever

    settings = get_settings()
    retriever = Retriever(settings)
    hits = retriever.search(question, k, mode=mode, video_id=video)
    ans = generate_answer(question, hits, get_llm(settings), retriever.refuse_below(mode))

    typer.echo(f"\n{ans.text}\n")
    if ans.cited:
        typer.secho("Sources", bold=True)
        for s in ans.cited:
            typer.echo(f"  [{s.sid}] {s.title}  {fmt_ts(s.start_s)}-{fmt_ts(s.end_s)}  {s.url}")
    if ans.unknown_ids:
        typer.secho(f"  warning: cited unknown sources {ans.unknown_ids}", fg="yellow")
    if show_sources:
        typer.secho("Retrieved", bold=True)
        for s in ans.sources:
            typer.echo(f"  [{s.sid}] score={s.score:.3f}  {s.title}  {fmt_ts(s.start_s)}  {s.url}")
    if ans.llm:
        r = ans.llm
        typer.secho(
            f"\n{r.model}: {r.prompt_tokens} prompt + {r.completion_tokens} completion tokens, "
            f"{r.latency_s:.1f}s",
            dim=True,
        )


def main() -> None:
    try:
        app()
    except (QdrantUnavailable, LLMUnavailable) as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise SystemExit(1) from None

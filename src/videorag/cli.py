import time

import typer

from videorag.config import get_settings
from videorag.index import QdrantUnavailable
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
    """Download, transcribe, chunk and index a video (each stage cached under data/<video_id>/)."""
    from videorag.db import DB
    from videorag.pipeline import run_ingest

    settings = get_settings()

    def show(stage: str, message: str) -> None:
        if message:
            typer.echo(f"[{stage}]".ljust(13) + message)

    run_ingest(source, settings, DB(settings.db_path), on_stage=show)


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


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address"),
    port: int = typer.Option(8000, help="Port"),
    warmup: bool = typer.Option(True, help="Load models at startup instead of on first request"),
):
    """Run the HTTP API (docs at /docs)."""
    import uvicorn

    from videorag.api import create_app

    typer.echo(f"API docs: http://{host}:{port}/docs")
    uvicorn.run(create_app(warmup=warmup), host=host, port=port)


@app.command()
def worker():
    """Run the background ingest worker (needs Redis: docker compose up -d redis)."""
    import logging.config

    from arq import run_worker
    from arq.logs import default_log_config

    from videorag.worker import WorkerSettings

    logging.config.dictConfig(default_log_config(verbose=True))  # job start/finish lines
    settings = get_settings()
    typer.echo(
        f"worker: waiting for ingest jobs on {settings.redis_url} (Ctrl+C to stop).\n"
        "Submit one with: POST /jobs/ingest or /jobs/upload (see http://localhost:8000/docs)"
    )
    run_worker(WorkerSettings)


def main() -> None:
    try:
        app()
    except (QdrantUnavailable, LLMUnavailable) as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise SystemExit(1) from None

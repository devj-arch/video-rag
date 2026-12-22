# videorag — Ask Your Videos

Local RAG over videos: add a long video or a playlist, ask questions, get answers grounded in the
transcript and cited with timestamp deep links. Runs fully local on Apple Silicon (no paid APIs);
every model sits behind a provider interface so free and paid options can be benchmarked.

## Quickstart

Prerequisites: `ffmpeg`, Docker, [Ollama](https://ollama.com), and `deno` (`brew install deno`):
yt-dlp needs a JS runtime to solve YouTube's download challenge, otherwise downloads fail with
HTTP 403.

```bash
uv sync
docker compose up -d qdrant                          # vector DB, dashboard at http://localhost:6333/dashboard
uv run videorag ingest <youtube-url-or-local-file>   # audio -> transcript -> chunks -> Qdrant (each stage cached)
uv run videorag search "your question" --k 5 [--mode dense|bm25|hybrid|rerank] [--video <id>]
uv run videorag ask "your question" [--k 5] [--show-sources]   # cited answer from a local LLM (Ollama)
uv run pytest
```

### HTTP API

```bash
docker compose up -d                  # qdrant + redis
uv run videorag worker                # background ingest worker (one job at a time)
uv run videorag serve                 # API on http://localhost:8000, OpenAPI docs at /docs
```

| Endpoint | |
|---|---|
| `POST /ask` | `{question, k?, video_id?, mode?}` → answer with `[S#]` markers, sources (deep link, `cited` flag), timings, token counts |
| `POST /search` | same body, retrieval only |
| `POST /jobs/ingest` | `{source: <YouTube video or playlist URL>}` → 202 + one job per video |
| `POST /jobs/upload` | multipart file → 202 + job (local paths are never accepted over HTTP) |
| `GET /jobs/{id}`, `GET /jobs` | `queued → running (stage: resolve/audio/transcribe/chunk/index) → done/failed` |
| `GET /videos`, `GET /health` | catalog; Qdrant/Ollama/Redis status |

The API only records a job (SQLite) and enqueues its id (Redis/arq); the worker runs the cached
pipeline and writes progress back to SQLite. Submitting a source that is already queued or running
returns the existing job. After a job finishes, the next query sees the catalog changed and rebuilds
the in-memory BM25 index. Retrieval runs under a lock (PyTorch on MPS is not thread-safe); the
LLM call does not.

Measured on an M3 (warm, 10 eval questions): retrieval p50 1.06 s, LLM p50 11.1 s, 3 of 10 refused
without an LLM call; a 90 s uploaded clip went queued → done in 26 s.

Pipeline outputs live in `data/<video_id>/`: `meta.json`, `audio.wav`, `transcript.json`,
`chunks.json`, `embeddings.<model>.npz`. Delete a file to force that stage (and later ones) to rerun.

## Pipeline

| Stage | Implementation |
|---|---|
| Audio | yt-dlp / ffmpeg → 16 kHz mono wav |
| ASR | mlx-whisper (`whisper-large-v3-turbo`) |
| Chunking | sentence-aligned, 30–60 s windows with 10 s overlap; every chunk keeps `start_s`/`end_s` |
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers), cached per chunk id |
| Vector store | Qdrant, deterministic point ids so re-indexing is idempotent |
| Retrieval | dense + BM25 (in-memory, built from Qdrant payloads) fused with RRF, top 20 reranked by `bge-reranker-v2-m3` |
| Metadata / jobs | SQLite (video catalog, job status) + Redis/arq queue, FastAPI |
| Answering | Ollama `qwen2.5:14b`; sources passed as escaped `<source id="S1">` blocks, model cites `[S1]`, ids mapped back to deep links; transcripts treated as untrusted input; refuses with a fixed phrase |

## Evaluation

`eval/questions.jsonl` holds hand-written questions over 4 videos (spoken talk, engineering lecture,
fast-paced list video, short speech), including unanswerable ones for refusal testing. Gold labels
are **time spans**, not chunk ids, so the eval set survives re-chunking: a retrieved chunk counts as
relevant when it overlaps a gold span.

```bash
uv run python eval/run_retrieval.py --tag <name>     # prints Hit@k / MRR by question kind and by video
```

Every run is saved to `eval/results/` with its config and git revision.

**Retrieval** (48 answerable questions, labels `v3`; `uv run python eval/run_retrieval.py --mode <m>`):

| Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| dense (bge-small) | 0.521 | 0.771 | 0.833 | 0.896 | 0.659 |
| bm25 | 0.625 | 0.750 | 0.854 | 0.917 | 0.719 |
| hybrid (RRF of dense + bm25) | 0.583 | 0.812 | 0.917 | 0.979 | 0.720 |
| rerank, bge-reranker-base | 0.729 | 0.854 | 0.854 | 0.938 | 0.801 |
| **rerank, bge-reranker-v2-m3** (default) | **0.771** | **0.854** | **0.917** | **0.979** | **0.832** |

Dense and BM25 each win on 14 questions and lose on 14 others (paraphrases vs exact terms and
acronyms); fused, every question's answer is in someone's top 5, which is why hybrid + rerank wins.
The reranker scores 20 hybrid candidates in ~0.9 s on an M3.

**Answers** (all 62 questions incl. 14 unanswerable, `qwen2.5:14b`, top-5 sources,
`uv run python eval/run_answers.py --mode <m>`). Citations are checked against the gold time spans,
so no LLM judge:

| Retrieval | Answered with a correct citation | False refusals | Unanswerable refused | Citation precision | Invented ids | LLM calls |
|---|---|---|---|---|---|---|
| dense | 37/48 | 8/48 | 14/14 | 0.817 | 0 | 62 |
| rerank | 38/48 | 6/48 | 13/14* | 0.776 | 0 | 57 |

\* the one "miss" (neg-02) is a refusal phrased with citations ("The videos do not provide the
current value of the repo rate [S1][S2]"), which the scorer counts as an answer.

Retrieval improved far more than answers did: with reranking the right chunk is usually S1, but
the 14B model sometimes cites a neighbouring source or refuses on ASR-garbled terms
(Najdorf → "Neidorf"). The LLM is now the bottleneck.

Raw cosine similarity cannot separate answerable from unanswerable questions (ranges overlap);
reranker scores separate off-topic questions (top score <= 0.0001 vs >= 0.0006 for every
answerable one), so those are refused without an LLM call. On-topic questions the videos do not
answer still score up to 0.32, so the prompt-level refusal remains the main mechanism.

Main failure modes so far: ASR misspellings of names and terms (e.g. "Najdorf" → "Neidorf"),
rare acronyms, and chunks that mix several topics in list-style videos.

## Roadmap

- [x] 1. Ingest, transcribe, chunk, embed, retrieve (CLI)
- [x] 2. Eval set + baseline metrics
- [x] 3. LLM answers with timestamp citations and refusals
- [x] 4. Hybrid search (BM25 + dense) and reranking
- [x] 5. FastAPI + async ingestion jobs (Redis/Arq)
- [ ] 6. Frames / OCR for slide-heavy lectures
- [ ] 7. Observability + cost tracking
- [ ] 8. React UI with timestamp player
- [ ] 9. Docker Compose, CI with eval as a regression gate

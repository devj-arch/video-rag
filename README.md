# videorag — Ask Your Videos

Local RAG over videos: add a long video or a playlist, ask questions, get answers grounded in the
transcript and cited with timestamp deep links. Runs fully local on Apple Silicon (no paid APIs);
every model sits behind a provider interface so free and paid options can be benchmarked.

## Quickstart

```bash
uv sync
docker compose up -d qdrant                          # vector DB, dashboard at http://localhost:6333/dashboard
uv run videorag ingest <youtube-url-or-local-file>   # audio -> transcript -> chunks -> Qdrant (each stage cached)
uv run videorag search "your question" --k 5 [--video <video_id>] [--full]
uv run videorag ask "your question" [--k 5] [--show-sources]   # cited answer from a local LLM (Ollama)
uv run pytest
```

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

**Dense-retrieval baseline** (48 answerable questions, `baseline-v3`):

| Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| 0.521 | 0.771 | 0.833 | 0.896 | 0.659 |

**Answer eval** (`uv run python eval/run_answers.py`), all 62 questions incl. 14 unanswerable,
`qwen2.5:14b`, top-5 sources. Citations are checked against the gold time spans, so no LLM judge:

| Refusal recall | False refusals | Answers citing a correct span | Citation precision | Invented source ids |
|---|---|---|---|---|
| 14/14 | 8/48 (6 retrieval misses, 2 LLM) | 37/40 (0.925) | 0.817 | 0 |

Raw top-1 similarity does not separate answerable from unanswerable questions (ranges overlap),
so refusal is left to the LLM rather than a score threshold.

Main failure modes so far: ASR misspellings of names and terms (e.g. "Najdorf" → "Neidorf"),
rare acronyms, and chunks that mix several topics in list-style videos.

## Roadmap

- [x] 1. Ingest, transcribe, chunk, embed, retrieve (CLI)
- [x] 2. Eval set + baseline metrics
- [x] 3. LLM answers with timestamp citations and refusals
- [ ] 4. Hybrid search (BM25 + dense) and reranking
- [ ] 5. FastAPI + async ingestion jobs (Redis/Arq)
- [ ] 6. Frames / OCR for slide-heavy lectures
- [ ] 7. Observability + cost tracking
- [ ] 8. React UI with timestamp player
- [ ] 9. Docker Compose, CI with eval as a regression gate

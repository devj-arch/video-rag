"""Retrieval eval: run every answerable question in eval/questions.jsonl through dense search
(over ALL indexed videos) and report Hit@k / MRR, overall and per question kind.

    uv run python eval/run_retrieval.py [--k 10] [--min-overlap 3] [--tag baseline]

Each run is saved to eval/results/<timestamp>_<tag>.json (config + metrics + per-question
ranks), so later steps (hybrid search, reranking, chunk sizes) can be compared to this baseline.
"""

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from videorag.config import get_settings
from videorag.eval_metrics import EvalItem, is_relevant, reciprocal_rank, summarize
from videorag.retrieval import MODES, Retriever

EVAL_DIR = Path(__file__).parent
KS = [1, 3, 5, 10]


def load_items(path: Path) -> list[EvalItem]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("//")]
    return [EvalItem.model_validate_json(ln) for ln in lines]


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    ap.add_argument("--k", type=int, default=max(KS), help="hits retrieved per question")
    ap.add_argument("--min-overlap", type=float, default=3.0)
    ap.add_argument("--mode", choices=MODES, default="rerank")
    ap.add_argument("--tag", default=None, help="defaults to the mode name")
    args = ap.parse_args()

    settings = get_settings()
    items = [it for it in load_items(args.questions) if it.answerable]
    args.tag = args.tag or args.mode
    retriever = Retriever(settings)

    rows, by_kind, by_video = [], defaultdict(list), defaultdict(list)
    t0 = time.perf_counter()
    for it in items:
        hits = retriever.search(it.question, args.k, mode=args.mode)
        rels = [
            is_relevant(h.payload["video_id"], (h.payload["start_s"], h.payload["end_s"]), it,
                        args.min_overlap)
            for h in hits
        ]
        by_kind[it.kind].append(rels)
        by_video[it.video_id].append(rels)
        first = next((i + 1 for i, r in enumerate(rels) if r), None)
        rows.append({"id": it.id, "kind": it.kind, "question": it.question, "first_rank": first,
                     "rr": reciprocal_rank(rels),
                     "top": [(h.payload["video_id"], round(h.payload["start_s"]), round(h.score, 3))
                             for h in hits[:3]]})
    elapsed = time.perf_counter() - t0

    ks = [k for k in KS if k <= args.k]
    overall = summarize([r for v in by_kind.values() for r in v], ks)
    per_kind = {kind: summarize(v, ks) for kind, v in sorted(by_kind.items())}
    per_video = {vid: summarize(v, ks) for vid, v in sorted(by_video.items())}

    cols = [f"hit@{k}" for k in ks] + ["mrr", "n"]
    def table(title: str, groups: dict[str, dict[str, float]]) -> None:
        print(f"{title:20}" + "".join(f"{c:>8}" for c in cols))
        for name, m in groups.items():
            print(f"{name:20}" + "".join(f"{m[c]:>8.3f}" if c != "n" else f"{m[c]:>8}" for c in cols))
        print()

    table("by kind", {"ALL": overall, **per_kind})
    table("by video", per_video)
    print(f"{len(items)} questions in {elapsed:.1f}s")
    misses = [r for r in rows if r["first_rank"] is None]
    for r in misses:
        print(f"  MISS {r['id']:<10} {r['question']}")

    out = EVAL_DIR / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "tag": args.tag, "git": git_rev(), "questions": str(args.questions),
        "config": {"mode": args.mode, "embed_model": settings.embed_model,
                   "rerank_model": settings.rerank_model if args.mode == "rerank" else None, "k": args.k,
                   "min_overlap_s": args.min_overlap, "chunk_min_s": settings.chunk_min_s,
                   "chunk_max_s": settings.chunk_max_s, "chunk_overlap_s": settings.chunk_overlap_s},
        "overall": overall, "per_kind": per_kind, "per_video": per_video, "per_question": rows,
    }, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

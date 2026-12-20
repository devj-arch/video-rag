"""Answer eval: run EVERY question in eval/questions.jsonl (answerable or not) through
retrieval + LLM and report refusal and citation metrics.

    uv run python eval/run_answers.py [--k 5] [--tag qwen14b] [--only hs-01,neg-01]

Slow (one LLM call per question), so every answer is saved to eval/results/<ts>_answers_<tag>.json
with the full text, citations and token/latency numbers for reading through by hand.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from run_retrieval import EVAL_DIR, git_rev, load_items

from videorag.answer import generate_answer
from videorag.answer_metrics import AnswerRecord, citation_stats, refusal_stats
from videorag.config import get_settings
from videorag.eval_metrics import is_relevant
from videorag.models import fmt_ts
from videorag.providers.llm import get_llm
from videorag.retrieval import MODES, Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    ap.add_argument("--k", type=int, default=5, help="sources given to the LLM")
    ap.add_argument("--min-overlap", type=float, default=3.0)
    ap.add_argument("--mode", choices=MODES, default="rerank")
    ap.add_argument("--tag", default="answers")
    ap.add_argument("--only", default="", help="comma-separated question ids (for quick checks)")
    args = ap.parse_args()

    settings = get_settings()
    items = load_items(args.questions)
    if args.only:
        wanted = set(args.only.split(","))
        items = [it for it in items if it.id in wanted]
    retriever = Retriever(settings)
    llm = get_llm(settings)

    records, rows = [], []
    t0 = time.perf_counter()
    for n, it in enumerate(items, 1):
        hits = retriever.search(it.question, args.k, mode=args.mode)
        ans = generate_answer(it.question, hits, llm, retriever.refuse_below(args.mode))
        lat = ans.llm.latency_s if ans.llm else 0.0
        rel = [
            is_relevant(s.video_id, (s.start_s, s.end_s), it, args.min_overlap)
            for s in ans.cited
        ] if it.answerable else []
        # was the answer among the sources at all? splits "retrieval missed" from "LLM ignored it"
        gold_retrieved = it.answerable and any(
            is_relevant(s.video_id, (s.start_s, s.end_s), it, args.min_overlap)
            for s in ans.sources
        )
        records.append(AnswerRecord(id=it.id, kind=it.kind, answerable=it.answerable,
                                    refused=ans.refused, cited_relevant=rel,
                                    n_unknown=len(ans.unknown_ids)))
        verdict = ("refused" if ans.refused else "answered") + ("" if it.answerable else " (neg)")
        print(f"[{n:>2}/{len(items)}] {it.id:<12} {verdict:<16} cited={[s.sid for s in ans.cited]} "
              f"rel={rel} {lat:.1f}s{'' if ans.llm else ' (gated, no LLM call)'}", flush=True)
        rows.append({
            "id": it.id, "kind": it.kind, "answerable": it.answerable, "question": it.question,
            "answer": ans.text, "refused": ans.refused, "gold_retrieved": gold_retrieved,
            "cited": [{"sid": s.sid, "video_id": s.video_id, "t": fmt_ts(s.start_s),
                       "relevant": r} for s, r in zip(ans.cited, rel or [None] * len(ans.cited))],
            "unknown_ids": ans.unknown_ids,
            "retrieved": [(s.sid, s.video_id, round(s.start_s), round(s.score, 3))
                          for s in ans.sources],
            "llm_called": ans.llm is not None,
            "top_score": round(ans.sources[0].score, 4) if ans.sources else None,
            "prompt_tokens": ans.llm.prompt_tokens if ans.llm else 0,
            "completion_tokens": ans.llm.completion_tokens if ans.llm else 0,
            "latency_s": round(lat, 2),
        })
    elapsed = time.perf_counter() - t0

    ref, cit = refusal_stats(records), citation_stats(records)
    print("\nrefusal  ", "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in ref.items()))
    print("citations", "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in cit.items()))
    by_kind = defaultdict(list)
    for r in records:
        by_kind[r.kind].append(r)
    for kind, rs in sorted(by_kind.items()):
        print(f"  {kind:<13} refused {sum(r.refused for r in rs)}/{len(rs)}")
    lat = [r["latency_s"] for r in rows]
    print(f"\n{len(items)} questions in {elapsed / 60:.1f} min "
          f"(median LLM latency {sorted(lat)[len(lat) // 2]:.1f}s, "
          f"mean prompt {sum(r['prompt_tokens'] for r in rows) / len(rows):.0f} tokens)")
    for r in rows:
        if r["answerable"] == r["refused"]:
            what = "ANSWERED NEG "
            if r["answerable"]:
                what = "FALSE REFUSAL" + (" (LLM)" if r["gold_retrieved"] else " (retrieval)")
            print(f"  {what:<25} {r['id']:<12} {r['answer'][:90]!r}")

    out = EVAL_DIR / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_answers_{args.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "tag": args.tag, "git": git_rev(), "questions": str(args.questions),
        "config": {"mode": args.mode, "llm_model": settings.llm_model,
                   "rerank_model": settings.rerank_model if args.mode == "rerank" else None, "embed_model": settings.embed_model,
                   "k": args.k, "min_overlap_s": args.min_overlap,
                   "llm_temperature": settings.llm_temperature, "llm_num_ctx": settings.llm_num_ctx},
        "refusal": ref, "citations": cit,
        "llm_calls": sum(r["llm_called"] for r in rows), "per_question": rows,
    }, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

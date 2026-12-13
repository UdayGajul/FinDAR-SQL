"""Schema retrieval on FINCH (no LLM): recall / precision of the tables each method puts in the prompt.

  python experiments/finch_retrieval.py

For every evaluation question, retrieval runs on the question's own database (M2 alone, as in the paper's
schema-retrieval table) and is compared with the tables of the gold SQL. Writes results/finch_retrieval.json/.md.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import retrieval_prf
from src.finch import SPLIT_DIR, db_path
from src.pipeline import FinDARPipeline, apply_overrides
from src.utils import ROOT, load_tuned_config, read_jsonl, write_json

METHODS = ["full", "bm25", "dense", "threshold", "clustering", "hybrid"]
LABEL = {"full": "full schema", "bm25": "BM25 top-4", "dense": "dense top-4", "threshold": "per-table threshold [L01]",
         "clustering": "score clustering [L02]", "hybrid": "FinDAR hybrid (ours)"}


def main() -> None:
    cfg = load_tuned_config()
    items = read_jsonl(SPLIT_DIR / "eval.jsonl")
    out = {}
    for m in METHODS:
        acc = defaultdict(float)
        for it in items:
            pipe = FinDARPipeline(apply_overrides(cfg, {"database": str(db_path(it["db_id"])), "retrieval.method": m}))
            ctx = pipe.build_context(it["question"])
            r = retrieval_prf(ctx["tables"], it["gold_tables"])
            for k in ("recall", "precision", "perfect_recall"):
                acc[k] += r[k]
            acc["k"] += len(ctx["tables"])
            acc["schema_chars"] += len(ctx["schema"])
            acc["db_tables"] += len(pipe.cat.tables)
        n = len(items)
        out[m] = {k: v / n for k, v in acc.items()}
        rr, pp = out[m]["recall"], out[m]["precision"]
        out[m]["f1"] = 2 * rr * pp / (rr + pp) if rr + pp else 0.0
        out[m]["schema_tokens"] = out[m].pop("schema_chars") / 3.5
        print(m, {k: round(v, 3) for k, v in out[m].items()})
    write_json(ROOT / "results" / "finch_retrieval.json", out)
    lines = ["# Schema retrieval on FINCH (438 evaluation questions, own database)", "",
             "| method | recall | precision | F1 | all gold tables found | tables | schema tokens |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {LABEL[m]} | {v['recall']:.3f} | {v['precision']:.3f} | {v['f1']:.3f} | {100 * v['perfect_recall']:.1f}% | "
              f"{v['k']:.2f} | {v['schema_tokens']:.0f} |" for m, v in out.items()]
    (ROOT / "results" / "finch_retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

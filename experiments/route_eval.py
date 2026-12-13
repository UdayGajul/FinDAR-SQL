"""M0 database routing accuracy (no LLM needed).

  python experiments/route_eval.py

1. Tuning: route the FINCH tune questions (151, training databases) among all training databases that have
   tune questions, over a small grid of router weights; pick the best by top-1 accuracy.
2. Test: route the 438 evaluation questions among the 7 evaluation databases with the chosen weights.
Writes results/routing.json and results/routing.md, and the chosen weights to configs/tuned_routing.json.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.finch import SPLIT_DIR, db_path
from src.finch.download import EVAL_DBS
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval.db_router import DatabaseRouter
from src.utils import ROOT, load_tuned_config, read_jsonl, write_json

GRID = {"routing.top_tables": [1, 2, 3, 5], "routing.value_weight": [0.0, 0.5, 1.0], "routing.memory_weight": [0.0, 1.0],
        "routing.coverage_weight": [0.0, 1.0, 2.0, 3.0, 4.0, 6.0]}


def pipes_for(dbs: list[str], cfg: dict) -> dict:
    return {d: FinDARPipeline(apply_overrides(cfg, {"database": str(db_path(d))})) for d in dbs}


def evaluate(router: DatabaseRouter, items: list[dict]) -> dict:
    top1 = top2 = 0
    per = defaultdict(lambda: [0, 0])
    conf_ok, conf_bad, lat = [], [], []
    for it in items:
        t0 = time.perf_counter()
        rs = router.route(it["question"])
        lat.append(time.perf_counter() - t0)
        order = [r.db for r in rs]
        ok = order[0] == it["db_id"]
        top1 += ok
        top2 += it["db_id"] in order[:2]
        for k in (it["db_id"], "difficulty:" + it["difficulty"]):
            per[k][0] += ok
            per[k][1] += 1
        (conf_ok if ok else conf_bad).append(rs[0].confidence)
    n = len(items)
    return {"n": n, "top1": top1 / n, "top2": top2 / n, "latency_ms": 1000 * sum(lat) / n,
            "by": {k: {"acc": v[0] / v[1], "n": v[1]} for k, v in sorted(per.items())},
            "mean_conf_correct": sum(conf_ok) / max(1, len(conf_ok)), "mean_conf_wrong": sum(conf_bad) / max(1, len(conf_bad))}


def main() -> None:
    cfg = load_tuned_config()
    tune = read_jsonl(SPLIT_DIR / "tune.jsonl")
    ev = read_jsonl(SPLIT_DIR / "eval.jsonl")
    tune_dbs = sorted({it["db_id"] for it in tune})
    print(f"tuning pool: {len(tune_dbs)} training databases, {len(tune)} questions")
    tpipes = pipes_for(tune_dbs, cfg)
    grid = []
    for combo in itertools.product(*GRID.values()):
        ov = dict(zip(GRID, combo))
        r = evaluate(DatabaseRouter(tpipes, apply_overrides(cfg, ov)), tune)
        grid.append({**ov, "top1": r["top1"], "top2": r["top2"]})
        print(ov, f"top1={r['top1']:.3f} top2={r['top2']:.3f}")
    best = max(grid, key=lambda g: (g["top1"], g["top2"], -g["routing.top_tables"]))
    chosen = {k.split(".")[1]: best[k] for k in GRID}
    write_json(ROOT / "configs" / "tuned_routing.json", chosen)
    print("chosen:", chosen)
    eval_dbs = [d.lower() for d in EVAL_DBS]
    epipes = pipes_for(eval_dbs, cfg)
    test = evaluate(DatabaseRouter(epipes, apply_overrides(cfg, {f"routing.{k}": v for k, v in chosen.items()})), ev)
    # ablations on the test pool (reported, never used for choosing)
    abl = {}
    for name, ov in {"bm25+dense only (no evidence terms)": {"routing.value_weight": 0.0, "routing.memory_weight": 0.0,
                                                             "routing.coverage_weight": 0.0},
                     "without M3 value evidence": {"routing.value_weight": 0.0},
                     "without M1 memory evidence": {"routing.memory_weight": 0.0},
                     "without schema-vocabulary coverage": {"routing.coverage_weight": 0.0}}.items():
        c = apply_overrides(cfg, {**{f"routing.{k}": v for k, v in chosen.items()}, **ov})
        abl[name] = evaluate(DatabaseRouter(epipes, c), ev)
    out = {"chosen": chosen, "tune_pool": tune_dbs, "grid": grid, "test": test, "ablations": abl}
    write_json(ROOT / "results" / "routing.json", out)
    lines = ["# M0 database routing", "",
             f"Weights chosen on {len(tune)} tune questions routed among {len(tune_dbs)} FINCH training databases: `{chosen}`.", "",
             f"**Test: {test['n']} FINCH evaluation questions routed among the 7 evaluation databases: "
             f"top-1 {100 * test['top1']:.1f}%, top-2 {100 * test['top2']:.1f}%, {test['latency_ms']:.0f} ms/question.**", "",
             "| | accuracy % | n |", "|---|---|---|"]
    lines += [f"| {k} | {100 * v['acc']:.1f} | {v['n']} |" for k, v in test["by"].items()]
    lines += ["", f"Mean confidence when right {test['mean_conf_correct']:.2f}, when wrong {test['mean_conf_wrong']:.2f}.", "",
              "| ablation (test pool) | top-1 % | top-2 % |", "|---|---|---|",
              f"| full router | {100 * test['top1']:.1f} | {100 * test['top2']:.1f} |"]
    lines += [f"| {k} | {100 * v['top1']:.1f} | {100 * v['top2']:.1f} |" for k, v in abl.items()]
    (ROOT / "results" / "routing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

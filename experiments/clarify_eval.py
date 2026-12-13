"""M0 clarification: when should the system ask "which database do you mean?" (no LLM needed).

  python experiments/clarify_eval.py

The router is "unsure" when the runner-up database scores at least ``ask_ratio`` x the top score. Then the
system shows the two candidates and the user picks one.

1. Tuning: on the FINCH tune questions routed among the training databases, pick the smallest ``ask_ratio``
   (i.e. the most willing to ask) whose ask rate stays at or below ASK_BUDGET.
2. Test: on the 438 evaluation questions report the ask rate, how often an asked question was really misrouted,
   and routing accuracy with clarification (the user picks the right database when it is one of the two shown).
3. End to end (simulated user): asked questions whose database is among the two shown are answered on that
   database (outcome of the database-given run); all others keep the outcome of the routed run.
Writes results/clarify.json and results/clarify.md and stores ask_ratio in configs/tuned_routing.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.route_eval import pipes_for
from src.evaluation.metrics import bootstrap_ci, mcnemar
from src.finch import SPLIT_DIR
from src.finch.download import EVAL_DBS
from src.retrieval.db_router import DatabaseRouter
from src.utils import ROOT, load_tuned_config, read_jsonl, write_json

ASK_BUDGET = 0.20                     # ask at most one question in five (on the tuning pool)
RATIOS = [0.80, 0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995]
PAIRS = [("ft_ours", "ft_ours_auto"), ("ours_base", "ours_base_auto"), ("finch_ours", "finch_ours_auto")]


def stats(routes_by_item: list[tuple[dict, list]], ratio: float) -> dict:
    n = len(routes_by_item)
    asked = right = asked_wrong = 0
    for it, rs in routes_by_item:
        ask = len(rs) > 1 and rs[1].score >= ratio * rs[0].score
        top1 = rs[0].db == it["db_id"]
        if ask:
            asked += 1
            asked_wrong += not top1
            right += it["db_id"] in (rs[0].db, rs[1].db)
        else:
            right += top1
    return {"ratio": ratio, "ask_rate": asked / n, "acc_with_clarify": right / n,
            "asked_were_misrouted": asked_wrong / asked if asked else 0.0, "n_asked": asked}


def main() -> None:
    cfg = load_tuned_config()
    tune = read_jsonl(SPLIT_DIR / "tune.jsonl")
    ev = read_jsonl(SPLIT_DIR / "eval.jsonl")
    tpool = sorted({it["db_id"] for it in tune})
    tr = DatabaseRouter(pipes_for(tpool, cfg), cfg)
    t_routes = [(it, tr.route(it["question"])) for it in tune]
    tgrid = [stats(t_routes, r) for r in RATIOS]
    ok = [g for g in tgrid if g["ask_rate"] <= ASK_BUDGET]
    assert ok, "no ratio meets the ask budget on the tuning pool"
    chosen = min(ok, key=lambda g: g["ratio"])["ratio"]
    er = DatabaseRouter(pipes_for([d.lower() for d in EVAL_DBS], cfg), cfg)
    e_routes = [(it, er.route(it["question"])) for it in ev]
    egrid = [stats(e_routes, r) for r in RATIOS]
    test = stats(e_routes, chosen)
    test["top1_without"] = sum(rs[0].db == it["db_id"] for it, rs in e_routes) / len(ev)

    # end to end, simulated user
    e2e = {}
    ask = {it["id"]: (rs[1].score >= chosen * rs[0].score, it["db_id"] in (rs[0].db, rs[1].db)) for it, rs in e_routes}
    for given, auto in PAIRS:
        pg, pa = ROOT / "results" / "finch_runs" / f"{given}__finch.jsonl", ROOT / "results" / "finch_runs" / f"{auto}__finch.jsonl"
        if not (pg.exists() and pa.exists()):
            continue
        g = {r["id"]: r for r in map(json.loads, pg.read_text().splitlines())}
        a = {r["id"]: r for r in map(json.loads, pa.read_text().splitlines())}
        ids = [i for i in g if i in a]
        if len(ids) < len(ev):
            continue  # incomplete run
        clar = [g[i]["ex"] if ask[i][0] and ask[i][1] else a[i]["ex"] for i in ids]
        xa = [a[i]["ex"] for i in ids]
        m, lo, hi = bootstrap_ci(clar)
        e2e[auto] = {"ex_auto": sum(xa) / len(ids), "ex_clarify": m, "ci95": [lo, hi], "ex_given": sum(g[i]["ex"] for i in ids) / len(ids),
                     "p_vs_auto": mcnemar(xa, clar)["p"]}
    cfgp = ROOT / "configs" / "tuned_routing.json"
    tuned = json.loads(cfgp.read_text())
    tuned["ask_ratio"] = chosen
    write_json(cfgp, tuned)
    out = {"ask_budget": ASK_BUDGET, "ask_ratio": chosen, "tune_grid": tgrid, "test_grid": egrid, "test": test, "end_to_end": e2e}
    write_json(ROOT / "results" / "clarify.json", out)
    lines = ["# M0 clarification (\"which database do you mean?\")", "",
             f"Ask when the runner-up database scores >= {chosen} x the top one (chosen on the tuning pool: the most willing "
             f"setting that asks at most {100 * ASK_BUDGET:.0f}% of the time).", "",
             f"**Test (438 questions): asks {100 * test['ask_rate']:.1f}% of the time; {100 * test['asked_were_misrouted']:.1f}% of "
             f"the asked questions were really misrouted. Routing accuracy {100 * test['top1_without']:.1f}% -> "
             f"{100 * test['acc_with_clarify']:.1f}% with clarification.**", "",
             "| ask ratio | ask rate tune % | acc tune % | ask rate test % | acc test % |", "|---|---|---|---|---|"]
    lines += [f"| {t['ratio']} | {100 * t['ask_rate']:.1f} | {100 * t['acc_with_clarify']:.1f} | {100 * e['ask_rate']:.1f} | "
              f"{100 * e['acc_with_clarify']:.1f} |" for t, e in zip(tgrid, egrid)]
    if e2e:
        lines += ["", "End to end, simulated user (EX %):", "", "| system | database given | auto | auto + clarification | p (vs auto) |",
                  "|---|---|---|---|---|"]
        lines += [f"| `{k}` | {100 * v['ex_given']:.1f} | {100 * v['ex_auto']:.1f} | **{100 * v['ex_clarify']:.1f}** | {v['p_vs_auto']:.3g} |"
                  for k, v in e2e.items()]
    (ROOT / "results" / "clarify.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

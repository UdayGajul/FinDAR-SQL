"""Gap G-e: can the knowledge memory be built automatically instead of by hand?

  python experiments/automem_eval.py

Compares the hand-written memory (configs/finch_memory.yaml) with the memory built automatically from each
database (src/retrieval/auto_memory.py) on the 438 FINCH evaluation questions:
  * effort: hand-written lines vs build time;
  * coverage: questions with at least one database-specific memory hit;
  * schema retrieval (M2, no LLM): gold-table recall / precision / all-gold-tables-found with manual, automatic
    and no memory;
  * end-to-end execution accuracy from the runs (base3b_ours / base3b_automem / base3b_nomem and
    ft_ours / ft_automem / ft_ours_nomem), with exact McNemar tests;
  * staleness: a copy of a database gets a new value; the memory must notice and rebuild itself.
Writes results/auto_memory.json and results/auto_memory.md.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import mcnemar, retrieval_prf
from src.finch import db_path
from src.finch.download import EVAL_DBS
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval import auto_memory
from src.utils import ROOT, load_tuned_config, read_jsonl, write_json

RUNS = ROOT / "results" / "finch_runs"
TRIPLES = [("3B", "base3b_ours", "base3b_automem", "base3b_nomem"), ("1.5B synthetic-tuned", "ft_ours", "ft_automem", "ft_ours_nomem")]
FORCED = {"3B": "base3b_automem_forced"}   # automatic memory whose tables are forced into the schema (not soft evidence)


def run_rows(name: str) -> dict:
    p = RUNS / f"{name}__finch.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def staleness_check() -> dict:
    src = db_path("restaurant_bills")
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d) / "restaurant_bills.sqlite"
        shutil.copy(src, dst)
        cache = Path(d) / "mem"
        time.sleep(0.05)
        m1, built1 = auto_memory.load_or_build(dst, cache)
        m2, built2 = auto_memory.load_or_build(dst, cache)           # unchanged: reused
        con = sqlite3.connect(dst)
        cols = [r[1] for r in con.execute("PRAGMA table_info(customer)")]
        row = {c: None for c in cols}
        row.update({cols[0]: 999, "name": "Sachin Tendulkar", "nationality": "India"})
        con.execute(f"INSERT INTO customer ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", [row[c] for c in cols])
        con.commit()
        con.close()
        t0 = time.perf_counter()
        m3, built3 = auto_memory.load_or_build(dst, cache)
        dt = time.perf_counter() - t0
        rule = next((e["rule"] for e in m3["entries"] if e["id"] == "auto_customer_nationality"), "")
    return {"first_build": built1, "reused_when_unchanged": not built2, "rebuilt_after_change": built3,
            "new_value_in_memory": "India" in rule, "rebuild_s": round(dt, 3), "rule_after": rule}


def main() -> None:
    cfg0 = load_tuned_config()
    items = read_jsonl("data/finch/splits/eval.jsonl")
    dbs = [d.lower() for d in EVAL_DBS]
    variants = {"manual": {"memory.source": "manual"}, "auto": {"memory.source": "auto"},
                "auto_forced": {"memory.source": "auto", "retrieval.auto_memory_force": True, "retrieval.auto_memory_weight": 1.0},
                "none": {"memory.enabled": False}}
    pipes = {src: {d: FinDARPipeline(apply_overrides(cfg0, {"database": str(db_path(d)), **ov})) for d in dbs}
             for src, ov in variants.items()}
    # effort and size
    manual_entries = [e for e in __import__("yaml").safe_load((ROOT / "configs/finch_memory.yaml").read_text())["entries"]]
    per_db = {}
    for d in dbs:
        m = auto_memory.build(db_path(d))   # built from scratch (catalog read fresh), so build_s is the full cost
        kinds = {}
        for e in m["entries"]:
            k = "format" if e["id"].startswith("auto_fmt") else ("codes" if "=" in e["rule"] or "holds values" in e["rule"] else "meaning")
            kinds[k] = kinds.get(k, 0) + 1
        per_db[d] = {"manual_entries": sum(1 for e in manual_entries if e.get("db") == d), "auto_entries": len(m["entries"]),
                     "auto_kinds": kinds, "build_s": m["built_s"]}
    manual_lines = sum(1 for l in (ROOT / "configs/finch_memory.yaml").read_text().splitlines() if l.strip() and not l.strip().startswith("#"))
    # coverage + retrieval (no LLM)
    ret = {}
    for src in variants:
        hit, rec, prec, perf = 0, [], [], []
        for it in items:
            p = pipes[src][it["db_id"]]
            ctx = p.build_context(it["question"])
            if any(not m["id"].startswith(("percentage", "year_filter", "average")) for m in ctx["memory"]):
                hit += 1
            r = retrieval_prf(ctx["tables"], it["gold_tables"])
            rec.append(r["recall"]); prec.append(r["precision"]); perf.append(r["perfect_recall"])
        n = len(items)
        ret[src] = {"questions_with_db_hit": hit / n, "table_recall": sum(rec) / n, "table_precision": sum(prec) / n,
                    "all_gold_tables": sum(perf) / n}
    # end-to-end
    e2e = []
    for label, man, auto, none in TRIPLES:
        R = {k: run_rows(k) for k in (man, auto, none)}
        if not all(R.values()):
            continue
        ids = sorted(set.intersection(*(set(v) for v in R.values())))
        acc = {k: sum(R[k][i]["ex"] for i in ids) / len(ids) for k in R}
        e2e.append({"model": label, "n": len(ids), "manual": acc[man], "auto": acc[auto], "none": acc[none],
                    "auto_vs_manual": mcnemar([R[man][i]["ex"] for i in ids], [R[auto][i]["ex"] for i in ids]),
                    "auto_vs_none": mcnemar([R[none][i]["ex"] for i in ids], [R[auto][i]["ex"] for i in ids]),
                    "manual_vs_none": mcnemar([R[none][i]["ex"] for i in ids], [R[man][i]["ex"] for i in ids]),
                    "by_db": {d: {k: sum(R[x][i]["ex"] for i in ids if R[x][i]["db_id"] == d) / max(1, sum(1 for i in ids if R[man][i]["db_id"] == d))
                                  for k, x in (("manual", man), ("auto", auto), ("none", none))} for d in dbs}})
        fr = run_rows(FORCED.get(label, ""))
        if fr and set(ids) <= set(fr):
            e2e[-1]["auto_forced"] = sum(fr[i]["ex"] for i in ids) / len(ids)
            e2e[-1]["forced_vs_manual"] = mcnemar([R[man][i]["ex"] for i in ids], [fr[i]["ex"] for i in ids])
    stale = staleness_check()
    out = {"per_db": per_db, "manual_nonblank_lines": manual_lines, "auto_total_entries": sum(v["auto_entries"] for v in per_db.values()),
           "auto_build_s_total": round(sum(v["build_s"] for v in per_db.values()), 3),
           "manual_db_entries_total": sum(v["manual_entries"] for v in per_db.values()),
           "retrieval": ret, "end_to_end": e2e, "staleness": stale}
    write_json(ROOT / "results" / "auto_memory.json", out)
    L = ["# Automatic knowledge memory (gap G-e)", "",
         f"Hand-written memory: {out['manual_db_entries_total']} database-specific entries ({manual_lines} non-blank YAML lines, written by a person). "
         f"Automatic memory: {out['auto_total_entries']} entries for the 7 databases, built in {out['auto_build_s_total']:.2f} s with no human writing and no LLM call.", "",
         "| Database | hand-written entries | automatic entries | build (s) |", "|---|---|---|---|"]
    for d, v in per_db.items():
        L.append(f"| {d} | {v['manual_entries']} | {v['auto_entries']} | {v['build_s']:.3f} |")
    L += ["", "Schema retrieval on the 438 questions (M2, no LLM):", "", "| Memory | questions with a database-specific hit | table recall | table precision | all gold tables found |",
          "|---|---|---|---|---|"]
    for k, v in ret.items():
        L.append(f"| {k} | {100 * v['questions_with_db_hit']:.1f} % | {100 * v['table_recall']:.1f} | {100 * v['table_precision']:.1f} | {100 * v['all_gold_tables']:.1f} |")
    if e2e:
        L += ["", "End-to-end execution accuracy (database given):", "", "| Model | hand-written | automatic | none | auto vs hand-written | auto vs none |", "|---|---|---|---|---|---|"]
        for e in e2e:
            L.append(f"| {e['model']} | {100 * e['manual']:.1f} | {100 * e['auto']:.1f} | {100 * e['none']:.1f} | "
                     f"p = {e['auto_vs_manual']['p']:.3g} (+{e['auto_vs_manual']['b_only']} / -{e['auto_vs_manual']['a_only']}) | "
                     f"p = {e['auto_vs_none']['p']:.3g} (+{e['auto_vs_none']['b_only']} / -{e['auto_vs_none']['a_only']}) |")
        for e in e2e:
            if "auto_forced" in e:
                L.append(f"\n{e['model']}: automatic memory with forced tables {100 * e['auto_forced']:.1f} (vs hand-written p = {e['forced_vs_manual']['p']:.3g}).")
    L += ["", f"Staleness check: a new value ('India') added to a copy of restaurant_bills -> memory rebuilt: {stale['rebuilt_after_change']}, "
          f"new value in the memory: {stale['new_value_in_memory']}, rebuild took {stale['rebuild_s']} s; unchanged database reused: {stale['reused_when_unchanged']}."]
    (ROOT / "results" / "auto_memory.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

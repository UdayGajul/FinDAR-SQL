"""FINCH benchmark report: EX overall and by difficulty / source / database, with paired tests.

  python experiments/finch_report.py

Reads results/finch_runs/<system>__finch.jsonl and writes
results/finch_report.md and results/finch_report.json. Systems that have not been run
are simply absent (nothing is hard-coded).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import bootstrap_ci, mcnemar
from src.utils import ROOT, write_json

RUNS = ROOT / "results" / "finch_runs"
ORDER = ["base_full", "base3b_full", "base_bm25", "base_dense", "l01_threshold", "l02_clustering", "l13_values_revise",
         "l14_selfcons", "ours_base", "base3b_ours", "ft_full", "ft_ours_full", "ft_ours_nomem", "ft_ours_novals",
         "ft_ours_nocorr", "ft_ours", "finch_full", "finch_ours_full", "finch_ours_nomem",
         "finch_ours_novals", "finch_ours_nocorr", "finch_ours", "ours_base_auto", "finch_ours_auto", "ft_ours_auto",
         "base3b_nomem", "base3b_automem", "base3b_automem_forced", "ft_automem", "base3b_xc_auto"]
LABEL = {
    "base_full": "Qwen2.5-Coder-1.5B, full schema, zero-shot",
    "base3b_full": "Qwen2.5-Coder-3B, full schema, zero-shot",
    "base_bm25": "1.5B + BM25 top-4 tables",
    "base_dense": "1.5B + dense top-4 tables",
    "l01_threshold": "Re-impl. MRS-Agent-style per-table threshold [L01]",
    "l02_clustering": "Re-impl. Bozdemir & Bilgin clustering + repair [L02]",
    "l13_values_revise": "Re-impl. TCSR-SQL-style values + revise [L13]",
    "l14_selfcons": "GradeSQL-family majority vote, N=5 [L14]",
    "base3b_ours": "FinDAR-SQL pipeline, untuned 3B",
    "ft_ours_full": "Full system w/o retrieval (M2)",
    "ft_ours_nomem": "Full system w/o knowledge memory (M1)",
    "ft_ours_novals": "Full system w/o value alignment (M3)",
    "ft_ours_nocorr": "Full system w/o self-correction (M5)",
    "ours_base": "FinDAR-SQL pipeline, untuned 1.5B",
    "ft_full": "Synthetic-tuned 1.5B, full schema, no modules",
    "ft_ours": "FinDAR-SQL full system (synthetic-tuned 1.5B)",
    "finch_full": "FINCH-tuned 1.5B, full schema, no modules",
    "finch_ours_full": "FINCH-tuned + modules, w/o retrieval (M2)",
    "finch_ours_nomem": "FINCH-tuned, w/o knowledge memory (M1)",
    "finch_ours_novals": "FINCH-tuned, w/o value alignment (M3)",
    "finch_ours_nocorr": "FINCH-tuned, w/o self-correction (M5)",
    "finch_ours": "FinDAR-SQL full system, FINCH-tuned 1.5B",
    "ours_base_auto": "untuned 1.5B + pipeline, database chosen by M0 router",
    "finch_ours_auto": "FINCH-tuned + pipeline, database chosen by M0 router",
    "ft_ours_auto": "Full system, database chosen by M0 router (database not given)",
    "base3b_nomem": "3B pipeline w/o knowledge memory (M1)",
    "base3b_automem": "3B pipeline, memory built automatically (G-e)",
    "base3b_automem_forced": "3B pipeline, automatic memory with forced tables",
    "ft_automem": "Synthetic-tuned 1.5B pipeline, memory built automatically (G-e)",
    "base3b_xc_auto": "3B, automatic memory, database chosen by M0, explanation + confidence (demo setting)",
}
# (a, b): is b better than a?  Main claims first, then ablations against the full system.
PAIRS = [("base_full", "ft_ours"), ("base3b_full", "ft_ours"), ("l01_threshold", "ft_ours"), ("l02_clustering", "ft_ours"),
         ("l13_values_revise", "ft_ours"), ("l14_selfcons", "ft_ours"), ("base3b_ours", "ft_ours"),
         ("ft_ours_full", "ft_ours"), ("ft_ours_nomem", "ft_ours"), ("ft_ours_novals", "ft_ours"), ("ft_ours_nocorr", "ft_ours"),
         ("base_full", "ours_base"), ("base_full", "ft_full"), ("ft_full", "ft_ours"), ("ours_base", "ft_ours"), ("ft_ours", "finch_ours"), ("ours_base", "finch_ours"), ("base_full", "finch_ours"),
         ("finch_full", "finch_ours"), ("finch_ours_full", "finch_ours"), ("finch_ours_nomem", "finch_ours"),
         ("finch_ours_novals", "finch_ours"), ("finch_ours_nocorr", "finch_ours"),
         ("ft_ours", "ft_ours_auto"), ("ours_base", "ours_base_auto"), ("finch_ours", "finch_ours_auto"), ("base_full", "ft_ours_auto"),
         ("base3b_full", "base3b_ours"), ("ours_base", "base3b_ours"), ("l13_values_revise", "base3b_ours"), ("l14_selfcons", "base3b_ours"),
         ("base_full", "base3b_full"),
         ("base3b_ours", "base3b_automem"), ("base3b_ours", "base3b_automem_forced"), ("base3b_automem", "base3b_automem_forced"), ("base3b_nomem", "base3b_automem"), ("base3b_nomem", "base3b_ours"),
         ("ft_ours", "ft_automem"), ("ft_ours_nomem", "ft_automem"), ("base3b_automem", "base3b_xc_auto"),
         ("ft_ours_auto", "base3b_xc_auto")]


def load(name: str) -> dict[str, dict]:
    p = RUNS / f"{name}__finch.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    runs = {n: load(n) for n in ORDER}
    runs = {n: r for n, r in runs.items() if r}
    if not runs:
        print("no FINCH runs in", RUNS)
        return
    full_n = max(len(r) for r in runs.values())
    partial = [n for n, r in runs.items() if len(r) < full_n]
    if partial:
        print("skipping incomplete runs:", ", ".join(f"{n} ({len(runs[n])}/{full_n})" for n in partial))
    runs = {n: r for n, r in runs.items() if len(r) == full_n}
    out: dict = {"systems": {}, "pairs": []}
    lines = ["# FINCH benchmark results", "",
             "Execution accuracy (EX, %) on the FINCH dev + test partitions: 7 databases that never appear in training "
             "or tuning (BIRD `financial`, `debit_card_specializing`; Spider `customers_and_orders`, `e_commerce`, "
             "`real_estate_rentals`, `restaurant_bills`, `real_estate_properties`). Difficulty labels are FINCH's own.", "",
             "| System | n | EX [95% CI] | easy | medium | hard | BIRD | Spider | valid | s/q |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, rows in runs.items():
        items = list(rows.values())
        m, lo, hi = bootstrap_ci([it["ex"] for it in items])

        def sub(key, val):
            xs = [it["ex"] for it in items if it.get(key) == val]
            return (sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)
        d = {lvl: sub("difficulty", lvl) for lvl in ("easy", "medium", "hard")}
        src = {s: sub("source", s) for s in ("bird", "spider")}
        dbs = sorted({it["db_id"] for it in items})
        per_db = {db: sub("db_id", db) for db in dbs}
        valid = sum(it["valid"] for it in items) / len(items)
        lat = sum(it["latency_s"] for it in items) / len(items)
        out["systems"][n] = {"label": LABEL[n], "n": len(items), "complete": len(items) == full_n, "ex": m, "ci95": [lo, hi],
                             "by_difficulty": {k: {"ex": v[0], "n": v[1]} for k, v in d.items()},
                             "by_source": {k: {"ex": v[0], "n": v[1]} for k, v in src.items()},
                             "by_db": {k: {"ex": v[0], "n": v[1]} for k, v in per_db.items()},
                             "valid": valid, "latency_s": lat,
                             "routing_acc": (sum(bool(it.get("routing_ok")) for it in items) / len(items))
                             if any(it.get("routing_ok") is not None for it in items) else None}
        flag = "" if len(items) == full_n else " (partial)"
        lines.append(f"| {LABEL[n]} (`{n}`){flag} | {len(items)} | **{pct(m)}** [{pct(lo)}-{pct(hi)}] | "
                     + " | ".join(pct(d[k][0]) for k in ("easy", "medium", "hard")) + " | "
                     + " | ".join(pct(src[k][0]) for k in ("bird", "spider")) + f" | {pct(valid)} | {lat:.2f} |")
    lines += ["", "Difficulty sizes: " + ", ".join(f"{k} {v['n']}" for k, v in
                                                    next(iter(out["systems"].values()))["by_difficulty"].items()), ""]
    lines += ["## Per database (EX %)", "", "| System | " + " | ".join(sorted(next(iter(out["systems"].values()))["by_db"])) + " |",
              "|---|" + "---|" * len(next(iter(out["systems"].values()))["by_db"])]
    for n, s in out["systems"].items():
        lines.append(f"| `{n}` | " + " | ".join(pct(v["ex"]) for _, v in sorted(s["by_db"].items())) + " |")
    lines += ["", "## Paired comparisons (exact McNemar, two-sided)", "", "| A | B | EX A | EX B | B-only | A-only | p |", "|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        if a not in runs or b not in runs:
            continue
        ids = sorted(set(runs[a]) & set(runs[b]))
        xa = [runs[a][i]["ex"] for i in ids]
        xb = [runs[b][i]["ex"] for i in ids]
        t = mcnemar(xa, xb)
        rec = {"a": a, "b": b, "n": len(ids), "ex_a": sum(xa) / len(ids), "ex_b": sum(xb) / len(ids), **t}
        out["pairs"].append(rec)
        lines.append(f"| `{a}` | `{b}` | {pct(rec['ex_a'])} | {pct(rec['ex_b'])} | {t['b_only']} | {t['a_only']} | {t['p']:.3g} |")
    (ROOT / "results" / "finch_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(ROOT / "results" / "finch_report.json", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

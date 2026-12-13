"""Debit-card rule-conflict fix: before/after report on the 64 debit_card_specializing questions.

The re-runs (about 70 min on an M-series laptop, database given, greedy decoding):
  SYS=base3b_ours,l14_selfcons,ours_base,ours_base_auto,ft_ours,ft_ours_full,ft_ours_novals,ft_ours_nocorr,ft_ours_auto,finch_ours,finch_ours_full,finch_ours_novals,finch_ours_nocorr,finch_ours_auto
  python experiments/run_eval.py --systems $SYS --splits finch --dbs debit_card_specializing --set memory.rule_overrides=false --out results/finch_runs_debitfix/before
  python experiments/run_eval.py --systems $SYS --splits finch --dbs debit_card_specializing --set memory.rule_overrides=true  --out results/finch_runs_debitfix/after
Then: python experiments/debitfix_report.py   (writes results/finch_runs_debitfix/summary_before_after.json; read-only otherwise)
"""
import json, sys, re
from pathlib import Path
from scipy.stats import binomtest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval.memory import KnowledgeMemory
R = Path(__file__).resolve().parents[1] / "results"; D = R / "finch_runs_debitfix"
mem = KnowledgeMemory(str(Path(__file__).resolve().parents[1] / "configs" / "finch_memory.yaml"), db="debit_card_specializing")
def load(p): return {r["id"]: r for r in map(json.loads, open(p))} if p.exists() else None
def ex(r): return str(r["ex"]) in ("1", "True", "true", "1.0")
def strf(r): return bool(re.search(r"strftime\([^)]*yearmonth|strftime\([^)]*\bdate\b", (r.get("pred_sql") or "").lower())) and "yearmonth" in (r.get("pred_sql") or "").lower()
systems = sorted(p.name.split("__")[0] for p in (D / "before").glob("*__finch-dbs.jsonl"))
conf = None; rows = []
for s in systems:
    b, a = load(D/"before"/f"{s}__finch-dbs.jsonl"), load(D/"after"/f"{s}__finch-dbs.jsonl")
    st = load(R/"finch_runs"/f"{s}__finch.jsonl")
    st = {k: v for k, v in st.items() if v["db_id"] == "debit_card_specializing"} if st else None
    if conf is None:
        conf = {i for i, r in b.items() if {"dc_consumption", "year_filter"} <= {h.id for h in mem.lookup(r["question"])}}
    def acc(x, ids=None):
        ids = ids or list(x)
        return sum(ex(x[i]) for i in ids if i in x), len([i for i in ids if i in x])
    line = {"system": s, "stored": acc(st) if st else None, "before": acc(b),
            "before_conf": acc(b, list(conf)), "before_strf": sum(strf(r) for r in b.values())}
    if a and len(a) == len(b):
        ids = sorted(set(a) & set(b))
        up = sum(ex(a[i]) and not ex(b[i]) for i in ids); dn = sum(ex(b[i]) and not ex(a[i]) for i in ids)
        line.update(after=acc(a), after_conf=acc(a, list(conf)), after_strf=sum(strf(r) for r in a.values()),
                    up=up, down=dn, p=binomtest(min(up, dn), up + dn, .5).pvalue if up + dn else 1.0)
    rows.append(line)
print(f"conflict questions (both rules match): {len(conf)} of 64")
for l in rows: print(json.dumps(l))
json.dump({"n_conflict": len(conf), "conflict_ids": sorted(conf), "rows": rows}, open(D / "summary_before_after.json", "w"), indent=1)

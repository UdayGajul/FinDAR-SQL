"""End-to-end Text-to-SQL evaluation (E2-E6).

  python experiments/run_eval.py --systems base_full,ours_base --splits test,unseen
  python experiments/run_eval.py --systems finch_ours --splits finch --difficulty hard
  python experiments/run_eval.py --list

Splits: test / unseen / unseen_mem (FinBank) and finch / finch_tune (FINCH benchmark,
one database per item: data/finch/splits/{eval,tune}.jsonl).

Each *system* = model (GGUF) + pipeline overrides. One llama-server is started per model
and reused by all systems that share it. Per-item outcomes go to
results/runs/<system>__<split>.jsonl and summaries to results/runs/summary.json.
Never tunes anything: all configuration comes from configs/ (+ dev-tuned retrieval).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil
import yaml

from src.evaluation.metrics import retrieval_prf, score_item, summarize
from src.finch import db_path as finch_db
from src.llm.client import LLMClient
from src.llm.server import start_server, stop_server
from src.finch.download import EVAL_DBS
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval.db_router import DatabaseRouter, answer_auto
from src.sql.executor import Executor
from src.utils import ROOT, get_logger, load_tuned_config, read_jsonl, resolve, write_json

log = get_logger("eval")
BASE15 = "models/base/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
BASE3 = "models/base/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
FT = "models/finetuned/findar-qwen2.5-coder-1.5b-q4_k_m.gguf"
FT_GOLD = "models/finetuned/findar-qwen2.5-coder-1.5b-gold-q4_k_m.gguf"
FT_FINCH = "models/finetuned/findar-finch-qwen2.5-coder-1.5b-q4_k_m.gguf"   # Phase D (Colab, FINCH train)

OFF = {"memory.enabled": False, "values.enabled": False, "correction.enabled": False}
OURS = {"memory.enabled": True, "values.enabled": True, "correction.enabled": True, "retrieval.method": "hybrid"}

SYSTEMS: dict[str, dict] = {
    # ----- baselines without our fine-tuned model (Phase A)
    "base_full":        {"model": BASE15, "ov": {**OFF, "retrieval.method": "full"}, "desc": "Qwen2.5-Coder-1.5B, full schema, zero-shot"},
    "base_bm25":        {"model": BASE15, "ov": {**OFF, "retrieval.method": "bm25"}, "desc": "1.5B + BM25 top-k tables"},
    "base_dense":       {"model": BASE15, "ov": {**OFF, "retrieval.method": "dense"}, "desc": "1.5B + dense (bge-small) top-k tables"},
    "l02_clustering":   {"model": BASE15, "ov": {**OFF, "retrieval.method": "clustering", "correction.enabled": True},
                         "desc": "Re-impl. Bozdemir&Bilgin [L02]: dynamic-k hierarchical clustering + sample values + error repair"},
    "l01_threshold":    {"model": BASE15, "ov": {**OFF, "retrieval.method": "threshold"},
                         "desc": "Re-impl. MRS-Agent-style [L01] independent per-table filtering (embedding proxy), single view"},
    "l13_values_revise": {"model": BASE15, "ov": {**OFF, "retrieval.method": "dense", "values.enabled": True, "correction.enabled": True},
                         "desc": "Re-impl. TCSR-SQL-style [L13]: value self-retrieval + generate-execute-revise"},
    "l14_selfcons":     {"model": BASE15, "ov": {**OURS, "correction.enabled": False, "selection.enabled": True, "selection.n": 5},
                         "desc": "GradeSQL [L14] baseline family: execution-consistency majority vote (N=5) on our context"},
    "ours_base":        {"model": BASE15, "ov": OURS, "desc": "FinDAR-SQL pipeline with the UNTUNED 1.5B model"},
    "ours_base_nomem":  {"model": BASE15, "ov": {**OURS, "memory.enabled": False}, "desc": "ablation: w/o knowledge memory (M1)"},
    "ours_base_novals": {"model": BASE15, "ov": {**OURS, "values.enabled": False}, "desc": "ablation: w/o value alignment (M3)"},
    "ours_base_nocorr": {"model": BASE15, "ov": {**OURS, "correction.enabled": False}, "desc": "ablation: w/o self-correction (M5)"},
    "ours_base_full":   {"model": BASE15, "ov": {**OURS, "retrieval.method": "full"}, "desc": "ablation: w/o schema retrieval (M2)"},
    "base3b_full":      {"model": BASE3, "ov": {**OFF, "retrieval.method": "full"}, "desc": "Qwen2.5-Coder-3B, full schema, zero-shot"},
    "base3b_ours":      {"model": BASE3, "ov": OURS, "desc": "FinDAR-SQL pipeline with the untuned 3B model"},
    # ----- Phase G: automatic memory (gap G-e) and explanation + confidence (gap G-i)
    "base3b_automem":   {"model": BASE3, "ov": {**OURS, "memory.source": "auto"}, "desc": "3B pipeline, memory built automatically (G-e)"},
    "base3b_nomem":     {"model": BASE3, "ov": {**OURS, "memory.enabled": False}, "desc": "3B pipeline, w/o memory"},
    "base3b_automem_forced": {"model": BASE3, "ov": {**OURS, "memory.source": "auto", "retrieval.auto_memory_force": True,
                                                       "retrieval.auto_memory_weight": 1.0},
                          "desc": "3B, automatic memory treated like hand-written (tables forced in; first design)"},
    "ft_automem":       {"model": FT, "ov": {**OURS, "memory.source": "auto"}, "desc": "fine-tuned 1.5B pipeline, automatic memory (G-e)"},
    "base3b_xc_auto":   {"model": BASE3, "ov": {**OURS, "memory.source": "auto", "explain.enabled": True}, "route": True,
                         "desc": "3B, automatic memory, M0 routing, explanation + confidence (G-e + G-i; the demo setting)"},
    # ----- Phase C (need the fine-tuned GGUF from Colab)
    "ft_ours":          {"model": FT, "ov": OURS, "desc": "FinDAR-SQL (full system): retrieval-aware fine-tuned 1.5B"},
    "ft_full":          {"model": FT, "ov": {**OFF, "retrieval.method": "full"}, "desc": "fine-tuned 1.5B, full schema, no modules"},
    "ft_ours_full":     {"model": FT, "ov": {**OURS, "retrieval.method": "full"}, "desc": "fine-tuned + modules, w/o retrieval"},
    "ft_ours_nocorr":   {"model": FT, "ov": {**OURS, "correction.enabled": False}, "desc": "fine-tuned, w/o self-correction"},
    "ft_ours_nomem":    {"model": FT, "ov": {**OURS, "memory.enabled": False}, "desc": "fine-tuned, w/o memory"},
    "ft_ours_novals":   {"model": FT, "ov": {**OURS, "values.enabled": False}, "desc": "fine-tuned, w/o value alignment"},
    "ftgold_ours":      {"model": FT_GOLD, "ov": OURS, "desc": "ablation: fine-tuned on GOLD-schema prompts, used with retrieval"},
    # ----- Phase D: FINCH benchmark (need the FINCH fine-tuned GGUF from Colab)
    "finch_ours":       {"model": FT_FINCH, "ov": OURS, "desc": "FinDAR-SQL (full system): retrieval-aware fine-tuned on FINCH train DBs"},
    "finch_full":       {"model": FT_FINCH, "ov": {**OFF, "retrieval.method": "full"}, "desc": "FINCH-tuned 1.5B, full schema, no modules"},
    "finch_ours_full":  {"model": FT_FINCH, "ov": {**OURS, "retrieval.method": "full"}, "desc": "FINCH-tuned + modules, w/o retrieval"},
    "finch_ours_nomem": {"model": FT_FINCH, "ov": {**OURS, "memory.enabled": False}, "desc": "FINCH-tuned, w/o memory"},
    "finch_ours_novals": {"model": FT_FINCH, "ov": {**OURS, "values.enabled": False}, "desc": "FINCH-tuned, w/o value alignment"},
    "finch_ours_nocorr": {"model": FT_FINCH, "ov": {**OURS, "correction.enabled": False}, "desc": "FINCH-tuned, w/o self-correction"},
    # ----- automatic database selection (M0 router): the question alone, the database is not given
    "ft_ours_auto":     {"model": FT, "ov": OURS, "route": True, "desc": "full system + M0 database routing (database not given)"},
    "ours_base_auto":   {"model": BASE15, "ov": OURS, "route": True, "desc": "pipeline with untuned 1.5B + M0 database routing"},
    "finch_ours_auto":  {"model": FT_FINCH, "ov": OURS, "route": True, "desc": "FINCH-tuned full system + M0 database routing"},
}

# FinBank splits (test / unseen) are archived in archive_finbank/data/splits and no longer evaluated.
SPLIT_FILES = {"finch": "data/finch/splits/eval.jsonl", "finch_tune": "data/finch/splits/tune.jsonl"}




def server_rss_mb(proc) -> float:
    try:
        return psutil.Process(proc.pid).memory_info().rss / 1e6
    except psutil.Error:
        return float("nan")


def run_system(name: str, spec: dict, items: list[dict], split: str, base_cfg: dict, llm: LLMClient, proc, out_dir: Path,
               limit: int | None) -> dict:
    extra = {"memory.include_insurance": True} if split.startswith("unseen_mem") else {}
    cfg = apply_overrides(base_cfg, {**spec["ov"], **extra})
    pipes: dict[str, FinDARPipeline] = {}
    execs: dict[str, Executor] = {}

    def for_db(it):
        """FinBank items use the configured DB; FINCH items carry their own db_id."""
        key = it.get("db_id") or "finbank"
        if key not in pipes:
            dcfg = cfg if key == "finbank" else apply_overrides(cfg, {"database": str(finch_db(key))})
            pipes[key] = FinDARPipeline(dcfg, llm=llm)
            execs[key] = Executor(resolve(dcfg["database"]), timeout_ms=60000)
        return pipes[key], execs[key]
    router = None
    if spec.get("route"):  # M0: one pipeline per database of the split's pool, the router picks one per question
        # filtered FINCH runs (e.g. one database) still route among all 7 evaluation databases
        pool = [d.lower() for d in EVAL_DBS] if split.split("-")[0] == "finch" else sorted({it["db_id"] for it in items})
        rp = {d: FinDARPipeline(apply_overrides(cfg, {"database": str(finch_db(d))}), llm=llm) for d in pool}
        router = DatabaseRouter(rp, cfg)
    cache: dict = {}
    path = out_dir / f"{name}__{split}.jsonl"
    done = {}
    if path.exists():  # resume
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            done[r["id"]] = r
    rows = list(done.values())
    peak = 0.0
    with open(path, "a", encoding="utf-8") as f:
        for i, it in enumerate(items[:limit] if limit else items):
            if it["id"] in done:
                continue
            pipe, ex = for_db(it)
            t0 = time.perf_counter()
            routed = tried = None
            try:
                if router:
                    tr, routed, _, tried = answer_auto(router, router.pipes, it["question"], cfg["routing"].get("fallback_margin", 0.9))
                else:
                    tr = pipe.answer(it["question"])
                err = None
            except Exception as e:  # noqa: BLE001 - recorded as a failed item, never silently dropped
                tr, err = None, f"{type(e).__name__}: {e}"
            dt = time.perf_counter() - t0
            pred = tr.sql if tr else ""
            s = score_item(ex, it["sql"], pred, cache.setdefault(it.get("db_id") or "finbank", {}))
            if router and routed != it.get("db_id"):
                s["ex"] = s["em"] = 0  # answered on the wrong database: wrong, even if the gold DB happens to share table names
            rp = retrieval_prf(tr.tables if tr else [], it["gold_tables"])
            peak = max(peak, server_rss_mb(proc))
            r = {"id": it["id"], "system": name, "split": split, "db_id": it.get("db_id", "finbank"), "source": it.get("source", "finbank"),
                 "domain": it["domain"], "difficulty": it["difficulty"],
                 "tags": it.get("tags", []), "question": it["question"], "gold_sql": it["sql"], "pred_sql": pred, **s,
                 "latency_s": round(dt, 3), "n_llm_calls": tr.n_llm_calls if tr else 0, "prompt_tokens": tr.prompt_tokens if tr else 0,
                 "n_tables": len(tr.tables) if tr else 0, "ret_recall": rp["recall"], "ret_precision": rp["precision"],
                 "ret_perfect": rp["perfect_recall"], "repairs": max(0, (tr.n_llm_calls - 1)) if tr else 0,
                 "steps": tr.steps if tr else [], "routed_db": routed, "routing_ok": (routed == it.get("db_id")) if router else None,
                 "dbs_tried": tried, "error": err or (tr.error if tr else None), "server_rss_mb": round(peak, 1)}
            if tr is not None and tr.conf_features:  # gap G-i
                r.update({"explanation": tr.explanation, "conf_features": tr.conf_features, "confidence": tr.confidence,
                          "explain_s": tr.latency.get("explain_s")})
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            if len(rows) % 10 == 0:
                acc = sum(x["ex"] for x in rows) / len(rows)
                log.info("%s/%s %d/%d EX=%.3f last=%.1fs", name, split, len(rows), len(items), acc, dt)
    summ = summarize(rows, base_cfg["evaluation"]["bootstrap_samples"])
    summ.update({"system": name, "split": split, "desc": spec["desc"], "model": spec["model"], "overrides": spec["ov"],
                 "server_peak_rss_mb": max((r.get("server_rss_mb") or 0) for r in rows) if rows else None,
                 "machine": f"{platform.system()} {platform.machine()} {platform.processor()}"})
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="base_full,ours_base")
    ap.add_argument("--splits", default="finch")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--difficulty", default=None, help="comma list, e.g. easy or medium,hard (filters the split)")
    ap.add_argument("--dbs", default=None, help="FINCH only: comma list of db_id to keep")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--out", default="results/finch_runs")
    ap.add_argument("--set", default=None, help="extra overrides for every system, e.g. memory.rule_overrides=false")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in SYSTEMS.items():
            print(f"{k:20s} {v['model']:55s} {v['desc']}")
        return
    base_cfg = load_tuned_config()
    if a.set:   # e.g. --set memory.rule_overrides=false (re-creates the original rule behaviour)
        kv = dict(x.split("=", 1) for x in a.set.split(","))
        base_cfg = apply_overrides(base_cfg, {k: yaml.safe_load(v) for k, v in kv.items()})
    out_dir = resolve(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [s.strip() for s in a.systems.split(",") if s.strip()]
    splits = {s: read_jsonl(SPLIT_FILES[s]) for s in a.splits.split(",")}
    if a.difficulty or a.dbs:
        dif = set(a.difficulty.split(",")) if a.difficulty else None
        dbs = set(a.dbs.split(",")) if a.dbs else None
        splits = {s: [it for it in v if (not dif or it["difficulty"] in dif) and (not dbs or it.get("db_id") in dbs)]
                  for s, v in splits.items()}
        # filtered runs get their own files so they never mix with full-split results
        tag = "_".join(filter(None, [a.difficulty and a.difficulty.replace(",", "+"), a.dbs and "dbs"]))
        splits = {f"{s}-{tag}": v for s, v in splits.items()}
    summ_path = out_dir / "summary.json"
    allsum = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    by_model: dict[str, list[str]] = {}
    for n in names:
        by_model.setdefault(SYSTEMS[n]["model"], []).append(n)
    for model, group in by_model.items():
        if not resolve(model).exists():
            log.error("model %s missing - skipping %s", model, group)
            continue
        proc = start_server(model, port=a.port, ctx=a.ctx, cfg=base_cfg, log_name=f"llama_eval_{Path(model).stem}.log")
        try:
            llm = LLMClient(base_cfg, backend="local", base_url=f"http://127.0.0.1:{a.port}/v1")
            for n in group:
                for split, items in splits.items():
                    log.info("=== %s on %s (%d items)", n, split, len(items))
                    s = run_system(n, SYSTEMS[n], items, split, base_cfg, llm, proc, out_dir, a.limit)
                    allsum[f"{n}__{split}"] = s
                    write_json(summ_path, allsum)
                    log.info("%s/%s: EX=%.3f [%.3f,%.3f] EM=%.3f valid=%.3f lat=%.1fs calls=%.2f",
                             n, split, s["ex"], *s["ex_ci95"], s["em"], s["valid"], s["latency_mean_s"] or -1, s["llm_calls_mean"])
        finally:
            stop_server(proc)


if __name__ == "__main__":
    main()

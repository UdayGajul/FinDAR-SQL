"""Evaluation metrics: execution accuracy (EX), exact match (EM, normalised string),
valid-SQL rate, retrieval recall/precision/F1, latency; breakdowns; bootstrap CIs; McNemar."""
from __future__ import annotations

import math
import random
from collections import defaultdict

import numpy as np

from src.sql.analysis import has_order_by, normalize, results_match
from src.sql.executor import Executor


def score_item(ex: Executor, gold_sql: str, pred_sql: str, gold_rows_cache: dict) -> dict:
    if gold_sql not in gold_rows_cache:
        g = ex.run_all(gold_sql)
        gold_rows_cache[gold_sql] = g.rows if g.ok else None
    gold_rows = gold_rows_cache[gold_sql]
    out = {"em": int(bool(pred_sql) and normalize(pred_sql) == normalize(gold_sql)), "valid": 0, "ex": 0}
    if not pred_sql:
        return out
    p = ex.run_all(pred_sql)
    out["valid"] = int(p.ok)
    if p.ok and gold_rows is not None:
        out["ex"] = int(results_match(gold_rows, p.rows, has_order_by(gold_sql)))
    return out


def retrieval_prf(pred: list[str], gold: list[str]) -> dict:
    ps, gs = set(pred), set(gold)
    tp = len(ps & gs)
    rec = tp / len(gs) if gs else 1.0
    prec = tp / len(ps) if ps else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"recall": rec, "precision": prec, "f1": f1, "perfect_recall": int(gs <= ps), "k": len(ps)}


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar(a: list[int], b: list[int]) -> dict:
    """Exact (binomial) McNemar test on paired binary outcomes."""
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = n01 + n10
    if n == 0:
        return {"b_only": n01, "a_only": n10, "p": 1.0}
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return {"b_only": n01, "a_only": n10, "p": min(1.0, 2 * p)}


def breakdown(items: list[dict], key: str, metric: str = "ex") -> dict:
    d = defaultdict(list)
    for it in items:
        ks = it[key] if isinstance(it[key], list) else [it[key]]
        for k in ks:
            d[k].append(it[metric])
    return {k: {"n": len(v), metric: float(np.mean(v))} for k, v in sorted(d.items())}


def summarize(items: list[dict], n_boot: int = 2000) -> dict:
    ex = [it["ex"] for it in items]
    m, lo, hi = bootstrap_ci(ex, n_boot)
    lat = [it["latency_s"] for it in items if it.get("latency_s") is not None]
    s = {"n": len(items), "ex": m, "ex_ci95": [lo, hi], "em": float(np.mean([it["em"] for it in items])),
         "valid": float(np.mean([it["valid"] for it in items])),
         "latency_mean_s": float(np.mean(lat)) if lat else None, "latency_p50_s": float(np.median(lat)) if lat else None,
         "latency_p90_s": float(np.quantile(lat, 0.9)) if lat else None,
         "llm_calls_mean": float(np.mean([it.get("n_llm_calls", 1) for it in items])),
         "prompt_tokens_mean": float(np.mean([it.get("prompt_tokens", 0) for it in items])),
         "by_difficulty": breakdown(items, "difficulty"), "by_domain": breakdown(items, "domain"),
         "by_source": breakdown([it for it in items if it.get("source")], "source"),
         "by_tag": breakdown([it for it in items if it.get("tags")], "tags")}
    if items and "ret_recall" in items[0]:
        s["table_recall"] = float(np.mean([it["ret_recall"] for it in items]))
        s["table_precision"] = float(np.mean([it["ret_precision"] for it in items]))
        s["table_perfect_recall"] = float(np.mean([it["ret_perfect"] for it in items]))
    return s

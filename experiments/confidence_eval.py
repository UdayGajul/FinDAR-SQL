"""Gap G-i: does the answer confidence tell a non-expert user when to check an answer?

  python experiments/confidence_eval.py --fit        # fit on the FINCH training databases -> configs/tuned_confidence.json
  python experiments/confidence_eval.py              # evaluate on the 438 FINCH evaluation questions

Calibration data: results/finch_runs/<system>__finch_tune.jsonl (151 questions on FINCH's 24 *training* databases,
routed by M0 over those 24 databases). Test data: <system>__finch.jsonl (438 questions, 7 evaluation databases).
Nothing is fitted or chosen on the evaluation databases.

Reports AUROC (how well the score separates right from wrong answers) with bootstrap 95 % CIs and paired
bootstrap tests against simpler signals, the share of wrong answers the system flags "please check", the accuracy
of the answers it marks "high confidence", the Brier score and the expected calibration error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.confidence import FEATURES, MODEL_PATH, ConfidenceModel
from src.utils import ROOT, write_json

RUNS = ROOT / "results" / "finch_runs"
SEED = 42


def load(system: str, split: str) -> list[dict]:
    p = RUNS / f"{system}__{split}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("conf_features")]


def matrix(rows: list[dict], feats: list[str], impute: dict) -> np.ndarray:
    X = []
    for r in rows:
        f = r["conf_features"]
        X.append([float(impute.get(k, 0.0) if f.get(k) is None else f[k]) for k in feats])
    return np.array(X)


def fit(rows: list[dict], feats: list[str]) -> dict:
    y = np.array([r["ex"] for r in rows])
    impute = {k: float(np.mean([r["conf_features"][k] for r in rows if r["conf_features"].get(k) is not None] or [0.0]))
              for k in feats}
    X = matrix(rows, feats, impute)
    mean, std = X.mean(0), X.std(0)
    std[std == 0] = 1.0
    lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - mean) / std, y)
    p = lr.predict_proba((X - mean) / std)[:, 1]
    # threshold: Youden's J on the calibration data (best balance of caught errors and kept right answers)
    ts = np.unique(p)
    j = [((p >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) - ((p >= t) & (y == 0)).sum() / max(1, (y == 0).sum()) for t in ts]
    thr = float(ts[int(np.argmax(j))])
    right = [r["conf_features"] for r in rows if r["ex"] == 1]

    def q(k, a):
        v = [f[k] for f in right if f.get(k) is not None]
        return float(np.quantile(v, a)) if v else None
    return {"features": feats, "mean": mean.tolist(), "std": std.tolist(), "coef": lr.coef_[0].tolist(),
            "intercept": float(lr.intercept_[0]), "threshold": thr, "impute": impute,
            "reason_cuts": {"rt_sim": q("rt_sim", 0.2), "lp_mean": q("lp_mean", 0.2), "router_ratio": 0.9},
            "fitted_on": "FINCH training databases (finch_tune split, 151 questions); never the evaluation databases",
            "n_fit": len(rows), "fit_accuracy": float(y.mean())}


def auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan")


def boot_auc(y, s, s2=None, n=2000):
    """Bootstrap 95 % CI of AUROC(s); with s2, also the paired one-sided p-value of AUROC(s) <= AUROC(s2)."""
    rng = np.random.default_rng(SEED)
    y, s = np.asarray(y), np.asarray(s, float)
    s2 = None if s2 is None else np.asarray(s2, float)
    vals, diffs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        a = roc_auc_score(y[i], s[i])
        vals.append(a)
        if s2 is not None:
            diffs.append(a - roc_auc_score(y[i], s2[i]))
    out = {"auc": auc(y, s), "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]}
    if s2 is not None:
        out["p_vs"] = float(min(1.0, 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0))))
    return out


def ece(y, p, bins=10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins) if b < bins - 1 else (p >= b / bins)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="base3b_xc_auto")
    ap.add_argument("--fit", action="store_true", help="fit on the training databases and write configs/tuned_confidence.json")
    a = ap.parse_args()
    tune = load(a.system, "finch_tune")
    if a.fit:
        spec = fit(tune, FEATURES)
        spec["system"] = a.system
        MODEL_PATH.write_text(json.dumps(spec, indent=2))
        print(f"wrote {MODEL_PATH} (n={spec['n_fit']}, threshold={spec['threshold']:.3f})")
        return
    test = load(a.system, "finch")
    model = ConfidenceModel(json.loads(MODEL_PATH.read_text()))
    y = np.array([r["ex"] for r in test])
    p = np.array([model.predict(r["conf_features"]) for r in test])
    F = {k: np.array([np.nan if r["conf_features"].get(k) is None else r["conf_features"][k] for r in test]) for k in FEATURES}
    heur = ((F["exec_ok"] == 1) & (F["empty"] == 0)).astype(float)          # the usual execution check
    heur2 = heur + 0.5 * F["first_ok"]                                        # ... and "ran first time"
    no_rt = ConfidenceModel(fit(tune, [f for f in FEATURES if f != "rt_sim"]))
    p_no_rt = np.array([no_rt.predict(r["conf_features"]) for r in test])
    no_lp = ConfidenceModel(fit(tune, [f for f in FEATURES if f not in ("lp_mean", "lp_min")]))
    p_no_lp = np.array([no_lp.predict(r["conf_features"]) for r in test])
    lp = np.nan_to_num(F["lp_mean"], nan=float(np.nanmean(F["lp_mean"])))
    scores = {
        "ours": boot_auc(y, p),
        "exec_check": boot_auc(y, heur), "exec_first_try": boot_auc(y, heur2),
        "logprob_only": boot_auc(y, lp), "round_trip_only": boot_auc(y, F["rt_sim"]),
        "router_only": boot_auc(y, -F["router_ratio"]),
        "ours_without_round_trip": boot_auc(y, p_no_rt), "ours_without_logprob": boot_auc(y, p_no_lp),
    }
    tests = {"ours_vs_exec_check": boot_auc(y, p, heur)["p_vs"], "ours_vs_exec_first_try": boot_auc(y, p, heur2)["p_vs"],
             "ours_vs_logprob_only": boot_auc(y, p, lp)["p_vs"], "ours_vs_without_round_trip": boot_auc(y, p, p_no_rt)["p_vs"]}
    hi = p >= model.threshold
    sel = {"threshold": model.threshold, "accuracy_all": float(y.mean()), "share_high": float(hi.mean()),
           "accuracy_high": float(y[hi].mean()) if hi.any() else None,
           "accuracy_check": float(y[~hi].mean()) if (~hi).any() else None,
           "wrong_flagged": float((~hi & (y == 0)).sum() / max(1, (y == 0).sum())),
           "right_flagged": float((~hi & (y == 1)).sum() / max(1, (y == 1).sum()))}
    # heuristic flags (exec check fails) for comparison
    hflag = heur == 0
    sel["exec_check_wrong_flagged"] = float((hflag & (y == 0)).sum() / max(1, (y == 0).sum()))
    sel["exec_check_accuracy_passed"] = float(y[~hflag].mean()) if (~hflag).any() else None
    order = np.argsort(-p)
    cov = {f"top_{int(c * 100)}": float(y[order[: int(round(c * len(y)))]].mean()) for c in (0.25, 0.5, 0.75)}
    rt = {"right": float(np.mean(F["rt_sim"][y == 1])), "wrong": float(np.mean(F["rt_sim"][y == 0]))}
    by_level = {}
    for lv, name in ((0, "easy"), (1, "medium"), (2, "hard")):
        m = F["level"] == lv
        if m.any() and len(set(y[m])) > 1:
            by_level[name] = {"n": int(m.sum()), "auc": auc(y[m], p[m])}
    ex = {"high_and_right": [], "flagged_and_wrong": []}
    for i in np.argsort(-p):
        if y[i] == 1 and len(ex["high_and_right"]) < 3:
            ex["high_and_right"].append(i)
    for i in np.argsort(p):
        if y[i] == 0 and len(ex["flagged_and_wrong"]) < 3 and test[i]["pred_sql"]:
            ex["flagged_and_wrong"].append(i)
    examples = {k: [{"question": test[i]["question"], "sql": test[i]["pred_sql"], "explanation": test[i]["explanation"],
                     "confidence": round(float(p[i]), 3), "reasons": model.reasons(test[i]["conf_features"])} for i in v]
                for k, v in ex.items()}
    lat = [r["explain_s"] for r in test if r.get("explain_s") is not None]
    out = {"system": a.system, "n_test": len(test), "n_fit": len(tune), "fit_accuracy": float(np.mean([r["ex"] for r in tune])), "auroc": scores, "tests": tests, "selective": sel,
           "accuracy_by_coverage": cov, "round_trip_similarity": rt, "auroc_by_level": by_level,
           "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p), "explain_latency_mean_s": float(np.mean(lat)) if lat else None,
           "coef": dict(zip(model.features, [round(c, 3) for c in model.coef])), "examples": examples}
    write_json(ROOT / "results" / "confidence.json", out)
    L = [f"# Answer confidence for non-expert users (gap G-i): {a.system}", "",
         f"Fitted on {len(tune)} questions of FINCH's training databases; tested on {len(test)} questions of the 7 evaluation databases.", "",
         "| Signal | AUROC | 95 % CI |", "|---|---|---|"]
    names = {"ours": "**FinDAR confidence (all signals)**", "exec_check": "query runs and returns rows", "exec_first_try": "... and ran first time",
             "logprob_only": "token log-probability only", "round_trip_only": "round-trip explanation similarity only",
             "router_only": "router margin only", "ours_without_round_trip": "FinDAR confidence w/o round-trip similarity",
             "ours_without_logprob": "FinDAR confidence w/o log-probabilities"}
    for k, v in scores.items():
        L.append(f"| {names[k]} | {v['auc']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
    L += ["", "Paired bootstrap p-values (AUROC difference): " + ", ".join(f"{k} p = {v:.3g}" if v > 0 else f"{k} p < 0.001" for k, v in tests.items()), "",
          f"At the threshold chosen on the training databases ({sel['threshold']:.3f}): {100 * sel['share_high']:.1f} % of answers are marked "
          f"high confidence, and {100 * sel['accuracy_high']:.1f} % of those are right (all answers: {100 * sel['accuracy_all']:.1f} %); "
          f"{100 * sel['wrong_flagged']:.1f} % of the wrong answers are flagged 'please check' "
          f"(the execution check alone flags {100 * sel['exec_check_wrong_flagged']:.1f} %); "
          f"{100 * sel['right_flagged']:.1f} % of right answers are flagged too.", "",
          "Accuracy of the most confident answers: " + ", ".join(f"{k.replace('top_', 'top ')} % = {100 * v:.1f} %" for k, v in cov.items()), "",
          f"Round-trip similarity: right answers {rt['right']:.3f}, wrong answers {rt['wrong']:.3f}. "
          f"Brier {out['brier']:.3f}, ECE {out['ece']:.3f}. Explanation adds {out['explain_latency_mean_s'] or 0:.2f} s per question.", ""]
    write_json(ROOT / "results" / "confidence.json", out)
    (ROOT / "results" / "confidence.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

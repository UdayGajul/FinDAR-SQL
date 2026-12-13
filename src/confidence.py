"""Answer confidence for non-expert users (gap G-i): "is this answer likely right, or should you check it?"

No extra model and no gold answer: the score combines signals the pipeline already produces.
  first_ok      the first SQL ran without needing a repair (M5)
  repairs       number of repair rounds
  exec_ok       the final SQL ran
  empty         the answer is empty (or only NULL)
  level         complexity of the SQL (0 easy, 1 medium, 2 hard; src/sql/analysis.complexity)
  rt_sim        round-trip similarity: the explanation written from the SQL alone (src/explain.py) vs the
                question (bge-small cosine) -- low when the SQL answers a different question
  lp_mean       mean token log-probability of the first SQL generation (how sure the model was)
  lp_min        lowest token log-probability of that generation
  router_conf   M0 confidence of the chosen database
  router_ratio  runner-up database score / top score (close to 1 = another database fits as well)
  fallback      the runner-up database had to be tried
A logistic regression over these signals is fitted on FINCH's training databases only
(experiments/confidence_eval.py -> configs/tuned_confidence.json), never on the evaluation databases.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.utils import ROOT

FEATURES = ["first_ok", "repairs", "exec_ok", "empty", "level", "rt_sim", "lp_mean", "lp_min",
            "router_ratio", "fallback"]   # router_conf is left out: it depends on the size of the database pool
MODEL_PATH = ROOT / "configs" / "tuned_confidence.json"


def _empty(tr) -> bool:
    return (not tr.rows) or (len(tr.rows) == 1 and all(x is None for x in tr.rows[0]))


def round_trip_similarity(question: str, explanation: str) -> float:
    from src.retrieval.embed import embed_texts

    if not explanation:
        return 0.0
    v = embed_texts([question, explanation], query=False, use_cache=False)
    return float(v[0] @ v[1])


def base_features(tr, question: str) -> dict:
    from src.sql.analysis import complexity

    s0 = tr.steps[0] if tr.steps else {}
    lvl, _ = complexity(tr.sql) if tr.sql else ("hard", [])
    return {"first_ok": float(bool(s0.get("valid") and s0.get("exec_ok") and not s0.get("feedback"))),
            "repairs": float(max(0, tr.n_llm_calls - 1)),
            "exec_ok": float(bool(tr.ok)), "empty": float(bool(tr.ok and _empty(tr))),
            "level": float({"easy": 0, "medium": 1, "hard": 2}[lvl]),
            "rt_sim": round_trip_similarity(question, tr.explanation),
            "lp_mean": tr.first_logprob[0] if tr.first_logprob else None,
            "lp_min": tr.first_logprob[1] if tr.first_logprob else None,
            # routing signals: neutral until M0 fills them in (answer_auto); a database the user chose is certain
            "router_conf": 1.0, "router_ratio": 0.0, "fallback": 0.0}


def route_features(routes, chosen: str, tried: list[str], clarified: bool = False) -> dict:
    if clarified or not routes:
        return {"router_conf": 1.0, "router_ratio": 0.0, "fallback": 0.0}
    top = routes[0]
    conf = next((r.confidence for r in routes if r.db == chosen), top.confidence)
    ratio = routes[1].score / top.score if len(routes) > 1 and top.score > 0 else 0.0
    return {"router_conf": float(conf), "router_ratio": float(ratio), "fallback": float(len(tried) > 1)}


class ConfidenceModel:
    def __init__(self, spec: dict):
        self.spec = spec
        self.features = spec["features"]
        self.mean = np.array(spec["mean"])
        self.std = np.array(spec["std"])
        self.coef = np.array(spec["coef"])
        self.intercept = float(spec["intercept"])
        self.threshold = float(spec["threshold"])
        self.impute = spec.get("impute", {})
        self.cut = spec.get("reason_cuts", {})

    def vector(self, f: dict) -> np.ndarray:
        x = []
        for k in self.features:
            v = f.get(k)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                v = self.impute.get(k, 0.0)
            x.append(float(v))
        return np.array(x)

    def predict(self, f: dict) -> float:
        z = (self.vector(f) - self.mean) / self.std
        return float(1.0 / (1.0 + math.exp(-(self.intercept + float(z @ self.coef)))))

    def label(self, p: float) -> str:
        return "high" if p >= self.threshold else "check"

    def reasons(self, f: dict) -> list[str]:
        """Plain-English reasons, worst first, for a user who does not read SQL."""
        out = []
        if not f.get("exec_ok"):
            out.append("the query could not be run")
        elif f.get("empty"):
            out.append("the answer is empty")
        if f.get("router_ratio", 0) >= self.cut.get("router_ratio", 0.9):
            out.append("another database fits the question almost as well")
        if f.get("fallback"):
            out.append("the first database chosen gave no answer, so a second one was used")
        if not f.get("first_ok") and f.get("exec_ok"):
            out.append("the first attempt failed and the query had to be repaired")
        if f.get("rt_sim") is not None and f["rt_sim"] < self.cut.get("rt_sim", 0.0):
            out.append("the system's own description of the answer does not closely match your question")
        lp = f.get("lp_mean")
        if lp is not None and lp < self.cut.get("lp_mean", -1e9):
            out.append("the model was unsure while writing the query")
        if f.get("level", 0) >= 2:
            out.append("this is a complex question")
        return out


@lru_cache(maxsize=2)
def _load(path: str, mtime: float) -> ConfidenceModel | None:
    p = Path(path)
    return ConfidenceModel(json.loads(p.read_text())) if p.exists() else None


def get_model(path: Path = MODEL_PATH) -> ConfidenceModel | None:
    return _load(str(path), path.stat().st_mtime if path.exists() else 0.0)


def score_trace(tr) -> None:
    """Fill tr.confidence / confidence_level / confidence_reasons from tr.conf_features (no-op without a model)."""
    m = get_model()
    if m is None or not tr.conf_features:
        return
    p = m.predict(tr.conf_features)
    tr.confidence = round(p, 4)
    tr.confidence_level = m.label(p)
    tr.confidence_reasons = m.reasons(tr.conf_features)

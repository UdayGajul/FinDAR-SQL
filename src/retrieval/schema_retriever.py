"""Module M2 - Hybrid Schema Retriever and retrieval baselines.

methods:
  hybrid      (ours) BM25 + dense column/table docs -> RRF, + memory (M1) and value (M3)
              evidence lists, dynamic-k by score gap, FK-closure join completion.
  bm25        fixed-k BM25 over table documents (baseline)
  dense       fixed-k bge-small cosine over table documents (baseline)
  clustering  re-implementation of Bozdemir & Bilgin (L02): hierarchical clustering of
              table similarity scores, keep the highest-scoring cluster (dynamic k)
  threshold   L01-style independent per-table filtering with threshold tau (MRS-Agent
              scores each table independently with an LLM; we use the dense score as a
              cost-free proxy, tau tuned on dev)
  full        all tables (no retrieval)
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.embed import embed_query, embed_texts
from src.retrieval.memory import MemoryHit
from src.retrieval.values import ValueHit
from src.schema.catalog import Catalog

_ABBR = {"nm": "name", "dt": "date", "amt": "amount", "cd": "code", "bal": "balance", "acct": "account", "cust": "customer",
         "txn": "transaction", "prin": "principal", "rt": "rate", "flg": "flag", "mths": "months", "emp": "employee",
         "mgr": "manager", "sec": "security", "prem": "premium", "ins": "insurance", "disb": "disbursement", "coll": "collateral",
         "stmt": "statement", "pct": "percent", "avail": "available", "curr": "current", "od": "overdraft", "bene": "beneficiary",
         "si": "standing instruction", "app": "application", "req": "requested", "prod": "product", "dpd": "days past due",
         "npa": "non performing asset", "emi": "equated monthly instalment", "ltv": "loan to value", "nav": "net asset value",
         "aum": "assets under management", "intl": "international", "mcc": "merchant category", "sr": "service request",
         "kyc": "know your customer", "rm": "relationship manager", "ts": "timestamp", "idx": "index", "cr": "crore"}


def _expand_ident(name: str) -> str:
    parts = name.lower().split("_")
    return " ".join(parts + [_ABBR[p] for p in parts if p in _ABBR])


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass
class RetrievalResult:
    tables: list[str]
    scores: dict[str, float]                 # fused score of every candidate table
    ranking: list[str]                       # full ranking (before cut)
    added_by_fk: list[str] = field(default_factory=list)
    method: str = "hybrid"
    evidence: dict[str, list[str]] = field(default_factory=dict)


class SchemaRetriever:
    def __init__(self, cat: Catalog, cfg: dict):
        self.cat = cat
        self.cfg = cfg
        self.tnames = list(cat.tables)
        # table documents
        self.tdocs = []
        for t in cat.tables.values():
            cols = "; ".join(f"{_expand_ident(c.name)} ({c.desc})" for c in t.columns)
            self.tdocs.append(f"table {_expand_ident(t.name)}: {t.desc}. columns: {cols}")
        # column documents
        self.cdocs, self.cowner = [], []
        for t in cat.tables.values():
            for c in t.columns:
                vals = (" values: " + ", ".join(c.samples[:8])) if c.categorical else ""
                self.cdocs.append(f"{_expand_ident(t.name)} {_expand_ident(c.name)}: {c.desc}.{vals}")
                self.cowner.append(t.name)
        self.bm25_t = BM25Okapi([tokenize(d) for d in self.tdocs])
        self.bm25_c = BM25Okapi([tokenize(d) for d in self.cdocs])
        self.E_t = embed_texts(self.tdocs)
        self.E_c = embed_texts(self.cdocs)
        self.nb = cat.neighbors()

    # -------------------------------------------------------------- scores
    def _table_scores(self, question: str, qv: np.ndarray | None = None):
        qt = tokenize(question)
        bt = np.asarray(self.bm25_t.get_scores(qt))
        bc = np.asarray(self.bm25_c.get_scores(qt))
        if qv is None:
            qv = embed_query(question)
        dt = self.E_t @ qv
        dc = self.E_c @ qv
        bm = {}
        de = {}
        for i, tn in enumerate(self.tnames):
            bm[tn] = bt[i]
            de[tn] = dt[i]
        for i, tn in enumerate(self.cowner):
            bm[tn] = max(bm[tn], bc[i])
            de[tn] = max(de[tn], 0.5 * (dc[i] + de[tn]) if dc[i] > de[tn] else de[tn])
        return bm, de

    @staticmethod
    def _rank(d: dict[str, float]) -> list[str]:
        return [k for k, _ in sorted(d.items(), key=lambda kv: -kv[1])]

    # ------------------------------------------------------------- methods
    def retrieve(self, question: str, method: str | None = None, mem_hits: list[MemoryHit] | None = None,
                 val_hits: list[ValueHit] | None = None) -> RetrievalResult:
        rc = self.cfg["retrieval"]
        method = method or rc["method"]
        if method == "full":
            return RetrievalResult(list(self.tnames), {t: 1.0 for t in self.tnames}, list(self.tnames), method="full")
        bm, de = self._table_scores(question)
        k = rc["fixed_k"]
        if method == "bm25":
            r = self._rank(bm)
            return RetrievalResult(r[:k], bm, r, method=method)
        if method == "dense":
            r = self._rank(de)
            return RetrievalResult(r[:k], {t: float(v) for t, v in de.items()}, r, method=method)
        if method == "clustering":
            return self._clustering(de)
        if method == "threshold":
            tau = rc.get("threshold_tau", 0.70)
            r = self._rank(de)
            keep = [t for t in r if de[t] >= tau] or r[:1]
            return RetrievalResult(keep, {t: float(v) for t, v in de.items()}, r, method=method)
        return self._hybrid(question, bm, de, mem_hits or [], val_hits or [])

    def _hybrid(self, question, bm, de, mem_hits, val_hits) -> RetrievalResult:
        rc = self.cfg["retrieval"]
        K = rc["rrf_k"]
        lists = [self._rank(bm), self._rank(de)]
        weights = [1.0, 1.0]
        ev: dict[str, list[str]] = {}
        soft_w = rc.get("auto_memory_weight", 0.5)
        if rc.get("use_memory_expansion", True) and mem_hits:
            for soft, w in ((False, 1.0), (True, soft_w)):  # hand-written entries vs automatically built ones
                mem_tabs = list(dict.fromkeys(t for h in mem_hits if h.soft == soft for t in h.tables if t in self.cat.tables))
                if mem_tabs and w > 0:
                    lists.append(mem_tabs)
                    weights.append(w)
            for h in mem_hits:
                for t in h.tables:
                    ev.setdefault(t, []).append(f"memory:{h.id}")
        if val_hits:
            vt = list(dict.fromkeys(h.table for h in val_hits))
            lists.append(vt)
            weights.append(0.5)
            for h in val_hits:
                ev.setdefault(h.table, []).append(f"value:{h.column}={h.value}")
        fused: dict[str, float] = {t: 0.0 for t in self.tnames}
        for w, lst in zip(weights, lists):
            for rank, t in enumerate(lst):
                fused[t] += w / (K + rank + 1)
        ranking = self._rank(fused)
        # dynamic-k: cut at the first large relative drop
        sel = [ranking[0]]
        for prev, cur in zip(ranking, ranking[1:]):
            if len(sel) >= rc["max_tables"]:
                break
            if len(sel) >= rc["min_tables"] and fused[cur] < rc["gap_ratio"] * fused[prev]:
                break
            sel.append(cur)
        # memory-named tables are always kept (they come from explicit domain knowledge)
        for h in mem_hits:
            if h.soft and not rc.get("auto_memory_force", False):
                continue  # automatically built knowledge is evidence, not a guarantee
            for t in h.tables:
                if t in self.cat.tables and t not in sel and len(sel) < rc["max_tables"] + 2:
                    sel.append(t)
        added = []
        if rc.get("fk_closure", True):
            added = self._fk_closure(sel)
            sel += added
        return RetrievalResult(sel, fused, ranking, added, "hybrid", ev)

    def _fk_closure(self, sel: list[str]) -> list[str]:
        """Connect selected tables through shortest FK paths (bridge tables), max 2 hops each."""
        chosen = set(sel)
        added: list[str] = []
        anchor = sel[0]
        for t in sel[1:]:
            if self._connected(anchor, t, chosen):
                continue
            path = self._shortest_path(t, chosen - {t}, max_len=3)
            if path:
                for p in path[1:-1]:
                    if p not in chosen:
                        chosen.add(p)
                        added.append(p)
        return added

    def _connected(self, a: str, b: str, allowed: set[str]) -> bool:
        seen, dq = {a}, deque([a])
        while dq:
            x = dq.popleft()
            if x == b:
                return True
            for y in self.nb[x]:
                if y in allowed and y not in seen:
                    seen.add(y)
                    dq.append(y)
        return False

    def _shortest_path(self, src: str, targets: set[str], max_len: int) -> list[str] | None:
        dq = deque([[src]])
        seen = {src}
        while dq:
            path = dq.popleft()
            if len(path) > max_len + 1:
                return None
            for y in self.nb[path[-1]]:
                if y in seen:
                    continue
                np_ = path + [y]
                if y in targets:
                    return np_
                seen.add(y)
                dq.append(np_)
        return None

    def _clustering(self, de: dict[str, float]) -> RetrievalResult:
        """L02 re-implementation: agglomerative clustering on similarity scores; keep top cluster."""
        from scipy.cluster.hierarchy import fcluster, linkage

        r = self._rank(de)
        s = np.array([de[t] for t in r], dtype=float)
        top = min(15, len(s))
        x = s[:top].reshape(-1, 1)
        Z = linkage(x, method="average")
        gaps = np.abs(np.diff(s[:top]))
        t_ = max(1e-6, 1.5 * float(np.median(gaps)))
        lab = fcluster(Z, t=t_, criterion="distance")
        best = lab[0]
        keep = [r[i] for i in range(top) if lab[i] == best]
        return RetrievalResult(keep, {t: float(v) for t, v in de.items()}, r, method="clustering")

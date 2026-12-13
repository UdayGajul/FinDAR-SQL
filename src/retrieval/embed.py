"""Small sentence-embedding model (bge-small-en-v1.5, 33M params) with an on-disk cache."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from functools import lru_cache

import numpy as np

from src.utils import ROOT, load_config, resolve

_MODEL = None
_LOCK = threading.Lock()
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _model():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(4)
            cfg = load_config()
            cache = resolve(cfg["retrieval"]["embedding_cache"])
            cache.mkdir(parents=True, exist_ok=True)
            _MODEL = SentenceTransformer(str(resolve(cfg["retrieval"]["embedding_model"])), device="cpu")
    return _MODEL


def _cache_path(texts: list[str], tag: str) -> Path:
    h = hashlib.sha256(("\x1f".join(texts) + tag).encode("utf-8")).hexdigest()[:24]
    d = ROOT / "models" / "embeddings" / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{tag}_{h}.npy"


def embed_texts(texts: list[str], query: bool = False, use_cache: bool = True) -> np.ndarray:
    """L2-normalised embeddings. Corpus-level calls are cached to disk (keyed by content hash)."""
    tag = "q" if query else "d"
    p = _cache_path(texts, tag)
    if use_cache and p.exists():
        return np.load(p)
    inp = [QUERY_PREFIX + t for t in texts] if query else texts
    v = _model().encode(inp, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    v = v.astype(np.float32)
    if use_cache:
        np.save(p, v)
    return v


@lru_cache(maxsize=4096)
def _embed_query_cached(text: str) -> np.ndarray:
    v = embed_texts([text], query=True, use_cache=False)[0]
    v.setflags(write=False)
    return v


def embed_query(text: str) -> np.ndarray:
    """In-memory LRU cache: repeated questions (grid search, demo re-runs) are embedded once."""
    return _embed_query_cached(text)

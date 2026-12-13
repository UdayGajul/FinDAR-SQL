"""Shared helpers: project root, config loading, logging, seeding, JSONL I/O."""
from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        (ROOT / "logs").mkdir(exist_ok=True)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        fh = logging.FileHandler(ROOT / "logs" / "findar.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(sh)
        root.addHandler(fh)
        for noisy in ("httpx", "urllib3", "sentence_transformers", "filelock", "huggingface_hub"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _CONFIGURED = True
    return logging.getLogger(name)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    p = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # env overrides, e.g. FINDAR_BACKEND=hosted
    if os.environ.get("FINDAR_BACKEND"):
        cfg["llm"]["backend"] = os.environ["FINDAR_BACKEND"]
    return cfg


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def read_jsonl(path: str | Path) -> list[dict]:
    with open(resolve(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_tuned_config(path: str | Path | None = None) -> dict:
    """config.yaml + the dev-tuned retrieval parameters (configs/tuned_retrieval.json) if present."""
    cfg = load_config(path) if path else load_config()
    p = ROOT / "configs" / "tuned_retrieval.json"
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            cfg["retrieval"][k] = v
    p = ROOT / "configs" / "tuned_routing.json"   # M0 router weights (experiments/route_eval.py)
    if p.exists():
        cfg.setdefault("routing", {}).update(json.loads(p.read_text()))
    return cfg

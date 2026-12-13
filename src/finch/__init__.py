"""FINCH benchmark support (Singh, Sarmah & Pasquali, Domyn 2025; HF dataset domyn/FINCH, CC-BY-NC-4.0).

FINCH consolidates the finance-related databases of Spider, BIRD, BULL and BookSQL
(33 SQLite DBs, 75,725 NL-SQL pairs, easy/medium/hard labels). FinDAR-SQL uses it as
the real-world benchmark: train on the train-partition databases, evaluate on the
dev/test-partition databases, which never appear in training (cross-database).
"""
from __future__ import annotations

from pathlib import Path

from src.utils import ROOT

FINCH_DIR = ROOT / "data" / "finch"
DB_DIR = FINCH_DIR / "db"
SPLIT_DIR = FINCH_DIR / "splits"


def db_path(db_id: str) -> Path:
    return DB_DIR / f"{db_id.lower()}.sqlite"

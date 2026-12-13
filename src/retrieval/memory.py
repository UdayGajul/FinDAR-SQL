"""Module M1 - Finance Knowledge Memory (glossary + business rules), zero LLM calls."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from src.utils import resolve


@dataclass
class MemoryHit:
    id: str
    matched: str
    tables: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rule: str | None = None
    scope: list[str] = field(default_factory=list)   # scoped entry: its rule is used only if one of these tables is retrieved
    soft: bool = False   # automatically built entry: soft evidence for retrieval, never forces its table in
    overrides: list[str] = field(default_factory=list)   # ids of rules this entry's rule replaces when both apply


class KnowledgeMemory:
    def __init__(self, path: str | None, include_insurance: bool = False, db: str | None = None,
                 entries: list[dict] | None = None):
        if entries is None:
            with open(resolve(path), encoding="utf-8") as f:
                data = yaml.safe_load(f)
            entries = data["entries"]
            self.version = data.get("version")
        else:
            self.version = "auto"
        self.entries = []
        for e in entries:
            if e.get("domain") == "insurance" and not include_insurance:
                continue
            if e.get("db") and e["db"] != db:  # FINCH: database-specific entries
                continue
            pats = [re.compile(p, re.I) for p in e["patterns"]]
            self.entries.append((e, pats))

    def lookup(self, question: str) -> list[MemoryHit]:
        hits = []
        for e, pats in self.entries:
            for p in pats:
                m = p.search(question)
                if m:
                    cols = list(e.get("columns", []))
                    tabs = list(dict.fromkeys(list(e.get("tables", [])) + [c.split(".")[0] for c in cols]))
                    if e.get("scoped"):  # a format rule: never pulls its table into the prompt
                        hits.append(MemoryHit(e["id"], m.group(0), [], [], e.get("rule"), tabs,
                                              overrides=list(e.get("overrides", []))))
                    else:
                        hits.append(MemoryHit(e["id"], m.group(0), tabs, cols, e.get("rule"), soft=e.get("source") == "auto",
                                              overrides=list(e.get("overrides", []))))
                    break
        return hits


@lru_cache(maxsize=48)
def get_memory(path: str, include_insurance: bool, db: str | None = None) -> KnowledgeMemory:
    return KnowledgeMemory(path, include_insurance, db)


@lru_cache(maxsize=48)
def get_auto_memory(db_path: str, fp: str) -> KnowledgeMemory:
    """The automatically built memory (src/retrieval/auto_memory.py). ``fp`` is the database fingerprint, so a
    changed database gets a freshly built memory."""
    from src.retrieval.auto_memory import auto_entries

    from pathlib import Path

    return KnowledgeMemory(None, db=Path(db_path).stem, entries=auto_entries(db_path))

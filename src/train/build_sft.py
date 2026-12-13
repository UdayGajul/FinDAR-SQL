"""Build supervised fine-tuning files (chat format) for Colab.

Variants (one JSONL each, same questions/targets, different schema context):
  retrieval : prompt = retriever output (M2, incl. distractors) U missing gold tables,
              + memory rules (M1) + value hints (M3), each hint block dropped with p=0.15
              -> "retrieval-aware fine-tuning" (our method, used for the demo model)
  gold      : prompt = gold tables only (clean, oracle schema) -> ablation
Records: {"id","messages":[system,user,assistant],"variant","n_tables","source"}
Also packs data/colab_bundle.zip.
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile

from src.pipeline import FinDARPipeline, apply_overrides
from src.prompting import messages
from src.schema.catalog import render_schema
from src.utils import ROOT, get_logger, load_config, read_jsonl, resolve, write_json, write_jsonl

log = get_logger("build_sft")


def tuned_cfg() -> dict:
    cfg = load_config()
    p = ROOT / "configs" / "tuned_retrieval.json"
    if p.exists():
        t = json.loads(p.read_text())
        cfg = apply_overrides(cfg, {f"retrieval.{k}": v for k, v in t.items()})
    return cfg


def build(items: list[dict], pipe: FinDARPipeline, variant: str, rng: random.Random) -> list[dict]:
    out = []
    for it in items:
        q = it["question"]
        if variant == "gold":
            tables = list(it["gold_tables"])
            rng.shuffle(tables)
            ctx = pipe.build_context(q, tables_override=tables)
        else:
            ctx = pipe.build_context(q)
            missing = [t for t in it["gold_tables"] if t not in ctx["tables"]]
            if missing:
                tables = list(ctx["tables"])
                for t in missing:
                    tables.insert(rng.randint(0, len(tables)), t)
                ctx = pipe.build_context(q, tables_override=tables)
                # keep memory/value evidence computed by the normal path
        rules = ctx["rules"] if rng.random() > 0.15 else []
        vals = ctx["values"] if rng.random() > 0.15 else []
        msgs = messages(q, ctx["schema"], rules, vals, system=pipe.system) + [{"role": "assistant", "content": it["sql"]}]
        out.append({"id": it["id"], "variant": variant, "messages": msgs, "n_tables": len(ctx["tables"]),
                    "source": it.get("source", "finbank-template")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    pipe = FinDARPipeline(tuned_cfg())
    train = read_jsonl("data/splits/train.jsonl")
    dev = read_jsonl("data/splits/dev.jsonl")
    sft_dir = ROOT / "data" / "sft"
    stats = {}
    for variant in ("retrieval", "gold"):
        tr = build(train, pipe, variant, random.Random(a.seed))
        dv = build(dev, pipe, variant, random.Random(a.seed + 1))
        write_jsonl(sft_dir / f"train_{variant}.jsonl", tr)
        write_jsonl(sft_dir / f"dev_{variant}.jsonl", dv)
        chars = [sum(len(m["content"]) for m in r["messages"]) for r in tr]
        stats[variant] = {"train": len(tr), "dev": len(dv), "mean_chars": sum(chars) / len(chars), "max_chars": max(chars),
                          "mean_tables": sum(r["n_tables"] for r in tr) / len(tr)}
        log.info("%s: %s", variant, stats[variant])
    write_json(sft_dir / "sft_stats.json", stats)
    # Colab bundle: SFT files + training code + config (no test data at all)
    bundle = ROOT / "data" / "colab_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(sft_dir.glob("*.jsonl")) + [sft_dir / "sft_stats.json"]:
            z.write(p, f"data/sft/{p.name}")
        for rel in ("src/train/train.py", "src/train/__init__.py", "configs/train_colab.yaml"):
            z.write(resolve(rel), rel)
    log.info("wrote %s (%.1f MB)", bundle, bundle.stat().st_size / 1e6)


if __name__ == "__main__":
    main()

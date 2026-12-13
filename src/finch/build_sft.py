"""Build the FINCH fine-tuning set (Phase D) and its Colab bundle.

  python -m src.finch.build_sft

Training mix (all retrieval-aware prompts, exactly as at inference time, src/train/build_sft.py):
  * FINCH train sample   data/finch/splits/train.jsonl   (24 train-partition databases)
  * FinBank replay       800 of data/splits/train.jsonl  (keeps the FinBank demo working;
                         FinBank test/unseen are never used)
Dev (eval loss / early stopping): data/finch/splits/tune.jsonl + 80 FinBank dev items.
No FINCH dev/test (evaluation) database appears anywhere in this file set.

Outputs: data/finch/sft/{train,dev}_retrieval.jsonl, sft_stats.json and
data/finch/colab_bundle_finch.zip (SFT files + train.py + configs/train_colab_finch.yaml).
"""
from __future__ import annotations

import random
import zipfile
from collections import Counter

from src.finch import FINCH_DIR, db_path
from src.finch.download import EVAL_DBS
from src.pipeline import FinDARPipeline, apply_overrides
from src.train.build_sft import build, tuned_cfg
from src.utils import get_logger, read_jsonl, resolve, write_json, write_jsonl

log = get_logger("finch.build_sft")
SEED = 42
# The FINCH-tuned model of 2026-12-04 was trained with 800 + 80 FinBank replay items. FinBank (synthetic) is now
# archived in archive_finbank/ and no longer used: a rebuild is FINCH-only unless these are set > 0 again.
FINBANK_TRAIN, FINBANK_DEV = 0, 0
FINBANK_SPLITS = "archive_finbank/data/splits"


def build_mixed(items: list[dict], cfg: dict, rng: random.Random) -> list[dict]:
    by_db: dict[str, list[dict]] = {}
    for it in items:
        by_db.setdefault(it.get("db_id") or "finbank", []).append(it)
    out = []
    for db, xs in sorted(by_db.items()):
        dcfg = cfg if db == "finbank" else apply_overrides(cfg, {"database": str(db_path(db))})
        pipe = FinDARPipeline(dcfg)
        recs = build(xs, pipe, "retrieval", rng)
        for r, it in zip(recs, xs):
            r["db_id"], r["difficulty"] = db, it.get("difficulty")
            r["source"] = it.get("source", "finbank-template")
        out += recs
        log.info("%-30s %5d examples", db, len(recs))
    rng.shuffle(out)
    return out


def token_lengths(recs: list[dict]) -> list[int]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(resolve("models/base/qwen2.5-coder-tokenizer")))
        return [len(tok.apply_chat_template(r["messages"], tokenize=True)) for r in recs]
    except Exception as e:  # noqa: BLE001 - stats only
        log.warning("tokenizer unavailable (%s); using chars/3.5", e)
        return [int(sum(len(m["content"]) for m in r["messages"]) / 3.5) for r in recs]


def main() -> None:
    rng = random.Random(SEED)
    cfg = tuned_cfg()
    ftr = read_jsonl(FINCH_DIR / "splits" / "train.jsonl")
    fdv = read_jsonl(FINCH_DIR / "splits" / "tune.jsonl")
    bad = {r["db_id"] for r in ftr + fdv} & {d.lower() for d in EVAL_DBS}
    assert not bad, f"evaluation databases in training data: {bad}"
    fb_tr = read_jsonl(f"{FINBANK_SPLITS}/train.jsonl") if FINBANK_TRAIN else []
    fb_dv = read_jsonl(f"{FINBANK_SPLITS}/dev.jsonl") if FINBANK_DEV else []
    rng.shuffle(fb_tr)
    rng.shuffle(fb_dv)
    train = build_mixed(ftr + fb_tr[:FINBANK_TRAIN], cfg, random.Random(SEED))
    dev = build_mixed(fdv + fb_dv[:FINBANK_DEV], cfg, random.Random(SEED + 1))
    sft = FINCH_DIR / "sft"
    write_jsonl(sft / "train_retrieval.jsonl", train)
    write_jsonl(sft / "dev_retrieval.jsonl", dev)
    lt = token_lengths(train)
    stats = {"train": len(train), "dev": len(dev), "by_db": dict(Counter(r["db_id"] for r in train)),
             "by_difficulty": dict(Counter(r["difficulty"] for r in train)),
             "tokens_mean": sum(lt) / len(lt), "tokens_max": max(lt), "over_2048": sum(x > 2048 for x in lt),
             "mean_tables": sum(r["n_tables"] for r in train) / len(train)}
    write_json(sft / "sft_stats.json", stats)
    log.info("stats: %s", {k: v for k, v in stats.items() if k != "by_db"})
    bundle = FINCH_DIR / "colab_bundle_finch.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(sft.glob("*")):
            z.write(p, f"data/sft/{p.name}")
        for rel in ("src/train/train.py", "src/train/__init__.py", "configs/train_colab_finch.yaml"):
            z.write(resolve(rel), rel)
    log.info("wrote %s (%.1f MB)", bundle, bundle.stat().st_size / 1e6)


if __name__ == "__main__":
    main()

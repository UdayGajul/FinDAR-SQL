"""Download the public base models used by FinDAR-SQL into models/ (idempotent).

  python -m src.download_models            # 1.5B GGUF + embeddings + tokenizer (~1.3 GB)
  python -m src.download_models --with-3b  # + 3B GGUF baseline (~2.1 GB)

The fine-tuned GGUF is NOT downloaded here: it is produced by notebooks/train_colab.ipynb
and copied by you into models/finetuned/.
"""
from __future__ import annotations

import argparse
import shutil

from huggingface_hub import hf_hub_download, snapshot_download

from src.utils import ROOT

GGUF = {
    "1.5b": ("Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
    "3b": ("Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "qwen2.5-coder-3b-instruct-q4_k_m.gguf"),
}


def get_gguf(key: str) -> None:
    repo, fn = GGUF[key]
    dst = ROOT / "models" / "base" / fn
    if dst.exists():
        print("ok  ", dst)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(repo, fn)
    shutil.copy2(p, dst)
    print("got ", dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-3b", action="store_true")
    a = ap.parse_args()
    get_gguf("1.5b")
    if a.with_3b:
        get_gguf("3b")
    emb = ROOT / "models" / "embeddings" / "bge-small-en-v1.5"
    if not (emb / "model.safetensors").exists():
        snapshot_download("BAAI/bge-small-en-v1.5", local_dir=str(emb),
                          allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*"])
    print("ok  ", emb)
    tok = ROOT / "models" / "base" / "qwen2.5-coder-tokenizer"
    if not (tok / "tokenizer.json").exists():
        snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct", local_dir=str(tok),
                          allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"])
    print("ok  ", tok)


if __name__ == "__main__":
    main()

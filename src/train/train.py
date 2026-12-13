"""QLoRA fine-tuning of Qwen2.5-Coder for FinDAR-SQL (module M4). Runs on Colab T4.

  python src/train/train.py --config configs/train_colab.yaml                 # full run (Colab)
  python src/train/train.py --config configs/train_colab.yaml --variant gold  # ablation
  python src/train/train.py --smoke                                           # local CPU smoke test
  python src/train/train.py --config ... --export-only                        # merge + GGUF from best adapter

Features: 4-bit NF4 + fp16 compute (T4: no bf16 / no FA2), LoRA on all linear layers,
completion-only loss (prompt tokens masked), gradient checkpointing, gradient accumulation,
dev eval + early stopping, checkpoints every N steps to Google Drive, automatic resume,
fixed seeds, CSV loss log + PNG plot, adapter save, merge, GGUF Q4_K_M export.
Self-contained: depends only on torch/transformers/peft/bitsandbytes/yaml.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

# reduce CUDA fragmentation (must be set before torch initialises CUDA)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ----------------------------------------------------------------- data
def encode(rec: dict, tok, max_len: int):
    msgs = rec["messages"]
    prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
    full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids, full_ids = prompt_ids["input_ids"], full_ids["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template prefix mismatch")
    if len(full_ids) > max_len:
        return None
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


# ------------------------------------------------------------- callbacks
def make_csv_logger(path: Path):
    from transformers import TrainerCallback

    class CSVLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if not logs:
                return
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm", "time"])
                w.writerow([state.global_step, round(state.epoch or 0, 4), logs.get("loss", ""), logs.get("eval_loss", ""),
                            logs.get("learning_rate", ""), logs.get("grad_norm", ""), round(time.time(), 1)])

    return CSVLogger()


def plot_losses(csv_path: Path, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr, ev = [], []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["loss"]:
                tr.append((int(r["step"]), float(r["loss"])))
            if r["eval_loss"]:
                ev.append((int(r["step"]), float(r["eval_loss"])))
    plt.figure(figsize=(5, 3.2), dpi=300)
    if tr:
        plt.plot(*zip(*tr), label="train loss", lw=1.2)
    if ev:
        plt.plot(*zip(*ev), "o-", label="dev loss", lw=1.2, ms=3)
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy (completion tokens)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png)
    plt.close()


# ----------------------------------------------------------------- model
def load_model_and_tok(cfg: dict, smoke: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tok_dir = PROJECT / "models" / "base" / "qwen2.5-coder-tokenizer"
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
        conf = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True)
        model = Qwen2ForCausalLM(conf)
        return model, tok
    from transformers import BitsAndBytesConfig

    q = cfg["quantization"]
    bnb = BitsAndBytesConfig(load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                             bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
                             bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]))
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], quantization_config=bnb, torch_dtype=torch.float16,
                                                 device_map={"": 0}, attn_implementation="sdpa")
    return model, tok


def train(cfg: dict, data_dir: Path, out_dir: Path, smoke: bool) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    set_seed(cfg["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tok = load_model_and_tok(cfg, smoke)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tc = cfg["train"]
    v = cfg["variant"]
    tr_raw = read_jsonl(data_dir / f"train_{v}.jsonl")
    dv_raw = read_jsonl(data_dir / f"dev_{v}.jsonl")
    if smoke:
        tr_raw, dv_raw = tr_raw[:24], dv_raw[:8]
    rng = random.Random(cfg["seed"])
    dv_raw = rng.sample(dv_raw, min(len(dv_raw), tc["dev_eval_samples"]))
    tr = [e for e in (encode(r, tok, cfg["max_seq_len"]) for r in tr_raw) if e]
    dv = [e for e in (encode(r, tok, cfg["max_seq_len"]) for r in dv_raw) if e]
    info = {"train_examples": len(tr), "train_dropped_too_long": len(tr_raw) - len(tr), "dev_examples": len(dv),
            "mean_tokens": sum(len(e["input_ids"]) for e in tr) / max(1, len(tr)),
            "max_tokens": max(len(e["input_ids"]) for e in tr), "variant": v, "base_model": cfg["base_model"]}
    print(json.dumps(info, indent=1))
    (out_dir / "data_info.json").write_text(json.dumps(info, indent=1))
    if not smoke:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tc["gradient_checkpointing"])
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    cuda = torch.cuda.is_available() and not smoke
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"), num_train_epochs=tc["epochs"] if not smoke else 1,
        max_steps=-1 if not smoke else 6,
        per_device_train_batch_size=tc["per_device_batch_size"] if not smoke else 2,
        per_device_eval_batch_size=tc["per_device_batch_size"] if not smoke else 2,
        gradient_accumulation_steps=tc["grad_accum"] if not smoke else 2,
        learning_rate=tc["learning_rate"], lr_scheduler_type=tc["lr_scheduler"], warmup_ratio=tc["warmup_ratio"],
        weight_decay=tc["weight_decay"], max_grad_norm=tc["max_grad_norm"],
        optim=tc["optim"] if cuda else "adamw_torch", fp16=tc["fp16"] and cuda, bf16=False,
        gradient_checkpointing=tc["gradient_checkpointing"] and cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cuda else None,
        eval_strategy="steps", eval_steps=tc["eval_steps"] if not smoke else 2,
        save_strategy="steps", save_steps=tc["save_steps"] if not smoke else 2, save_total_limit=tc["save_total_limit"],
        logging_steps=tc["logging_steps"] if not smoke else 1, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, report_to="none", seed=cfg["seed"],
        data_seed=cfg["seed"], dataloader_num_workers=0, remove_unused_columns=False, group_by_length=True,
        use_cpu=not cuda,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=dv, data_collator=Collator(tok.pad_token_id),
                      callbacks=[EarlyStoppingCallback(tc["early_stopping_patience"]), make_csv_logger(out_dir / "train_log.csv")])
    ckdir = out_dir / "checkpoints"
    resume = any(ckdir.glob("checkpoint-*")) if ckdir.exists() else False
    print(f"resume_from_checkpoint={resume}")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)
    dur = time.time() - t0
    adapter = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter))
    tok.save_pretrained(str(adapter))
    hist = trainer.state.log_history
    (out_dir / "log_history.json").write_text(json.dumps(hist, indent=1))
    summary = {"train_seconds_this_session": dur, "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_eval_loss": trainer.state.best_metric, "global_step": trainer.state.global_step, **info}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    plot_losses(out_dir / "train_log.csv", out_dir / "loss_curve.png")
    print(json.dumps(summary, indent=1, default=str))
    return adapter


# ------------------------------------------------------- merge + export
def scratch_dir(out_dir: Path, smoke: bool) -> Path:
    """Large temporary files (fp16 merged model, f16 GGUF, ~3 GB each) go to Colab's local disk,
    not to Google Drive: files deleted through the Drive mount land in Drive's trash and still
    count against the (free 15 GB) quota. Only the final Q4_K_M GGUF is written to Drive."""
    if not smoke and Path("/content").exists():
        d = Path("/content/findar_tmp") / out_dir.name
    else:
        d = out_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def merge(cfg: dict, adapter: Path, out_dir: Path, smoke: bool) -> Path:
    import torch
    from peft import PeftModel

    merged = scratch_dir(out_dir, smoke) / "merged"
    if smoke:
        from transformers import AutoTokenizer

        model, tok = load_model_and_tok(cfg, True)
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["base_model"])
        base = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.float16, device_map={"": 0})
        model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    tok.save_pretrained(str(merged))
    print(f"merged model -> {merged}")
    return merged


def export_gguf(cfg: dict, merged: Path, out_dir: Path) -> Path:
    """HF -> GGUF (f16) -> Q4_K_M with llama.cpp (cloned and built once in /content)."""
    lcpp = Path("/content/llama.cpp")
    if not lcpp.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(lcpp)], check=True)
        # NOT llama.cpp's requirements file: it pins a CPU-only torch, which would replace Colab's CUDA torch
        # and break any later GPU training (e.g. the gold ablation). The converter imports its bundled gguf-py;
        # it only needs these small extras on top of the packages installed by the notebook.
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf", "mistral-common"], check=False)
        subprocess.run(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], cwd=lcpp, check=True)
        subprocess.run(["cmake", "--build", "build", "--target", "llama-quantize", "-j", "4"], cwd=lcpp, check=True)
    f16 = scratch_dir(out_dir, False) / "model-f16.gguf"
    subprocess.run([sys.executable, str(lcpp / "convert_hf_to_gguf.py"), str(merged), "--outfile", str(f16), "--outtype", "f16"], check=True)
    gname = cfg["export"]["gguf_name"]
    if cfg["variant"] != "retrieval":  # e.g. findar-qwen2.5-coder-1.5b-gold-q4_k_m.gguf
        gname = gname.replace("-q4_k_m", f"-{cfg['variant']}-q4_k_m")
    q = out_dir / gname
    qbin = next(p for p in (lcpp / "build" / "bin").glob("llama-quantize*"))
    subprocess.run([str(qbin), str(f16), str(q), cfg["export"]["quant"]], check=True)
    f16.unlink(missing_ok=True)
    print(f"GGUF -> {q} ({q.stat().st_size / 1e9:.2f} GB)")
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT / "configs" / "train_colab.yaml"))
    ap.add_argument("--variant", default=None)
    ap.add_argument("--data-dir", default=str(PROJECT / "data" / "sft"))
    ap.add_argument("--out", default=None, help="override output dir (default <drive_dir>/runs/<run_name>[-variant])")
    ap.add_argument("--smoke", action="store_true", help="tiny random Qwen2 on CPU, 6 steps (local check)")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--keep-merged", action="store_true", help="keep the fp16 merged HF model (~3 GB) after GGUF export")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.variant:
        cfg["variant"] = a.variant
    name = cfg["run_name"] + ("" if cfg["variant"] == "retrieval" else f"-{cfg['variant']}")
    if a.smoke:
        out = Path(a.out) if a.out else PROJECT / "results" / "smoke_train"
    else:
        out = Path(a.out) if a.out else Path(cfg["drive_dir"]) / "runs" / name
    data_dir = Path(a.data_dir)
    if a.export_only:
        adapter = out / "adapter"
    else:
        adapter = train(cfg, data_dir, out, a.smoke)
    if a.no_export and not a.smoke:  # training only; merge + GGUF happen in the --export-only call
        print("DONE (adapter only)", out)
        return
    merged = merge(cfg, adapter, out, a.smoke)
    if not a.smoke and not a.no_export:
        export_gguf(cfg, merged, out)
        if not a.keep_merged:
            shutil.rmtree(merged, ignore_errors=True)
    if a.smoke:
        shutil.rmtree(merged, ignore_errors=True)
    print("DONE", out)


if __name__ == "__main__":
    main()

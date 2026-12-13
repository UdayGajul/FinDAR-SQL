"""Generate notebooks/train_colab_finch.ipynb (Phase D: FINCH fine-tuning on a Colab T4).

  python -m src.finch.make_notebook
"""
from __future__ import annotations

import json

from src.utils import ROOT

MD, CODE = "markdown", "code"
RUN = "findar-finch-qwen2.5-coder-1.5b"
GGUF = f"{RUN}-q4_k_m.gguf"

CELLS: list[tuple[str, str]] = [
    (MD, f"""# FinDAR-SQL Phase D: fine-tune on the FINCH benchmark (Colab T4)

Retrieval-aware QLoRA fine-tuning of **Qwen2.5-Coder-1.5B-Instruct** on real finance text-to-SQL data:
the FINCH **train** databases (Spider / BIRD / BULL / BookSQL finance subsets, 24 databases), plus 800 FinBank
examples so the FinBank demo keeps working. Training starts from the base model, not from the old FinBank model.

The 7 FINCH evaluation databases (BIRD `financial`, `debit_card_specializing`; Spider `customers_and_orders`,
`e_commerce`, `real_estate_rentals`, `restaurant_bills`, `real_estate_properties`) are **not** in this bundle.

**Before you start**
1. Runtime -> Change runtime type -> **T4 GPU**.
2. Upload `data/finch/colab_bundle_finch.zip` (built locally by `python -m src.finch.build_sft`) to the Google
   Drive folder **`MyDrive/FinDAR-SQL/`** (same folder as the first training run).
3. Run the cells top to bottom. Checkpoints, logs, adapter and GGUF go to `MyDrive/FinDAR-SQL/runs/{RUN}/`.
   If Colab disconnects: reconnect and **re-run all cells**; training resumes from the newest checkpoint.

Expected time on a T4: setup ~5 min, training ~2-2.5 h (2 epochs, early stopping on the FINCH tune split),
merge + GGUF export ~10 min."""),
    (CODE, """!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select a GPU runtime (T4)'"""),
    (MD, "## 1. Mount Google Drive"),
    (CODE, """from google.colab import drive
drive.mount('/content/drive')
import os
DRIVE = '/content/drive/MyDrive/FinDAR-SQL'
os.makedirs(DRIVE, exist_ok=True)
print(os.listdir(DRIVE))
assert os.path.exists(f'{DRIVE}/colab_bundle_finch.zip'), 'Upload data/finch/colab_bundle_finch.zip to MyDrive/FinDAR-SQL/ first'"""),
    (MD, "## 2. Install pinned dependencies (same versions as the first run)"),
    (CODE, """!pip install -q "transformers==4.57.3" "peft==0.18.0" "accelerate==1.12.0" "datasets==4.4.1" \\
    "bitsandbytes>=0.46,<1" "pyyaml==6.0.3" "matplotlib" "sentencepiece" "gguf"
import transformers, peft, bitsandbytes
print(transformers.__version__, peft.__version__, bitsandbytes.__version__)"""),
    (MD, "## 3. Unpack the FINCH training bundle"),
    (CODE, """!rm -rf /content/findar && mkdir -p /content/findar
!unzip -q -o /content/drive/MyDrive/FinDAR-SQL/colab_bundle_finch.zip -d /content/findar
!find /content/findar -maxdepth 3 | sort
!cat /content/findar/data/sft/sft_stats.json"""),
    (CODE, """import json
rec = json.loads(open('/content/findar/data/sft/train_retrieval.jsonl').readline())
print('database:', rec.get('db_id'), '| difficulty:', rec.get('difficulty'))
for m in rec['messages']:
    print(f"----- {m['role']}\\n{m['content'][:1500]}")"""),
    (MD, """## 4. Train
Same recipe as the first run: NF4 4-bit base, fp16, LoRA r=16 / alpha=32 on all linear layers, completion-only
loss, lr 2e-4 cosine, effective batch 16, 2 epochs, eval + checkpoint every 40 steps, early stopping (patience 4).
Re-running this cell after a disconnect resumes from the newest checkpoint in Drive."""),
    (CODE, """%cd /content/findar
!python src/train/train.py --config configs/train_colab_finch.yaml --variant retrieval --no-export
assert _exit_code == 0, "training failed - copy the error above and send it"
"""),
    (CODE, f"""from IPython.display import Image, display
RUN = '/content/drive/MyDrive/FinDAR-SQL/runs/{RUN}'
display(Image(f'{{RUN}}/loss_curve.png'))
print(open(f'{{RUN}}/train_summary.json').read())"""),
    (MD, "### 4b. Sanity check on a few tune-split prompts (never evaluation data)"),
    (CODE, """import json, torch, random
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
tok = AutoTokenizer.from_pretrained(f'{RUN}/adapter')
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-Coder-1.5B-Instruct', quantization_config=bnb, device_map={'': 0})
model = PeftModel.from_pretrained(base, f'{RUN}/adapter').eval()
dev = [json.loads(l) for l in open('/content/findar/data/sft/dev_retrieval.jsonl')]
for rec in random.Random(0).sample(dev, 4):
    msgs = rec['messages'][:-1]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt').to(0)
    out = model.generate(ids, max_new_tokens=200, do_sample=False)
    q = msgs[-1]['content'].split('### Question')[-1].split('### SQL')[0].strip()
    print('DB  :', rec.get('db_id'))
    print('Q   :', q)
    print('PRED:', tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip())
    print('GOLD:', rec['messages'][-1]['content'], '\\n')
del model, base; torch.cuda.empty_cache()"""),
    (MD, f"""## 5. Merge LoRA -> fp16 -> GGUF **Q4_K_M**
Output: `MyDrive/FinDAR-SQL/runs/{RUN}/{GGUF}` (~1.0 GB)."""),
    (CODE, f"""%cd /content/findar
!python src/train/train.py --config configs/train_colab_finch.yaml --variant retrieval --export-only
assert _exit_code == 0, "export failed - copy the error above and send it"
!ls -la /content/drive/MyDrive/FinDAR-SQL/runs/{RUN}/"""),
    (MD, f"""## 6. Bring the model home
Download from Drive into the project folder on the Mac:

| Drive file | Local path |
|---|---|
| `runs/{RUN}/{GGUF}` | `models/finetuned/{GGUF}` |
| `runs/{RUN}/train_log.csv`, `train_summary.json`, `log_history.json`, `data_info.json`, `loss_curve.png` | `results/training/{RUN}/` |

Then run the evaluation on the Mac:

```bash
./run.sh finch-eval
```
"""),
]


def main() -> None:
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == CODE:
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / "train_colab_finch.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()

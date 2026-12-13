# FinDAR-SQL

**Finance Domain-Adaptive Text-to-SQL with Schema Retrieval.** Ask a finance database a question in plain English and get the SQL, the result and a plain-English explanation, fully offline on a laptop with a small local model.

The user never says which database to use: the system picks it among several, finds the relevant tables and values, writes the SQL, runs it read-only and repairs it if it fails.

![Architecture](docs/figures/architecture.png)

## Features

| Module | What it does |
|---|---|
| **M0** Database router | Picks the database from the question (BM25 + embeddings, RRF, vocabulary coverage, value match); asks the user when two databases fit equally well. No LLM call. |
| **M1** Knowledge memory | Maps finance terms and stored codes to SQL rules (e.g. "weekly statement" -> `frequency = 'POPLATEK TYDNE'`). Built automatically from each database in under a second. |
| **M2** Schema retriever | Hybrid BM25 + dense retrieval with RRF, dynamic number of tables and foreign-key join completion. |
| **M3** Value alignment | Fuzzy matching of question words to stored values (e.g. "jesenik" -> `district.a2 = 'Jesenik'`). |
| **M4** SQL generation | Qwen2.5-Coder 3B (or 1.5B), 4-bit GGUF, served locally by llama.cpp. |
| **M5** Self-correction | Parse, schema check, read-only execution, empty-result check; at most 2 repairs. |
| **M6** Explanation + confidence | Explains the SQL in plain English and labels the answer "high confidence" or "please double-check". |

## Results

On the [FINCH](https://huggingface.co/datasets/domyn/FINCH) finance benchmark: 438 questions on 7 databases never used for training or tuning. EX = execution accuracy.

| System | EX (%) |
|---|---|
| Qwen2.5-Coder-3B, full schema, zero-shot | 55.9 |
| **FinDAR-SQL pipeline, Qwen2.5-Coder-3B** | **60.3** |
| Qwen2.5-Coder-1.5B, full schema, zero-shot | 49.8 |
| FinDAR-SQL pipeline, fine-tuned 1.5B | 55.9 |

- Database routing: the right database ranked first for 82.4% of questions (in the top two for 96.6%), in about 14 ms.
- Confidence score: AUROC 0.852, against 0.664 for checking only that the query runs and returns rows.

Full tables, ablations and significance tests are in [`results/`](results/) (`finch_report.md`, `routing.md`, `confidence.md`, `auto_memory.md`).

## Requirements

- Python 3.12 (3.13+ is not supported by the pinned packages)
- About 6 GB of disk and 8 GB of RAM
- Tested on macOS (Apple Silicon, M5, 16 GB) and Windows

## Installation

**macOS**

```bash
./setup_mac.sh          # creates .venv, downloads llama-server and the models
./run.sh finch-data     # downloads and converts the FINCH databases (~20 min)
```

**Windows**

```bat
.\run.bat setup
:: download llama-<build>-bin-win-cpu-x64.zip from https://github.com/ggml-org/llama.cpp/releases
:: and unzip it so that tools\llama-win\llama-server.exe exists
.\run.bat finch-data
```

## Usage

```bash
./run.sh demo           # web app at http://localhost:8501
./run.sh test           # unit tests
```

The demo has four tabs: explore the databases, ask a question, compare with your own SQL, and view the evaluation results.

**Reproduce the experiments**

| Command | Output |
|---|---|
| `./run.sh routing` | `results/routing.md` |
| `./run.sh eval --systems <list>` (`--list` shows all) | `results/finch_runs/` |
| `./run.sh finch-baselines`, `./run.sh finch-eval`, `./run.sh finch-auto` | `results/finch_report.md` |
| `./run.sh finch-ask hard` | one difficulty level only |

On Windows use `.\run.bat` with the same commands.

## Configuration

All settings are in [`configs/config.yaml`](configs/config.yaml). The LLM backend is `local` (GGUF via llama.cpp, default) or `hosted` (any OpenAI-compatible API; copy `.env.example` to `.env` and set `FINDAR_API_KEY`).

## Fine-tuning (optional)

The fine-tuned 1.5B models were trained with QLoRA on one Google Colab T4 GPU: [`notebooks/train_colab_finch.ipynb`](notebooks/train_colab_finch.ipynb), settings in [`configs/train_colab_finch.yaml`](configs/train_colab_finch.yaml), training logs in [`results/training/`](results/training/). The demo does not need them: it uses the untuned Qwen2.5-Coder-3B.

## Project structure

```
configs/       settings, knowledge memory, data dictionary, tuned weights
src/
  retrieval/   db_router (M0), memory + auto_memory (M1), schema_retriever (M2), values (M3)
  llm/         model client (local | hosted), llama-server launcher
  sql/         validation and read-only execution (M5)
  schema/      database catalog
  finch/       FINCH download, conversion and splits
  train/       QLoRA fine-tuning
  demo/        Streamlit app
  pipeline.py  end-to-end pipeline
  explain.py, confidence.py   M6
experiments/   evaluation scripts
tests/         unit tests (pytest)
results/       evaluation results
data/finch/    question splits (databases are downloaded by finch-data)
```

## Licence and credits

Code: [MIT](LICENSE).

The question files in `data/finch/` are derived from **FINCH** (Singh, Sarmah and Pasquali, 2025), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with credit to its authors. FINCH builds on Spider, BIRD, BULL and BookSQL. Qwen2.5-Coder and bge-small-en-v1.5 are used under their own licences.

**Authors:** Uday Gajul, Vishnubhotla Shanmukh Bharadwaj

# FINCH source data

Source repository: [domyn/FINCH](https://huggingface.co/datasets/domyn/FINCH)

FINCH is distributed under **Creative Commons Attribution-NonCommercial 4.0
International (CC BY-NC 4.0)**. Attribution to Domyn and the source repository
must be retained. This project uses the source for non-commercial academic
research; check the license terms before any other use.

The preparation module downloads only the following repository resources, and
keeps their source-relative purpose clear:

- `finch_dataset.json`
- `schemas/database_schemas.yaml`
- `text2sql-db/text2sql/bird/financial.sqlite` (stored here as `financial.sqlite`)
- `text2sql-db/text2sql/book_sql/accounting.sqlite` (stored here as `accounting.sqlite`)

Run from the project root after installing the module's two dependencies in the
project virtual environment:

```bash
python -m pip install huggingface_hub PyYAML
python -m src.data_preparation.prepare_finch
```

The command refuses to overwrite existing downloaded resources or generated
outputs. Partition-specific JSONL files are written to
`data/processed/examples/`, and counts by database, partition, and difficulty
are written to `reports/finch_dataset_statistics.md`. BookSQL exports are
limited to train and validation; financial records are written separately per
partition. The script counts test rows for reporting but never combines them
with training or validation data.

The requested target is 106 examples with `db_id=financial`. The public FINCH
card describes broader source totals; the generated statistics report records
the actual count and clearly flags a discrepancy rather than silently
discarding records.

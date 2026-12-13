# Schema retrieval on FINCH (438 evaluation questions, own database)

| method | recall | precision | F1 | all gold tables found | tables | schema tokens |
|---|---|---|---|---|---|---|
| full schema | 1.000 | 0.278 | 0.435 | 100.0% | 7.45 | 804 |
| BM25 top-4 | 0.917 | 0.413 | 0.570 | 81.3% | 3.93 | 492 |
| dense top-4 | 0.946 | 0.432 | 0.593 | 85.8% | 3.93 | 440 |
| per-table threshold [L01] | 0.838 | 0.677 | 0.749 | 72.1% | 2.66 | 297 |
| score clustering [L02] | 0.761 | 0.849 | 0.802 | 57.8% | 1.56 | 176 |
| FinDAR hybrid (ours) | 0.950 | 0.569 | 0.712 | 87.7% | 3.20 | 383 |

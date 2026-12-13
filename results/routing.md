# M0 database routing

Weights chosen on 151 tune questions routed among 24 FINCH training databases: `{'top_tables': 1, 'value_weight': 0.5, 'memory_weight': 0.0, 'coverage_weight': 6.0}`.

**Test: 438 FINCH evaluation questions routed among the 7 evaluation databases: top-1 82.4%, top-2 96.6%, 14 ms/question.**

| | accuracy % | n |
|---|---|---|
| customers_and_orders | 84.1 | 82 |
| debit_card_specializing | 84.4 | 64 |
| difficulty:easy | 81.7 | 202 |
| difficulty:hard | 83.4 | 163 |
| difficulty:medium | 82.2 | 73 |
| e_commerce | 73.8 | 80 |
| financial | 83.0 | 106 |
| real_estate_properties | 75.0 | 4 |
| real_estate_rentals | 87.5 | 72 |
| restaurant_bills | 83.3 | 30 |

Mean confidence when right 0.32, when wrong 0.27.

| ablation (test pool) | top-1 % | top-2 % |
|---|---|---|
| full router | 82.4 | 96.6 |
| bm25+dense only (no evidence terms) | 76.0 | 95.4 |
| without M3 value evidence | 80.6 | 96.1 |
| without M1 memory evidence | 82.4 | 96.6 |
| without schema-vocabulary coverage | 76.5 | 95.7 |

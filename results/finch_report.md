# FINCH benchmark results

Execution accuracy (EX, %) on the FINCH dev + test partitions: 7 databases that never appear in training or tuning (BIRD `financial`, `debit_card_specializing`; Spider `customers_and_orders`, `e_commerce`, `real_estate_rentals`, `restaurant_bills`, `real_estate_properties`). Difficulty labels are FINCH's own.

| System | n | EX [95% CI] | easy | medium | hard | BIRD | Spider | valid | s/q |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-1.5B, full schema, zero-shot (`base_full`) | 438 | **49.8** [45.0-54.3] | 58.4 | 32.9 | 46.6 | 23.5 | 66.4 | 73.3 | 0.50 |
| Qwen2.5-Coder-3B, full schema, zero-shot (`base3b_full`) | 438 | **55.9** [51.1-60.7] | 58.9 | 42.5 | 58.3 | 28.2 | 73.5 | 82.2 | 1.12 |
| 1.5B + BM25 top-4 tables (`base_bm25`) | 438 | **48.2** [43.8-52.7] | 55.4 | 31.5 | 46.6 | 19.4 | 66.4 | 71.0 | 0.94 |
| 1.5B + dense top-4 tables (`base_dense`) | 438 | **50.9** [46.3-55.7] | 60.4 | 32.9 | 47.2 | 22.4 | 69.0 | 72.1 | 0.71 |
| Re-impl. MRS-Agent-style per-table threshold [L01] (`l01_threshold`) | 438 | **47.3** [42.7-52.1] | 56.4 | 27.4 | 44.8 | 15.3 | 67.5 | 66.7 | 0.58 |
| Re-impl. Bozdemir & Bilgin clustering + repair [L02] (`l02_clustering`) | 438 | **50.2** [45.7-55.0] | 59.9 | 27.4 | 48.5 | 18.8 | 70.1 | 77.9 | 0.99 |
| Re-impl. TCSR-SQL-style values + revise [L13] (`l13_values_revise`) | 438 | **55.0** [50.5-59.8] | 61.4 | 37.0 | 55.2 | 25.3 | 73.9 | 80.1 | 1.05 |
| GradeSQL-family majority vote, N=5 [L14] (`l14_selfcons`) | 438 | **55.7** [51.1-60.0] | 63.9 | 41.1 | 52.1 | 28.8 | 72.8 | 87.4 | 2.72 |
| FinDAR-SQL pipeline, untuned 1.5B (`ours_base`) | 438 | **53.4** [48.9-58.0] | 58.9 | 38.4 | 53.4 | 24.1 | 72.0 | 79.9 | 1.08 |
| FinDAR-SQL pipeline, untuned 3B (`base3b_ours`) | 438 | **60.3** [55.9-65.1] | 64.9 | 45.2 | 61.3 | 35.3 | 76.1 | 91.8 | 1.80 |
| Synthetic-tuned 1.5B, full schema, no modules (`ft_full`) | 438 | **48.9** [44.1-53.4] | 54.0 | 32.9 | 49.7 | 18.2 | 68.3 | 72.4 | 0.51 |
| Full system w/o retrieval (M2) (`ft_ours_full`) | 438 | **53.7** [48.9-58.4] | 56.9 | 38.4 | 56.4 | 23.5 | 72.8 | 83.1 | 0.95 |
| Full system w/o knowledge memory (M1) (`ft_ours_nomem`) | 438 | **54.6** [49.5-59.1] | 61.4 | 39.7 | 52.8 | 27.1 | 72.0 | 83.3 | 0.97 |
| Full system w/o value alignment (M3) (`ft_ours_novals`) | 438 | **55.0** [50.5-59.8] | 61.4 | 41.1 | 53.4 | 28.2 | 72.0 | 84.5 | 0.93 |
| Full system w/o self-correction (M5) (`ft_ours_nocorr`) | 438 | **52.3** [47.7-56.8] | 60.4 | 39.7 | 47.9 | 28.2 | 67.5 | 75.1 | 0.57 |
| FinDAR-SQL full system (synthetic-tuned 1.5B) (`ft_ours`) | 438 | **55.9** [51.4-60.5] | 62.4 | 43.8 | 53.4 | 30.6 | 72.0 | 82.6 | 0.92 |
| FINCH-tuned 1.5B, full schema, no modules (`finch_full`) | 438 | **44.3** [39.7-48.9] | 49.0 | 28.8 | 45.4 | 20.6 | 59.3 | 68.3 | 0.61 |
| FINCH-tuned + modules, w/o retrieval (M2) (`finch_ours_full`) | 438 | **48.2** [43.8-53.0] | 54.5 | 32.9 | 47.2 | 25.9 | 62.3 | 78.1 | 1.31 |
| FINCH-tuned, w/o knowledge memory (M1) (`finch_ours_nomem`) | 438 | **49.5** [45.0-54.3] | 57.4 | 28.8 | 49.1 | 24.1 | 65.7 | 80.1 | 1.15 |
| FINCH-tuned, w/o value alignment (M3) (`finch_ours_novals`) | 438 | **52.3** [47.9-57.1] | 57.9 | 34.2 | 53.4 | 28.2 | 67.5 | 82.2 | 1.23 |
| FINCH-tuned, w/o self-correction (M5) (`finch_ours_nocorr`) | 438 | **51.1** [46.8-55.7] | 57.9 | 34.2 | 50.3 | 28.2 | 65.7 | 75.8 | 0.76 |
| FinDAR-SQL full system, FINCH-tuned 1.5B (`finch_ours`) | 438 | **52.7** [48.4-57.3] | 59.9 | 37.0 | 50.9 | 30.0 | 67.2 | 81.5 | 0.98 |
| untuned 1.5B + pipeline, database chosen by M0 router (`ours_base_auto`) | 438 | **44.5** [40.0-49.3] | 49.0 | 32.9 | 44.2 | 21.8 | 59.0 | 70.5 | 1.47 |
| FINCH-tuned + pipeline, database chosen by M0 router (`finch_ours_auto`) | 438 | **44.7** [40.2-49.5] | 52.0 | 31.5 | 41.7 | 28.2 | 55.2 | 71.7 | 1.65 |
| Full system, database chosen by M0 router (database not given) (`ft_ours_auto`) | 438 | **47.0** [42.0-51.6] | 52.0 | 37.0 | 45.4 | 27.6 | 59.3 | 73.7 | 1.10 |
| 3B pipeline w/o knowledge memory (M1) (`base3b_nomem`) | 438 | **59.1** [54.6-63.7] | 63.9 | 41.1 | 61.3 | 31.8 | 76.5 | 88.6 | 2.15 |
| 3B pipeline, memory built automatically (G-e) (`base3b_automem`) | 438 | **58.2** [53.7-62.8] | 63.4 | 39.7 | 60.1 | 30.6 | 75.7 | 92.0 | 1.94 |
| 3B pipeline, automatic memory with forced tables (`base3b_automem_forced`) | 438 | **58.2** [53.7-62.8] | 62.9 | 39.7 | 60.7 | 30.0 | 76.1 | 92.2 | 1.86 |
| Synthetic-tuned 1.5B pipeline, memory built automatically (G-e) (`ft_automem`) | 438 | **53.7** [49.1-58.2] | 59.4 | 42.5 | 51.5 | 26.5 | 70.9 | 83.1 | 1.02 |
| 3B, automatic memory, database chosen by M0, explanation + confidence (demo setting) (`base3b_xc_auto`) | 438 | **48.4** [43.6-53.0] | 53.0 | 32.9 | 49.7 | 27.1 | 61.9 | 81.1 | 3.14 |

Difficulty sizes: easy 202, medium 73, hard 163

## Per database (EX %)

| System | customers_and_orders | debit_card_specializing | e_commerce | financial | real_estate_properties | real_estate_rentals | restaurant_bills |
|---|---|---|---|---|---|---|---|
| `base_full` | 86.6 | 20.3 | 51.2 | 25.5 | 25.0 | 52.8 | 90.0 |
| `base3b_full` | 89.0 | 25.0 | 63.7 | 30.2 | 25.0 | 63.9 | 86.7 |
| `base_bm25` | 86.6 | 25.0 | 51.2 | 16.0 | 50.0 | 55.6 | 80.0 |
| `base_dense` | 89.0 | 28.1 | 57.5 | 18.9 | 50.0 | 55.6 | 80.0 |
| `l01_threshold` | 87.8 | 18.8 | 60.0 | 13.2 | 25.0 | 50.0 | 80.0 |
| `l02_clustering` | 86.6 | 29.7 | 53.8 | 12.3 | 25.0 | 61.1 | 96.7 |
| `l13_values_revise` | 89.0 | 31.2 | 61.3 | 21.7 | 50.0 | 63.9 | 93.3 |
| `l14_selfcons` | 92.7 | 25.0 | 61.3 | 31.1 | 50.0 | 58.3 | 86.7 |
| `ours_base` | 87.8 | 20.3 | 60.0 | 26.4 | 50.0 | 59.7 | 93.3 |
| `base3b_ours` | 90.2 | 21.9 | 66.2 | 43.4 | 50.0 | 68.1 | 86.7 |
| `ft_full` | 86.6 | 17.2 | 53.8 | 18.9 | 50.0 | 55.6 | 90.0 |
| `ft_ours_full` | 86.6 | 21.9 | 58.8 | 24.5 | 50.0 | 66.7 | 90.0 |
| `ft_ours_nomem` | 89.0 | 23.4 | 62.5 | 29.2 | 75.0 | 56.9 | 86.7 |
| `ft_ours_novals` | 87.8 | 18.8 | 61.3 | 34.0 | 75.0 | 59.7 | 86.7 |
| `ft_ours_nocorr` | 82.9 | 17.2 | 56.2 | 34.9 | 75.0 | 54.2 | 86.7 |
| `ft_ours` | 87.8 | 18.8 | 62.5 | 37.7 | 75.0 | 58.3 | 86.7 |
| `finch_full` | 75.6 | 17.2 | 41.2 | 22.6 | 50.0 | 47.2 | 93.3 |
| `finch_ours_full` | 79.3 | 12.5 | 43.8 | 34.0 | 50.0 | 51.4 | 93.3 |
| `finch_ours_nomem` | 75.6 | 20.3 | 53.8 | 26.4 | 50.0 | 56.9 | 93.3 |
| `finch_ours_novals` | 78.0 | 17.2 | 56.2 | 34.9 | 50.0 | 58.3 | 93.3 |
| `finch_ours_nocorr` | 76.8 | 17.2 | 53.8 | 34.9 | 50.0 | 55.6 | 93.3 |
| `finch_ours` | 78.0 | 17.2 | 56.2 | 37.7 | 50.0 | 56.9 | 93.3 |
| `ours_base_auto` | 73.2 | 18.8 | 45.0 | 23.6 | 50.0 | 50.0 | 80.0 |
| `finch_ours_auto` | 65.9 | 17.2 | 42.5 | 34.9 | 50.0 | 47.2 | 80.0 |
| `ft_ours_auto` | 75.6 | 18.8 | 46.2 | 33.0 | 50.0 | 50.0 | 73.3 |
| `base3b_nomem` | 90.2 | 29.7 | 67.5 | 33.0 | 50.0 | 68.1 | 86.7 |
| `base3b_automem` | 91.5 | 21.9 | 67.5 | 35.8 | 50.0 | 63.9 | 86.7 |
| `base3b_automem_forced` | 91.5 | 21.9 | 67.5 | 34.9 | 50.0 | 65.3 | 86.7 |
| `ft_automem` | 86.6 | 20.3 | 58.8 | 30.2 | 75.0 | 61.1 | 83.3 |
| `base3b_xc_auto` | 76.8 | 20.3 | 48.8 | 31.1 | 50.0 | 56.9 | 70.0 |

## Paired comparisons (exact McNemar, two-sided)

| A | B | EX A | EX B | B-only | A-only | p |
|---|---|---|---|---|---|---|
| `base_full` | `ft_ours` | 49.8 | 55.9 | 68 | 41 | 0.0124 |
| `base3b_full` | `ft_ours` | 55.9 | 55.9 | 49 | 49 | 1 |
| `l01_threshold` | `ft_ours` | 47.3 | 55.9 | 71 | 33 | 0.000247 |
| `l02_clustering` | `ft_ours` | 50.2 | 55.9 | 63 | 38 | 0.0165 |
| `l13_values_revise` | `ft_ours` | 55.0 | 55.9 | 47 | 43 | 0.752 |
| `l14_selfcons` | `ft_ours` | 55.7 | 55.9 | 40 | 39 | 1 |
| `base3b_ours` | `ft_ours` | 60.3 | 55.9 | 30 | 49 | 0.0422 |
| `ft_ours_full` | `ft_ours` | 53.7 | 55.9 | 38 | 28 | 0.268 |
| `ft_ours_nomem` | `ft_ours` | 54.6 | 55.9 | 21 | 15 | 0.405 |
| `ft_ours_novals` | `ft_ours` | 55.0 | 55.9 | 10 | 6 | 0.454 |
| `ft_ours_nocorr` | `ft_ours` | 52.3 | 55.9 | 18 | 2 | 0.000402 |
| `base_full` | `ours_base` | 49.8 | 53.4 | 49 | 33 | 0.097 |
| `base_full` | `ft_full` | 49.8 | 48.9 | 43 | 47 | 0.752 |
| `ft_full` | `ft_ours` | 48.9 | 55.9 | 56 | 25 | 0.000752 |
| `ours_base` | `ft_ours` | 53.4 | 55.9 | 47 | 36 | 0.272 |
| `ft_ours` | `finch_ours` | 55.9 | 52.7 | 33 | 47 | 0.146 |
| `ours_base` | `finch_ours` | 53.4 | 52.7 | 37 | 40 | 0.82 |
| `base_full` | `finch_ours` | 49.8 | 52.7 | 54 | 41 | 0.218 |
| `finch_full` | `finch_ours` | 44.3 | 52.7 | 60 | 23 | 5.97e-05 |
| `finch_ours_full` | `finch_ours` | 48.2 | 52.7 | 43 | 23 | 0.0187 |
| `finch_ours_nomem` | `finch_ours` | 49.5 | 52.7 | 23 | 9 | 0.0201 |
| `finch_ours_novals` | `finch_ours` | 52.3 | 52.7 | 7 | 5 | 0.774 |
| `finch_ours_nocorr` | `finch_ours` | 51.1 | 52.7 | 7 | 0 | 0.0156 |
| `ft_ours` | `ft_ours_auto` | 55.9 | 47.0 | 0 | 39 | 3.64e-12 |
| `ours_base` | `ours_base_auto` | 53.4 | 44.5 | 0 | 39 | 3.64e-12 |
| `finch_ours` | `finch_ours_auto` | 52.7 | 44.7 | 0 | 35 | 5.82e-11 |
| `base_full` | `ft_ours_auto` | 49.8 | 47.0 | 55 | 67 | 0.319 |
| `base3b_full` | `base3b_ours` | 55.9 | 60.3 | 51 | 32 | 0.0475 |
| `ours_base` | `base3b_ours` | 53.4 | 60.3 | 58 | 28 | 0.00161 |
| `l13_values_revise` | `base3b_ours` | 55.0 | 60.3 | 59 | 36 | 0.0235 |
| `l14_selfcons` | `base3b_ours` | 55.7 | 60.3 | 51 | 31 | 0.0352 |
| `base_full` | `base3b_full` | 49.8 | 55.9 | 63 | 36 | 0.00863 |
| `base3b_ours` | `base3b_automem` | 60.3 | 58.2 | 14 | 23 | 0.188 |
| `base3b_ours` | `base3b_automem_forced` | 60.3 | 58.2 | 15 | 24 | 0.2 |
| `base3b_automem` | `base3b_automem_forced` | 58.2 | 58.2 | 1 | 1 | 1 |
| `base3b_nomem` | `base3b_automem` | 59.1 | 58.2 | 16 | 20 | 0.618 |
| `base3b_nomem` | `base3b_ours` | 59.1 | 60.3 | 23 | 18 | 0.533 |
| `ft_ours` | `ft_automem` | 55.9 | 53.7 | 14 | 24 | 0.143 |
| `ft_ours_nomem` | `ft_automem` | 54.6 | 53.7 | 15 | 19 | 0.608 |
| `base3b_automem` | `base3b_xc_auto` | 58.2 | 48.4 | 0 | 43 | 2.27e-13 |
| `ft_ours_auto` | `base3b_xc_auto` | 47.0 | 48.4 | 36 | 30 | 0.539 |

# Answer confidence for non-expert users (gap G-i): base3b_xc_auto

Fitted on 151 questions of FINCH's training databases; tested on 438 questions of the 7 evaluation databases.

| Signal | AUROC | 95 % CI |
|---|---|---|
| **FinDAR confidence (all signals)** | 0.852 | [0.816, 0.883] |
| query runs and returns rows | 0.664 | [0.632, 0.695] |
| ... and ran first time | 0.692 | [0.658, 0.725] |
| token log-probability only | 0.719 | [0.671, 0.764] |
| round-trip explanation similarity only | 0.639 | [0.588, 0.691] |
| router margin only | 0.550 | [0.497, 0.607] |
| FinDAR confidence w/o round-trip similarity | 0.832 | [0.795, 0.868] |
| FinDAR confidence w/o log-probabilities | 0.811 | [0.771, 0.848] |

Paired bootstrap p-values (AUROC difference): ours_vs_exec_check p < 0.001, ours_vs_exec_first_try p < 0.001, ours_vs_logprob_only p < 0.001, ours_vs_without_round_trip p = 0.038

At the threshold chosen on the training databases (0.288): 55.3 % of answers are marked high confidence, and 73.1 % of those are right (all answers: 48.4 %); 71.2 % of the wrong answers are flagged 'please check' (the execution check alone flags 33.2 %); 16.5 % of right answers are flagged too.

Accuracy of the most confident answers: top 25 % = 86.4 %, top 50 % = 75.8 %, top 75 % = 62.5 %

Round-trip similarity: right answers 0.829, wrong answers 0.790. Brier 0.175, ECE 0.125. Explanation adds 0.65 s per question.

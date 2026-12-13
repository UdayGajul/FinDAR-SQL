# M0 clarification ("which database do you mean?")

Ask when the runner-up database scores >= 0.985 x the top one (chosen on the tuning pool: the most willing setting that asks at most 20% of the time).

**Test (438 questions): asks 18.9% of the time; 47.0% of the asked questions were really misrouted. Routing accuracy 82.4% -> 90.2% with clarification.**

| ask ratio | ask rate tune % | acc tune % | ask rate test % | acc test % |
|---|---|---|---|---|
| 0.8 | 55.0 | 68.9 | 43.2 | 94.3 |
| 0.9 | 41.1 | 65.6 | 34.5 | 93.4 |
| 0.95 | 30.5 | 63.6 | 27.9 | 92.9 |
| 0.97 | 25.2 | 62.3 | 24.7 | 92.2 |
| 0.98 | 21.9 | 62.3 | 21.7 | 90.9 |
| 0.985 | 17.9 | 60.9 | 18.9 | 90.2 |
| 0.99 | 7.9 | 58.9 | 16.2 | 89.3 |
| 0.995 | 2.6 | 57.6 | 11.4 | 87.4 |

End to end, simulated user (EX %):

| system | database given | auto | auto + clarification | p (vs auto) |
|---|---|---|---|---|
| `ft_ours_auto` | 55.9 | 47.0 | **52.5** | 1.19e-07 |
| `ours_base_auto` | 53.4 | 44.5 | **50.2** | 5.96e-08 |
| `finch_ours_auto` | 52.7 | 44.7 | **50.0** | 2.38e-07 |

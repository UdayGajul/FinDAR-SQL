# Automatic knowledge memory (gap G-e)

Hand-written memory: 17 database-specific entries (113 non-blank YAML lines, written by a person). Automatic memory: 112 entries for the 7 databases, built in 0.32 s with no human writing and no LLM call.

| Database | hand-written entries | automatic entries | build (s) |
|---|---|---|---|
| financial | 12 | 32 | 0.272 |
| debit_card_specializing | 5 | 12 | 0.011 |
| real_estate_properties | 0 | 8 | 0.008 |
| customers_and_orders | 0 | 6 | 0.007 |
| e_commerce | 0 | 18 | 0.008 |
| real_estate_rentals | 0 | 32 | 0.009 |
| restaurant_bills | 0 | 4 | 0.007 |

Schema retrieval on the 438 questions (M2, no LLM):

| Memory | questions with a database-specific hit | table recall | table precision | all gold tables found |
|---|---|---|---|---|
| manual | 35.8 % | 95.4 | 57.1 | 88.6 |
| auto | 61.6 % | 93.9 | 53.4 | 84.9 |
| auto_forced | 61.6 % | 93.9 | 53.3 | 84.9 |
| none | 0.0 % | 94.5 | 51.5 | 85.8 |

End-to-end execution accuracy (database given):

| Model | hand-written | automatic | none | auto vs hand-written | auto vs none |
|---|---|---|---|---|---|
| 3B | 60.3 | 58.2 | 59.1 | p = 0.188 (+14 / -23) | p = 0.618 (+16 / -20) |
| 1.5B synthetic-tuned | 55.9 | 53.7 | 54.6 | p = 0.143 (+14 / -24) | p = 0.608 (+15 / -19) |

3B: automatic memory with forced tables 58.2 (vs hand-written p = 0.2).

Staleness check: a new value ('India') added to a copy of restaurant_bills -> memory rebuilt: True, new value in the memory: True, rebuild took 0.016 s; unchanged database reused: True.
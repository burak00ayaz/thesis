# Natural Questions · Side-channel comparison

[PDF tables](nq_accuracy.pdf) · [Excel workbook](nq_accuracy.xlsx) · [Numeric results](summary.csv)

Each cell shows **accuracy (correct/100)**, mean channel tokens and the change in percentage points. PISCO and xRAG use their own no-channel baseline. Mistral uses closed book as the baseline.

Mistral receives the full passage in the no-channel column and only the channel text in the other columns. Closed book receives the question alone. A dash means the configuration does not apply.

## entity_centric_benchmark

| Model | No channel | Lingua 4% | Lingua 10% | Lingua 25% | GLiNER | spaCy | Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO | 89% (89/100) | 86% (86/100)<br>5.96 tok · -3 pp | 87% (87/100)<br>17.49 tok · -2 pp | 87% (87/100)<br>40.90 tok · -2 pp | 93% (93/100)<br>65.71 tok · +4 pp | 94% (94/100)<br>73.32 tok · +5 pp | 92% (92/100)<br>8.51 tok · +3 pp |
| xRAG | 59% (59/100) | 61% (61/100)<br>5.71 tok · +2 pp | 65% (65/100)<br>17.20 tok · +6 pp | 76% (76/100)<br>40.48 tok · +17 pp | 88% (88/100)<br>66.72 tok · +29 pp | 88% (88/100)<br>74.33 tok · +29 pp | 88% (88/100)<br>8.51 tok · +29 pp |
| Mistral | 96% (96/100)<br>Full text · 141.55 tok | 44% (44/100)<br>5.57 tok · -7 pp | 51% (51/100)<br>16.86 tok · +0 pp | 62% (62/100)<br>40.20 tok · +11 pp | 80% (80/100)<br>66.72 tok · +29 pp | 75% (75/100)<br>74.33 tok · +24 pp | 78% (78/100)<br>4.63 tok · +27 pp |
| Mistral (closed book) | 51% (51/100) | — | — | — | — | — | — |

## fictional_all

| Model | No channel | Lingua 4% | Lingua 10% | Lingua 25% | GLiNER | spaCy | Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO | 49% (49/100) | 46% (46/100)<br>6.42 tok · -3 pp | 52% (52/100)<br>19.49 tok · +3 pp | 63% (63/100)<br>47.17 tok · +14 pp | 71% (71/100)<br>81.26 tok · +22 pp | 67% (67/100)<br>86.47 tok · +18 pp | 73% (73/100)<br>8.75 tok · +24 pp |
| xRAG | 6% (6/100) | 13% (13/100)<br>6.31 tok · +7 pp | 18% (18/100)<br>19.04 tok · +12 pp | 45% (45/100)<br>46.84 tok · +39 pp | 56% (56/100)<br>82.27 tok · +50 pp | 55% (55/100)<br>87.48 tok · +49 pp | 69% (69/100)<br>8.75 tok · +63 pp |
| Mistral | 88% (88/100)<br>Full text · 161.11 tok | 9% (9/100)<br>6.23 tok · +9 pp | 18% (18/100)<br>18.75 tok · +18 pp | 33% (33/100)<br>46.70 tok · +33 pp | 42% (42/100)<br>82.27 tok · +42 pp | 41% (41/100)<br>87.48 tok · +41 pp | 47% (47/100)<br>5.07 tok · +47 pp |
| Mistral (closed book) | 0% (0/100) | — | — | — | — | — | — |

## fictional_answer

| Model | No channel | Lingua 4% | Lingua 10% | Lingua 25% | GLiNER | spaCy | Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO | 35% (35/100) | 43% (43/100)<br>5.58 tok · +8 pp | 43% (43/100)<br>17.30 tok · +8 pp | 54% (54/100)<br>41.42 tok · +19 pp | 65% (65/100)<br>66.75 tok · +30 pp | 62% (62/100)<br>73.83 tok · +27 pp | 69% (69/100)<br>8.78 tok · +34 pp |
| xRAG | 10% (10/100) | 16% (16/100)<br>5.64 tok · +6 pp | 19% (19/100)<br>17.12 tok · +9 pp | 34% (34/100)<br>40.88 tok · +24 pp | 46% (46/100)<br>67.76 tok · +36 pp | 43% (43/100)<br>74.84 tok · +33 pp | 54% (54/100)<br>8.78 tok · +44 pp |
| Mistral | 74% (74/100)<br>Full text · 142.72 tok | 9% (9/100)<br>5.58 tok · +3 pp | 14% (14/100)<br>16.73 tok · +8 pp | 31% (31/100)<br>40.69 tok · +25 pp | 41% (41/100)<br>67.76 tok · +35 pp | 40% (40/100)<br>74.84 tok · +34 pp | 39% (39/100)<br>5.06 tok · +33 pp |
| Mistral (closed book) | 6% (6/100) | — | — | — | — | — | — |

## real_answer

| Model | No channel | Lingua 4% | Lingua 10% | Lingua 25% | GLiNER | spaCy | Span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO | 41% (41/100) | 47% (47/100)<br>5.84 tok · +6 pp | 46% (46/100)<br>16.93 tok · +5 pp | 66% (66/100)<br>42.67 tok · +25 pp | 81% (81/100)<br>66.17 tok · +40 pp | 76% (76/100)<br>77.73 tok · +35 pp | 86% (86/100)<br>7.98 tok · +45 pp |
| xRAG | 4% (4/100) | 4% (4/100)<br>5.34 tok · +0 pp | 9% (9/100)<br>16.55 tok · +5 pp | 19% (19/100)<br>41.84 tok · +15 pp | 40% (40/100)<br>67.19 tok · +36 pp | 44% (44/100)<br>78.75 tok · +40 pp | 48% (48/100)<br>7.98 tok · +44 pp |
| Mistral | 86% (86/100)<br>Full text · 148.09 tok | 2% (2/100)<br>5.26 tok · +2 pp | 11% (11/100)<br>16.23 tok · +11 pp | 24% (24/100)<br>41.59 tok · +24 pp | 40% (40/100)<br>67.19 tok · +40 pp | 31% (31/100)<br>78.75 tok · +31 pp | 46% (46/100)<br>4.14 tok · +46 pp |
| Mistral (closed book) | 0% (0/100) | — | — | — | — | — | — |

## Reading the comparison

The sample matches the [span study](../span_study/README.md) at 100 questions per NQ variant. Scores use normalized reference containment. The no-channel column uses zero side-channel tokens. Means include empty outputs. PISCO and xRAG costs include prompt labels and separators. Mistral costs count raw channel text, excluding prompt framing. Lingua preserves chunk separators, so changing the model's chunking can change both its output and length. The span reader sees the question and passage. The other selectors see the passage only.

The [CSV](summary.csv) includes paired wins and losses and uses the same reference for each model throughout.

To regenerate the tables from saved predictions run `.venv/bin/python -m experiments.nq_tables`. For new predictions, run `.venv/bin/python -m experiments.nq_comparison STAGE` with stages `prepare`, `mistral`, `pisco` and `xrag` in order. Pass the same `--directory PATH` to each stage and to the table command to use a fresh output directory. The soft model runs add the 25% configuration to the earlier study.

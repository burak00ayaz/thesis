# One question-aware span for soft compression

The selector runs a frozen extractive QA model over the question and passage. It sends one short passage span to the decoder alongside its usual soft tokens. For example, two questions about the same passage can receive different names. The compressed passage stays reusable. The lexical channel requires a separate pass for each question.

## Results

The span improved both models on every sampled benchmark relative to soft compression alone. The mean gain was **24.4 percentage points for PISCO** and **44.4 points for xRAG**. It added **8.31 decoder tokens per question** with a maximum of 14. It sent no text on 26 of 500 examples. All methods saw the same 100 questions in each column, so the counts below also give percentages.

| Model and channel | NQ original | NQ fictional all | NQ fictional answer | NQ real answer | SQuAD | Mean % | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO alone | 89 | 49 | 35 | 41 | 81 | 59.0 | 0 |
| PISCO + Lingua 4% | 86 | 46 | 43 | 47 | 79 | 60.2 | 6.49 |
| PISCO + Lingua 10% | 87 | 52 | 43 | 46 | 77 | 61.0 | 19.17 |
| PISCO + spaCy | 94 | 67 | 62 | 76 | 91 | 78.0 | 79.81 |
| PISCO + GLiNER | 93 | 71 | 65 | 81 | 88 | 79.6 | 71.15 |
| **PISCO + span** | **92** | **73** | **69** | **86** | **97** | **83.4** | **8.31** |
| xRAG alone | 59 | 6 | 10 | 4 | 45 | 24.8 | 0 |
| xRAG + Lingua 4% | 61 | 13 | 16 | 4 | 49 | 28.6 | 6.30 |
| xRAG + Lingua 10% | 65 | 18 | 19 | 9 | 53 | 32.8 | 18.79 |
| xRAG + spaCy | 88 | 55 | 43 | 44 | 82 | 62.4 | 80.83 |
| xRAG + GLiNER | 88 | 56 | 46 | 40 | 71 | 60.2 | 72.17 |
| **xRAG + span** | **88** | **69** | **54** | **48** | **87** | **69.2** | **8.31** |
| Return the span directly | 89 | 78 | 77 | 86 | 94 | 84.8 | — |

![Accuracy versus extra decoder tokens](accuracy_budget.png)

[Vector figure](accuracy_budget.pdf) · [Paired counts](summary.csv) · [Intervals](intervals.csv) · [Budget replay](replay.csv)

### What the comparison supports

- **Token efficiency.** The one-span channel used about 88% fewer extra tokens than GLiNER on PISCO and 90% fewer than spaCy on xRAG. It led both in mean accuracy. Lingua at 4% cost fewer tokens on average, with a higher maximum of 24. Its mean accuracy was within four points of the no-channel models. On original NQ, spaCy beat the span by two questions on PISCO and tied it on xRAG.
- **Uncertainty.** The 500 examples represent 263 distinct source IDs. The 95% paired bootstrap intervals for the gains over no channel were 19.9 to 28.9 points for PISCO and 39.0 to 49.8 for xRAG. Against GLiNER on PISCO the interval was −0.1 to 7.6, so the 3.8-point lead is uncertain. Against spaCy on xRAG it was 1.9 to 11.6. These are exploratory percentile intervals from 10,000 resamples of source IDs within each dataset, keeping substitutions together and averaging the five task accuracies equally. No correction for multiple comparisons was applied.
- **What the decoder adds.** Directly returning the budgeted span scored 424/500. PISCO recovered 22 answers absent from the span but missed 29 present in it. xRAG recovered six and missed 84. The data support using a short, question-aware channel to improve frozen soft models. They do not establish that the combination beats the extractive reader by itself. The separate empty-passage control below tests the contribution of the compressed content.
- **Smaller budgets.** The replay line drops each complete transmission above a cutoff and substitutes the existing no-channel output. At 11 tokens it retained 412 transmissions, averaged 6.66 tokens and scored 79.8% on PISCO and 63.6% on xRAG. At 10 it averaged 6.09 tokens and scored 78.4% and 60.0%. These are estimates derived from saved predictions. Running the selector again under a lower budget can retain a number without its qualifier, which the replay cannot simulate.

### Does the soft passage help when the span is already present?

The `span_empty` control compresses an empty string in place of each original chunk. This keeps the question, selected evidence, number of soft tokens and prompt format unchanged. The selector still reads the original passage in both conditions. All 1,000 pairs had identical selected text and lexical token counts.

| Model with the same span | NQ original | NQ fictional all | NQ fictional answer | NQ real answer | SQuAD | Mean % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO, empty passages | 80 | 59 | 54 | 84 | 78 | 71.0 |
| PISCO, real passages | 92 | 73 | 69 | 86 | 97 | 83.4 |
| xRAG, empty passages | 89 | 69 | 58 | 63 | 93 | 74.4 |
| xRAG, real passages | 88 | 69 | 54 | 48 | 87 | 69.2 |

For PISCO, restoring the real passage added **12.4 points** (95% interval 8.5 to 16.4). The compressed content helped in all five samples. For xRAG, restoring it **reduced accuracy by 5.2 points** (interval −8.0 to −2.5), with the largest loss on NQ real-answer substitutions. Empty passages can themselves affect generation, so this comparison measures the effect of replacing their content under a fixed prompt. The evidence supports complementarity most clearly for PISCO.

## Method

1. Join the model's passage chunks with spaces. Encode the question and passage using [deepset's DeBERTa-v3-large reader](https://huggingface.co/deepset/deberta-v3-large-squad2), revision `ff971b7ff7946434a93edc8271fa4de35eab29f7`. The reader uses 512-token windows with 96 tokens of overlap.
2. Select the passage span of up to 24 reader tokens with the highest summed start and end logits. Subtract the window's null score to compare spans across windows. There is no confidence threshold.
3. Copy the original text at the predicted offsets. For numbers, retain a following uppercase abbreviation or a title-cased qualifier beginning with “of” when it fits. This rule came from pilot errors involving dates. Send nothing if the predicted span exceeds the budget.
4. Append a newline and `Evidence: <span>` to the question. Count the change in decoder tokens, including the label and separator. Keep the model's ordinary compressed passage input, generation settings and answer scorer.

Only the question and passage enter the reader. No weights were trained here. The reader was fine-tuned on SQuAD 2.0, so SQuAD is an in-domain evaluation. The other channels can be computed without seeing the question. The budget measures additional decoder tokens and excludes the reader's computation and the existing soft tokens.

## Design

- Five samples of 100 questions each cover validated NQ, its three substitutions and validated SQuAD. QIDs are enforced. The benchmark runner's exclusion of NQ 754 is preserved.
- The [format pilot](pilot.csv) used 16 original NQ, 16 fictional-all, 32 fictional-answer and 16 real-answer examples, including related substitutions. It used the raw best span from the first reader window before adding the date rule and budget. The evidence suffix performed best across both models in the first two rounds. A third exploratory round on the same pilot IDs tested shorter wording after the main run. The evidence suffix stayed fixed. To separate that pilot from evaluation, exclude the union of the first 32 question IDs per NQ variant under SHA-256 ordering of `span-dev:<id>`. Order remaining examples by the hash of `span-test:<id>` and take 100 per group. The same source ID can recur across substitutions. Treat the five groups as related tasks.
- Both soft compression models use greedy fp16 generation on one V100 with the repository's 64-token cap and batch size backoff. Channels within one invocation share compressed passage embeddings. Comparisons use independently generated no-channel answers on the same IDs. Small changes in fp16 batch composition can affect predictions.
- Accuracy is the repository's normalized substring match against any reference. A longer generated response can count as correct. The direct extraction control applies the same scorer to the transmitted span, including empty selections. For entity lists and Lingua, coverage only measures whether a reference occurs in the channel.
- `summary.csv` includes paired wins and losses relative to using the soft model alone. The raw JSONL files contain IDs, decoded answers, selected text, per-question token counts and flags. These sampled comparisons do not establish superiority on every question or on the full datasets.

## Reproduce

From the repository root, choose a fresh directory for the raw channel caches and predictions. Each generation command creates a new file. The 4% Lingua run used CPU preprocessing while the GPU ran the other models.

```bash
study=$(mktemp -d)
python=.venv/bin/python
"$python" -m experiments.compare_channels "$study" prepare span_lsc spacy_lsc gliner_lsc lingua_lsc@0.1
CUDA_VISIBLE_DEVICES="" "$python" -m experiments.compare_channels "$study" prepare lingua_lsc@0.04
"$python" -m experiments.compare_channels "$study" xrag none span_lsc spacy_lsc lingua_lsc@0.1
"$python" -m experiments.compare_channels "$study" pisco none span_lsc spacy_lsc lingua_lsc@0.1 gliner_lsc
"$python" -m experiments.compare_channels "$study" xrag gliner_lsc
"$python" -m experiments.compare_channels "$study" xrag lingua_lsc@0.04
"$python" -m experiments.compare_channels "$study" pisco lingua_lsc@0.04
"$python" -m experiments.compare_channels "$study" xrag span_empty
"$python" -m experiments.compare_channels "$study" pisco span_empty
"$python" -m experiments.summarize_channels "$study"
"$python" -m experiments.plot_channels "$study"
```

For standard full-dataset runs use [the benchmark CLI](../../README.md). To recompute just the tables and figure, pass `results/span_study` to the last two commands.

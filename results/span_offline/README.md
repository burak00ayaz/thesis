# SPAN Offline

A document gets one reusable set of short excerpts. The indexer estimates which words are likely to occur in an answer to **any** question about the document. At retrieval time the decoder receives the stored text alongside its usual soft tokens. No extraction model sees the incoming question.

For PISCO I recommend **compact**. For xRAG I recommend **entity-first**. If the two models must share one index, entity-first gave the higher average accuracy across both models, while compact costs about five fewer tokens per example and has no spaCy dependency at indexing time. These are exploratory choices made after comparing runs.

## Paired results

Each task contains 100 questions. Each task cell is both the correct count out of 100 and the accuracy in percent. The last column is mean added decoder tokens, including the label and delimiters. The repository scores a prediction as correct if it contains a normalized gold answer. A long response can match even when it also contains incorrect claims.

| Model and channel | NQ original | Fictional all | Fictional answer | Real answer | SQuAD | Overall | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| PISCO alone | 89 | 49 | 35 | 41 | 81 | 59.0% (295/500) | 0 |
| PISCO + Lingua 4% | 86 | 46 | 43 | 47 | 79 | 60.2% (301/500) | 6.49 |
| PISCO + Lingua 10% | 87 | 52 | 43 | 46 | 77 | 61.0% (305/500) | 19.17 |
| PISCO + spaCy | 94 | 67 | 62 | 76 | 91 | 78.0% (390/500) | 79.81 |
| PISCO + GLiNER | 93 | 71 | 65 | 81 | 88 | 79.6% (398/500) | 71.15 |
| **PISCO + compact** | **93** | **80** | **68** | **85** | **90** | **83.2% (416/500)** | **50.79** |
| PISCO + entity-first | 93 | 79 | 65 | 82 | 91 | 82.0% (410/500) | 55.77 |
| PISCO + online SPAN | 92 | 73 | 69 | 86 | 97 | 83.4% (417/500) | 8.31 |
| xRAG alone | 59 | 6 | 10 | 4 | 45 | 24.8% (124/500) | 0 |
| xRAG + Lingua 4% | 61 | 13 | 16 | 4 | 49 | 28.6% (143/500) | 6.30 |
| xRAG + Lingua 10% | 65 | 18 | 19 | 9 | 53 | 32.8% (164/500) | 18.79 |
| xRAG + spaCy | 88 | 55 | 43 | 44 | 82 | 62.4% (312/500) | 80.83 |
| xRAG + GLiNER | 88 | 56 | 46 | 40 | 71 | 60.2% (301/500) | 72.17 |
| xRAG + compact | 85 | 67 | 45 | 50 | 66 | 62.6% (313/500) | 51.82 |
| **xRAG + entity-first** | **87** | **70** | **50** | **49** | **69** | **65.0% (325/500)** | **56.80** |
| xRAG + online SPAN | 88 | 69 | 54 | 48 | 87 | 69.2% (346/500) | 8.31 |

On the 400 NQ examples alone, PISCO compact scored 81.5% (326/400) against GLiNER's 77.5% (310/400). xRAG entity-first scored 64.0% (256/400) against 57.5% (230/400) for both GLiNER and spaCy. Lingua at 25% scored 67.5% for PISCO and 43.5% for xRAG on NQ. This rate was only available for the four NQ tasks.

**Uncertainty and limits.** PISCO compact gained 46 answers and lost 28 against GLiNER. Its gain of 3.6 percentage points has a 95% paired bootstrap interval of −0.21 to 7.35. xRAG entity-first gained 52 and lost 39 against spaCy. The 95% interval for its 2.6-point gain spans −1.34 to 6.66. Both include zero. The procedure resamples 263 source IDs within datasets 10,000 times, keeps NQ substitutions together and gives each task equal weight. The 500 examples and baseline outputs come from the [previous study](../span_study/README.md). An 80-example pilot informed the first design. We examined coverage and results on the 500 examples before trying entity-first. The intervals do not account for that selection. A fresh evaluation would be needed for a confirmatory claim.

The largest remaining weakness is SQuAD on xRAG, where entity-first trails spaCy by 13 points. Entity-first increased answer coverage from 425/500 to 459/500, but extra candidates can distract the decoder. On NQ fictional answer, xRAG received a gold answer in 95 of 100 channels and answered only 50 correctly. Online SPAN still uses much less decoder text and has higher overall accuracy for both models.

[Compact per-task results](summary.csv) · [Paired comparisons](comparison.csv) · [Intervals](intervals.csv)
[Entity-first per-task results](entities/summary.csv) · [Paired comparisons](entities/comparison.csv) · [Intervals](entities/intervals.csv)

## Method

1. **Learn answer salience.** A frozen [DeBERTa-v3-base encoder](https://huggingface.co/deepset/deberta-v3-base-squad2/tree/eea39c60cc305c2e4a9504f5ff117294bebb42db) encodes only the passage. A 100,097-parameter classifier reads the ninth transformer layer and scores each subtoken. Training labels mark the union of annotated answer spans from [MRQA NaturalQuestionsShort train](https://github.com/mrqa/MRQA-Shared-Task-2019). Training uses annotations, never the question string. We excluded any training paragraph with a matching normalized benchmark passage or shared 12-word sequence across the five tasks. This removed 710 candidate records before reaching 16,000 training records (14,649 distinct reconstructed paragraphs). The overlap audit concerns the new classifier's training data. The frozen encoder had prior SQuAD 2.0 supervision.
2. **Select phrases.** Use the maximum salience over subtokens in a word and over overlapping windows (512 tokens, stride 64). Join nearby name components and numeric qualifiers. Score a phrase by its highest word score, skip duplicates and greedily fit complete excerpts into the budget. Compact uses capitalization, numbers and high-scoring ordinary words, attaching up to two preceding cue words before packing. Entity-first gives spaCy mentions a score bonus, also admits unfamiliar names and numbers, then adds cue words with spare space. The [packing code](../../lexical_side_channel/pack_spans.py) specifies the heuristic thresholds. Scores rank candidates and have no probability calibration.
3. **Store and reuse.** Restore passage order, merge touching excerpts and store the formatted string under a hash of the raw passage and the selected budget. Each index records packing strategy, version and classifier digest. A different question, model or chunk size cannot change that text. Missing entries cause an error. A two-token margin allows for prompt boundaries. Both indexes stayed under the cap on all 7,162 benchmark rows across all three decoder tokenizers. At the default 64-token cap the largest observed increments in the paired run were 61 for PISCO and 62 for xRAG.

For example, the compact index contains `Entities: (is a 1967 American|directed by Stuart Rosenberg, starring Paul Newman and featuring George Kennedy|in a Florida prison)` for a passage about *Cool Hand Luke*. The same record can help with questions about the director, actors or release year.

## Cost and reproduction

The five validated tasks contain 7,162 passage occurrences and 5,086 distinct texts. Building the compact index on one Tesla V100 took 58.6 seconds of wall time including startup with cached weights. Its SQLite file occupies about 1.14 MiB. Reading all 7,162 records with the passages in memory took a median of 142 ms over ten sequential runs, about 20 microseconds per lookup amortized over one connection. This measures warm bulk reads. It excludes retrieval of the underlying passage, tokenization and decoder prefill. The entity-first index took about 143 ms for the same bulk reads. Extending it by 4,604 passages took 120.6 seconds with the GPU encoder and CPU spaCy tagger. The method removes query-time model inference for selection. It still adds decoder tokens and a lookup.

The supplied indexes and [classifier weights](../../lexical_side_channel/salience.safetensors) suffice to reuse the results. The compact run used GPU features. The 482 distinct entity-first evaluation passages used CPU features, and the index was then extended on the GPU. Numerical precision and batching can change closely ranked phrases. For exact replay use the supplied indexes. Run from the repository root with the project environment active, using a fresh output directory for new predictions.

```bash
for packing in compact entities; do
  out="/tmp/span-offline-$packing"
  python -m experiments.index_spans --packing "$packing" --index "$out/index.sqlite"
  python -m experiments.compare_channels "$out" xrag span_offline
  python -m experiments.compare_channels "$out" pisco span_offline
  python -m experiments.offline_results "$out"
done
```

To recompute the statistics from saved predictions, run `python -m experiments.offline_results` and `python -m experiments.offline_results results/span_offline/entities`. The two indexes are separate. See [benchmark commands](../../README.md#span-offline) for normal use.

Optional retraining requires the five benchmark databases for passage exclusion. The head uses layer normalization, a 128-unit GELU layer with dropout 0.2 and a binary output. Optimization uses weighted binary cross-entropy (positive weight 12), AdamW at 0.001, four epochs and seed 42. A new classifier requires a new index.

```bash
curl -fL https://s3.us-east-2.amazonaws.com/mrqa/release/v2/train/NaturalQuestionsShort.jsonl.gz -o /tmp/nq_train.gz
echo 'e27d27bf7c49eb5ead43cef3f41de6be  /tmp/nq_train.gz' | md5sum -c -
python -m experiments.train_salience /tmp/nq_train.gz --output /tmp/salience.safetensors
python -m experiments.index_spans --weights /tmp/salience.safetensors --index /tmp/retrained.sqlite
```

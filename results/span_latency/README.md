# Online cost of the span side channel

The lexical budget and the selection cost answer different questions. On the [four NQ samples](../nq_comparison/README.md), the span channel added **8.51 decoder tokens** per query, including the label and separator. Producing those tokens required a separate pass over the question and original text. This requires access to the passage at query time even if its soft representation has already been cached.

## Reader cost

| Questions per batch | Batches | Mean batch time | Median | p95 | Throughput | Peak allocated GPU memory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,200 | 48.87 ms | 48.80 ms | 50.23 ms | 20.46 queries/s | 892 MiB |
| 8 | 150 | 64.98 ms | 60.49 ms | 90.81 ms | 123.12 queries/s | 1,241 MiB |

An eight-query batch took 64.98 ms on average, with an amortized compute time of 8.12 ms per query. A request still waits for the batch, plus any time spent forming it. The model and tokenizers were initialized once before warm-up. Initialization from the local cache took 5.60 s in this run, excluding imports and initial CUDA setup. The reader's resident allocation was 828 MiB. Peak memory is the PyTorch peak allocated tensor memory including the resident weights, measured separately at each batch size.

The reader is the frozen 434,014,210-parameter DeBERTa-v3-large checkpoint. Runs used FP16 on one Tesla V100 PCIe 16 GB with four PyTorch CPU threads. The 400 question–passage pairs comprise 100 per NQ experiment and include repeated source questions under substitutions. All fit in one reader window each, with 134.9 tokens on average (range 23–399, including the question and special tokens). Longer passages may require multiple windows. Multiple retrieved documents would also increase the work.

Each batch size had 20 warm-up batches and three measured shuffled passes over the sample. Timings use a wall clock synchronized with CUDA at both boundaries. They cover joining text, tokenization, data transfer, the forward pass, span search, extraction and the Mistral token-budget check, including empty selections. Every output matched the original saved span. The reader was kept in memory and each selection was computed anew.

[Reader summary](reader.csv) · [Per-batch timings](reader_batches.csv) · [Environment and model revision](reader.json)

## Measuring the effect on response latency

The benchmark uses a single request at a time, starting from the question, passage text and precomputed soft embeddings in host memory. It stops after one generated token has been transferred to the CPU and decoded to text. This is a local time-to-first-token proxy. It excludes retrieval, network and queueing delays, model startup, soft compression and subsequent generated tokens. A generated token may be a special token or whitespace. The normal accuracy runs use a 64-token generation cap.

Both the reader and the decoder stay loaded across all conditions, including controls. Each condition gets ten warm-up requests. The same 400 pairs are evaluated once per condition with randomized question order and randomized condition order within question. Each question keeps the same soft embeddings. The two NER baselines use saved text, so their extraction cost belongs to offline indexing under this deployment assumption. The cached-span row is a diagnostic control that reuses the query-specific result. It cannot generally be precomputed for unseen queries.

Report three quantities using paired differences in arithmetic mean milliseconds.

- **Online span minus no channel** measures the total added first-token cost.
- **Online span minus cached span** isolates the added online extraction work for an identical decoder prompt.
- **Cached span minus no channel** estimates the prompt-length and formatting effect. Small differences can be timing noise.

| Model | Channel | NQ accuracy | Added tokens | Mean ms | p50 ms | p95 ms | Added mean ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PISCO | None | 53.50% | 0 | 88.39 | 88.15 | 89.85 | — |
| PISCO | Cached GLiNER | 77.50% | 69.97 | 90.90 | 89.78 | 96.90 | 2.51 |
| PISCO | Cached spaCy | 74.75% | 77.84 | 92.40 | 89.95 | 101.44 | 4.01 |
| PISCO | Cached span control | — | 8.51 | 88.51 | 88.37 | 89.89 | 0.11 |
| PISCO | Online span | 80.00% | 8.51 | 137.93 | 137.41 | 141.35 | 49.54 |
| xRAG | None | 19.75% | 0 | 52.42 | 51.65 | 55.17 | — |
| xRAG | Cached GLiNER | 57.50% | 70.99 | 65.70 | 68.43 | 75.82 | 13.28 |
| xRAG | Cached spaCy | 57.50% | 78.85 | 67.74 | 69.16 | 80.11 | 15.32 |
| xRAG | Cached span control | — | 8.51 | 56.13 | 52.19 | 68.66 | 3.72 |
| xRAG | Online span | 64.75% | 8.51 | 106.84 | 103.50 | 118.46 | 54.42 |

Accuracy and lexical costs come from the separate [matched NQ accuracy runs](../nq_comparison/summary.csv). The 400 rows represent 163 distinct source question IDs. The batch-one reader in both timing trials reproduced the spans used in those runs. Mean latency increased by 56.0% for PISCO and 103.8% for xRAG relative to no channel. These percentages apply only to the one-token measurement. The difference between online extraction and cached spans was 49.43 ms for PISCO and 50.71 ms for xRAG. The average prompt-only differences were 0.11 ms and 3.72 ms, respectively. Total joint peak allocations were 14,931 MiB and 14,821 MiB. The reader remained resident for all controls, so these joint peaks do not measure memory in a dedicated no-reader deployment.

For an offline comparison, separately report preprocessing time per indexed passage and bytes stored. If a passage is reused for Q queries, divide its preprocessing work by Q for an amortized compute comparison. A previously unseen question still needs online span selection. Offline indexing and passage fetching are outside these timing trials. The results describe one warm GPU and one software stack. They do not measure total response latency at the usual answer length, a cold deployment or a multi-document retrieval workload.

[Thesis table](overhead.tex) · [Numeric comparison](comparison.csv) · [PISCO pairs](pisco_pairs_ms.csv) · [xRAG pairs](xrag_pairs_ms.csv)

## Reproduction

Run from the repository root with locally cached models, an idle GPU, the benchmark data and the saved span study and NQ comparison files. Use an unused output path. Each script saves new timing files and refuses to overwrite an existing file.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
out=$(mktemp -d)
.venv/bin/python -m experiments.span_latency --output "$out"
.venv/bin/python -m experiments.span_first_token pisco --output "$out"
.venv/bin/python -m experiments.span_first_token xrag --output "$out"
```

The timing scripts produce the per-model and reader CSV and JSON files. The combined table joins these summaries with the earlier NQ accuracy results.

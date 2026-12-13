# Entity benchmarks

Run the benchmark from the repository root with the project environment. Use the command-line arguments to select the model, dataset, benchmark, and optional lexical side channel.

```bash
.venv/bin/python run_benchmark.py --help
```

## Arguments

| Argument | Accepted values | Default |
| --- | --- | --- |
| `--model` or `--model-name` | `mistral`, `pisco`, `xrag` | `mistral` |
| `--dataset` | `squad`, `nq` | `squad` |
| `--experiment` or `--experiment-name` | `entity-centric-benchmark`, `popularity-substitution-benchmark`, `imaginary-substitution-benchmark` | `imaginary-substitution-benchmark` |
| `--side-channel` or `--side-channel-method` | `none`, `spacy_lsc`, `gliner_lsc`, `lingua_lsc` | `none` |
| `--context-mode` | `passage`, `side-channel-only`, `closed-book` | `passage` |
| `--side-channel-rate` | A fraction greater than 0 and at most 1, only with `lingua_lsc` | `0.25` when Lingua is selected |
| `--limit` | Positive integer | All eligible entries |
| `--output-db` | Path to the SQLite results file | Generated path under `results/<dataset>/` |
| `--continue` | Resume the selected results database | Off |

The entity-centric benchmark uses original questions and passages. Popularity substitution evaluates real replacement names across popularity bins. Imaginary substitution evaluates fictional replacement names.

The runner prepends side-channel text to the question and supplies the passage through the selected model's usual context input. spaCy and GLiNER provide entity lists. LLMLingua-2 supplies compressed passage text. Its rate is a target retention fraction, so `0.33` requests roughly one-third of the input tokens.

## Examples

Run the full-text Mistral baseline on the original SQuAD entity-centric questions.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset squad --experiment entity-centric-benchmark
```

Run PISCO on NQ popularity substitutions with a GLiNER entity list.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment popularity-substitution-benchmark \
  --side-channel gliner_lsc
```

Run xRAG on SQuAD imaginary substitutions with LLMLingua-2 at 33% target retention.

```bash
.venv/bin/python run_benchmark.py \
  --model xrag --dataset squad --experiment imaginary-substitution-benchmark \
  --side-channel lingua_lsc --side-channel-rate 0.33
```

Run a quick smoke test with up to 10 new entries.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment popularity-substitution-benchmark \
  --side-channel lingua_lsc --side-channel-rate 0.1 --limit 10 \
  --output-db results/nq/side_channels/lingua_lsc/rate_0.1/pisco_popularity_substitution_smoke.sqlite
```

The limit counts entries processed in this invocation. In the popularity benchmark, each question–popularity-bin pair counts as one entry.

Run Mistral with only LLMLingua-2 text as context. The source passage is used to generate the side channel, and the original question goes to Mistral unchanged. Results go in a `side_channel_only/` subfolder. Pass the same `--context-mode` when evaluating.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset nq --experiment popularity-substitution-benchmark \
  --side-channel lingua_lsc --side-channel-rate 0.2 --context-mode side-channel-only
```

Run a closed-book benchmark with Mistral. Mistral receives the benchmark question and a brief answer instruction. Closed-book mode requires `--side-channel none` (the default) and saves results under `results/nq/closed_book/` or `results/squad/closed_book/`.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset nq --experiment entity-centric-benchmark --context-mode closed-book
.venv/bin/python run_evaluation.py \
  --dataset nq --experiment entity-centric-benchmark --context-mode closed-book
```

## Results

The runner writes SQLite databases under `results/<dataset>/baseline/` when no side channel is selected and under `results/<dataset>/side_channels/<method>/` otherwise. Lingua adds a `rate_<rate>/` subfolder. The xRAG example writes `results/squad/side_channels/lingua_lsc/rate_0.33/xrag_imaginary_substitution_benchmark_results.sqlite`. Use `--output-db` to choose a different location. The runner creates a new file by default. To resume, rerun with the same configuration and add `--continue`. If the first run used `--output-db`, pass the same path again.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment popularity-substitution-benchmark \
  --side-channel lingua_lsc --side-channel-rate 0.1 --continue
```

The runner skips entries already saved, and `--limit` counts only new entries. For popularity substitutions, each bin is tracked independently. Input benchmark databases are opened read-only.

Mistral uses fp16, SDPA, and a 64-token answer cap. It sorts prompts by token count and batches up to eight, with a limit of four when an input has at least ten passages or 1,000 prompt tokens. If a batch runs out of GPU memory, Mistral retries its prompts individually. Use a new `--output-db` when rerunning a legacy Mistral benchmark so the results use one inference configuration.

PISCO uses fp16, SDPA, separate encoder and decoder adapters, and a 64-token answer cap. It compresses each distinct passage once per invocation in batches of eight. It then groups questions by passage count and uses batches of up to 64 questions for one to four passages, 32 for five to ten, and 16 for more than ten. If an answer batch runs out of GPU memory, PISCO halves its size, rounding up, and keeps the lower limit for that passage-count group. Compression batches that run out of memory are retried one passage at a time. Use a new `--output-db` when rerunning a legacy PISCO benchmark.

xRAG uses fp16, SDPA, and a 64-token answer cap. It compresses each distinct passage once per invocation in batches of up to 16, then releases the retriever before loading the decoder. It sorts prompts by token count and left-pads batches of up to 32 questions. Both stages halve the batch size when they run out of GPU memory. Use a new `--output-db` when rerunning a legacy xRAG benchmark.

## Evaluate saved results

Run all available baselines with `.venv/bin/python run_evaluation.py`. Use the same model, dataset, experiment, and side-channel flags to narrow the report.

```bash
.venv/bin/python run_evaluation.py \
  --model pisco --dataset nq --experiment popularity-substitution-benchmark \
  --side-channel lingua_lsc --side-channel-rate 0.2 --limit 10
```

For a custom output file, pass its path with `--results-db` and specify the model, dataset, and experiment. Evaluation opens results read-only. For substitution runs, it reports original accuracy on matching question IDs when entity-centric results exist for the same configuration.

Use `--limit N` to evaluate the first N saved rows in insertion order, per results database. Within each benchmark invocation, Mistral and xRAG save rows in prompt-length order, and PISCO saves rows in passage-count order. To evaluate the first N eligible entries from the source benchmark, set `--limit N` when starting the benchmark, then evaluate the whole results database. The evaluation limit applies before grouping by answer type or popularity bin.

### Entity-centric benchmark without QID enforcement

Use `--experiment entity-centric-benchmark --qid-policy not-enforced` to select the corresponding `*_entity_benchmark_apple_not_enforced.sqlite` dataset. The default policy is `enforced`. Results for the new variant go under `results/<dataset>/qid_not_enforced/`, with the usual baseline and side-channel subfolders.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment entity-centric-benchmark --qid-policy not-enforced
.venv/bin/python run_evaluation.py \
  --model pisco --dataset nq --experiment entity-centric-benchmark --qid-policy not-enforced
```

The evaluator reports accuracy by answer type and splits person, organization, and location answers by QID availability.

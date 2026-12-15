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
| `--experiment` or `--experiment-name` | `entity_centric_benchmark`, `fictional_all`, `fictional_answer`, `real_answer` | `entity_centric_benchmark` |
| `--side-channel` or `--side-channel-method` | `none`, `spacy_lsc`, `gliner_lsc`, `lingua_lsc`, `span_lsc`, `span_offline` | `none` |
| `--context-mode` | `passage`, `side-channel-only`, `closed-book` | `passage` |
| `--side-channel-rate` | A fraction greater than 0 and at most 1, only with `lingua_lsc` | `0.25` when Lingua is selected |
| `--side-channel-budget` | Positive integer with `span_lsc` or `span_offline` | `14` online, `64` offline |
| `--side-channel-index` | Prebuilt SQLite index for `span_offline` | `results/span_offline/index.sqlite` |
| `--limit` | Positive integer | All eligible entries |
| `--output-db` | Path to the SQLite results file | Generated path under `results/<dataset>/` |
| `--continue` | Resume the selected results database | Off |

The entity-centric benchmark uses the validated original triplets. `fictional_all` replaces all mapped entities with fictional entities. `fictional_answer` replaces only the answer entity with a fictional entity, and `real_answer` replaces it with a real entity. These three experiments read `dataset_augmentation/data/<dataset>_<experiment>.sqlite`. The supplied augmentation files are for `nq`.

The runner supplies the passage through the selected model's usual context input. The passage-only channels prepend their text to the question. spaCy and GLiNER provide entity lists. LLMLingua-2 supplies compressed passage text. Its rate is a target retention fraction, so `0.33` requests roughly one-third of the input tokens.

### SPAN Offline

`span_offline` selects short, verbatim excerpts using only the passage. A small classifier trained on answer spans estimates which words are likely to be useful across possible questions. The indexer groups these words into phrases, retains nearby clues and stores them in passage order. PISCO and xRAG reuse the same text. In Mistral's `side-channel-only` mode the stored text is the entire context.

```bash
# Index the four NQ experiments and original SQuAD once. Reruns skip existing passages.
.venv/bin/python -m experiments.index_spans
.venv/bin/python run_benchmark.py --dataset nq --experiment fictional_answer \
  --model pisco --side-channel span_offline
.venv/bin/python run_evaluation.py --dataset nq --experiment fictional_answer \
  --model pisco --side-channel span_offline
```

The default compact variant gave the highest PISCO accuracy in the [paired study](results/span_offline/README.md). The entity-first variant scored highest for xRAG. It reserves space for names and quantities before adding nearby words. Both indexes are provided. To use the second variant, select its index and a separate output file.

```bash
.venv/bin/python -m experiments.index_spans --packing entities --index results/span_offline/entities/index.sqlite
.venv/bin/python run_benchmark.py --dataset nq --experiment fictional_answer \
  --model xrag --side-channel span_offline --side-channel-index results/span_offline/entities/index.sqlite \
  --output-db results/span_offline/entities/xrag_fictional_answer.sqlite
.venv/bin/python run_evaluation.py --dataset nq --experiment fictional_answer \
  --model xrag --side-channel span_offline --results-db results/span_offline/entities/xrag_fictional_answer.sqlite
```

For a single benchmark, pass `--dataset` and `--experiment` to the indexer. For an external collection, use `--jsonl passages.jsonl` with a `context` string per line. A query field is unnecessary. To change the budget, build the index with `--budget N` and pass `--side-channel-budget N` to both benchmark and evaluation. Multiple budgets can coexist in one file. Use `--index PATH` at build time and `--side-channel-index PATH` at inference to select a custom file.

The runner does a read-only lookup by SHA-256 of the original UTF-8 passage and budget before chunking. Missing entries stop the run. Only indexing needs the encoder and the [trained head](lexical_side_channel/salience.safetensors). Retrieval, tokenization and decoder input still have a cost. See the [paired study and training instructions](results/span_offline/README.md).

### One question-aware span

`span_lsc` runs a frozen extractive QA reader on the question and passage. It appends a newline and `Evidence: <span>` to the question. The text is copied from the passage. The selector has no access to the gold answers, answer types, entity mappings or benchmark variants. It sees the question at inference time, so this channel must be computed per question even if several questions share the same compressed passage.

The budget includes the label and separator. If the selected span does not fit, the original question goes to the decoder unchanged. In Mistral's `side-channel-only` mode, the raw span becomes the entire context. New results record the selected text and token cost. Evaluation reports mean and maximum costs.

```bash
.venv/bin/python run_benchmark.py --dataset nq --experiment fictional_answer \
  --model pisco --side-channel span_lsc --side-channel-budget 14
.venv/bin/python run_evaluation.py --dataset nq --experiment fictional_answer \
  --model pisco --side-channel span_lsc --side-channel-budget 14
```

The first run downloads the pinned `deepset/deberta-v3-large-squad2` checkpoint. The reader runs before the answering model and exits to free GPU memory. The added-token budget measures decoder input only. See the [paired comparison](results/span_study/README.md) for costs, accuracy, the direct extraction baseline and reproduction steps.

## Examples

Run the full-text Mistral baseline on the original SQuAD entity-centric questions.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset squad --experiment entity_centric_benchmark
```

Run PISCO on NQ real-answer substitutions with a GLiNER entity list.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment real_answer \
  --side-channel gliner_lsc
```

Run xRAG on NQ fictional substitutions with LLMLingua-2 at 33% target retention.

```bash
.venv/bin/python run_benchmark.py \
  --model xrag --dataset nq --experiment fictional_all \
  --side-channel lingua_lsc --side-channel-rate 0.33
```

Run a quick smoke test with up to 10 new entries.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment real_answer \
  --side-channel lingua_lsc --side-channel-rate 0.1 --limit 10 \
  --output-db results/nq/real_answer/side_channel/pisco_lingua_lsc_rate_0.1_smoke.sqlite
```

Run Mistral with only LLMLingua-2 text as context. The source passage is used to generate the side channel, and the benchmark question goes to Mistral unchanged. The filename includes `_side_channel_only`. Pass the same `--context-mode` when evaluating.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset nq --experiment fictional_answer \
  --side-channel lingua_lsc --side-channel-rate 0.2 --context-mode side-channel-only
```

Run a closed-book benchmark with Mistral. Mistral receives the benchmark question and a brief answer instruction. Closed-book mode requires `--side-channel none` and saves results as `no_side_channel/mistral_closed_book.sqlite` within the experiment folder.

```bash
.venv/bin/python run_benchmark.py \
  --model mistral --dataset nq --experiment entity_centric_benchmark --context-mode closed-book
.venv/bin/python run_evaluation.py \
  --dataset nq --experiment entity_centric_benchmark --context-mode closed-book
```

## Results

The runner writes to `results/<dataset>/<experiment>/no_side_channel/` or `results/<dataset>/<experiment>/side_channel/`. Side-channel filenames include the method, plus the rate for Lingua or the budget for the span channel. The xRAG example writes `results/nq/fictional_all/side_channel/xrag_lingua_lsc_rate_0.33.sqlite`. Use `--output-db` to choose a different location. The runner creates a new file by default. To resume, rerun with the same configuration and add `--continue`. If the first run used `--output-db`, pass the same path again.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment real_answer \
  --side-channel lingua_lsc --side-channel-rate 0.1 --continue
```

The runner skips entries already saved, and `--limit` counts only new entries. Input benchmark databases are opened read-only.

Mistral uses fp16, SDPA, and a 64-token answer cap. It sorts prompts by token count and batches up to eight, with a limit of four when an input has at least ten passages or 1,000 prompt tokens. If a batch runs out of GPU memory, Mistral retries its prompts individually. Use a new `--output-db` when rerunning a legacy Mistral benchmark so the results use one inference configuration.

PISCO uses fp16, SDPA, separate encoder and decoder adapters, and a 64-token answer cap. It compresses each distinct passage once per invocation in batches of eight. It then groups questions by passage count and uses batches of up to 64 questions for one to four passages, 32 for five to ten, and 16 for more than ten. If an answer batch runs out of GPU memory, PISCO halves its size, rounding up, and keeps the lower limit for that passage-count group. Compression batches that run out of memory are retried one passage at a time. Use a new `--output-db` when rerunning a legacy PISCO benchmark.

xRAG uses fp16, SDPA, and a 64-token answer cap. It compresses each distinct passage once per invocation in batches of up to 16, then releases the retriever before loading the decoder. It sorts prompts by token count and left-pads batches of up to 32 questions. Both stages halve the batch size when they run out of GPU memory. Use a new `--output-db` when rerunning a legacy xRAG benchmark.

## Evaluate saved results

Run all available baselines with `.venv/bin/python run_evaluation.py`. Use the same model, dataset, experiment, and side-channel flags to narrow the report.

```bash
.venv/bin/python run_evaluation.py \
  --model pisco --dataset nq --experiment real_answer \
  --side-channel lingua_lsc --side-channel-rate 0.2 --limit 10
```

For a custom output file, pass its path with `--results-db` and specify the model, dataset, and experiment. Evaluation opens results read-only. For substitution runs, it reports original accuracy on matching question IDs when entity-centric results exist for the same configuration.

Use `--limit N` to evaluate the first N saved rows in insertion order, per results database. Within each benchmark invocation, Mistral and xRAG save rows in prompt-length order, and PISCO saves rows in passage-count order. To evaluate the first N eligible entries from the source benchmark, set `--limit N` when starting the benchmark, then evaluate the whole results database. The evaluation limit applies before grouping by answer type.

### Entity-centric benchmark without QID enforcement

Use `--experiment entity_centric_benchmark --qid-policy not-enforced` to select the corresponding `*_entity_benchmark_apple_not_enforced.sqlite` dataset. The default policy is `enforced`. The `not-enforced` policy adds `_qid_not_enforced` to the results filename.

```bash
.venv/bin/python run_benchmark.py \
  --model pisco --dataset nq --experiment entity_centric_benchmark --qid-policy not-enforced
.venv/bin/python run_evaluation.py \
  --model pisco --dataset nq --experiment entity_centric_benchmark --qid-policy not-enforced
```

The evaluator reports accuracy by answer type and splits person, organization, and location answers by QID availability.

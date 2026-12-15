"""Measure the warm online cost of SpanLSC on the matched NQ sample."""
import csv
import json
import random
from argparse import ArgumentParser
from itertools import batched
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import torch
import transformers

from experiments.nq_comparison import nq_rows, key, OUT
from lexical_side_channel.span_lsc import SpanLSC, READER, REVISION, DEFAULT_BUDGET


def timed(call):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    result = call()
    torch.cuda.synchronize()
    return result, (perf_counter_ns() - start) / 1e6


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(times):
    return dict(mean_ms=mean(times), p50_ms=np.median(times), p95_ms=np.percentile(times, 95))


def samples():
    with (OUT / "inputs.jsonl").open() as f:
        reference = {key(r): r["channels"]["span_lsc"] for r in map(json.loads, f)}
    return [{**r, "reference": reference[key(r)]} for r in nq_rows()]


def environment():
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, cpu_threads=torch.get_num_threads(),
                reader=READER, revision=REVISION, budget=DEFAULT_BUDGET)


def benchmark(output, repeats, warmup):
    rows = samples()
    rng = random.Random(42)
    selector, init_ms = timed(SpanLSC)
    metadata = dict(environment(), init_ms=init_ms, repeats=repeats, warmup_batches=warmup,
                    dtype=str(selector.model.dtype), parameters=sum(p.numel() for p in selector.model.parameters()),
                    resident_mib=torch.cuda.memory_allocated() / 2**20)
    # Count the actual reader input windows, including question, overlap and special tokens.
    for row in rows:
        encoded = selector.tokenizer(row["question"].strip().rstrip("?") + "?", row["context"],
                                     truncation="only_second", max_length=512, stride=96,
                                     return_overflowing_tokens=True)
        row["windows"] = len(encoded["input_ids"])
        row["tokens"] = sum(map(len, encoded["input_ids"]))
    metadata.update(mean_reader_tokens=mean(r["tokens"] for r in rows),
                    total_windows=sum(r["windows"] for r in rows),
                    multi_window_queries=sum(r["windows"] > 1 for r in rows))
    print(metadata, flush=True)
    stats, raw = [], []
    for size in (1, 8):
        def measure(batch):
            contexts = [[r["context"]] for r in batch]
            questions = [r["question"] for r in batch]
            return timed(lambda: selector.process_batch(contexts, questions))

        for _ in range(warmup):
            measure(rng.sample(rows, size))
        torch.cuda.reset_peak_memory_stats()
        times = []
        mismatches = 0
        for trial in range(1, repeats + 1):
            order = rows.copy()
            rng.shuffle(order)
            for batch in batched(order, size):
                outputs, elapsed = measure(batch)
                times.append(elapsed)
                mismatches += sum(r["reference"] != s for r, s in zip(batch, outputs, strict=True))
                raw.append(dict(batch_size=size, trial=trial,
                                questions=" ".join(f"{r['experiment']}/{r['id']}" for r in batch),
                                reader_tokens=sum(r["tokens"] for r in batch),
                                windows=sum(r["windows"] for r in batch), batch_ms=elapsed))
            print(f"Batch {size} trial {trial}: {mean(times):.3f} ms/batch so far", flush=True)
        stats.append(dict(batch_size=size, calls=len(times), **describe(times),
                          queries_per_s=1000 * size / mean(times), ms_per_query=mean(times) / size,
                          peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                          different_from_saved=mismatches))
        print(stats[-1], flush=True)

    save_csv(output / "reader_batches.csv", raw)
    save_csv(output / "reader.csv", stats)
    with (output / "reader.json").open("x") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/span_latency"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1:
        parser.error("Use positive repeats and warmup")
    args.output.mkdir(exist_ok=True, parents=True)
    benchmark(args.output, args.repeats, args.warmup)

"""Paired, deterministic comparison on the five validated entity benchmarks."""
import hashlib
import json
from pathlib import Path

from parser import BenchmarkExperiment, QidPolicy
from run_benchmark import load_benchmark_entries


def rank(seed, question_id):
    return hashlib.sha256(f"{seed}:{question_id}".encode()).digest()


def samples(size):
    # Exclude pilot question IDs across *all* NQ variants, including substitutions.
    datasets = [("nq", experiment) for experiment in BenchmarkExperiment]
    datasets.append(("squad", BenchmarkExperiment.ENTITY_CENTRIC))
    groups = {}
    excluded = set()
    for dataset, experiment in datasets:
        entries = load_benchmark_entries(dataset, experiment, QidPolicy.ENFORCED)
        rows = {r["question_id"]: r for r in entries if r["ds"] == dataset}
        if dataset == "nq":
            rows.pop("754", None)
            excluded.update(sorted(rows, key=lambda q: rank("span-dev", q))[:32])
        groups[dataset, experiment] = rows

    for (dataset, experiment), rows in groups.items():
        ids = rows.keys() - excluded if dataset == "nq" else rows.keys()
        if not 1 <= size <= len(ids):
            raise ValueError(f"Sample size must be in [1, {len(ids)}] for {dataset} {experiment.value}")
        for qid in sorted(ids, key=lambda q: rank("span-test", q))[:size]:
            row = rows[qid]
            yield {
                "dataset": dataset, "experiment": experiment.value, "id": qid,
                "question": row["ds_question"], "answers": row["ds_answers"],
                "context": row.get("context") or row["ds_context"],
            }


def prepare(directory, size, method):
    from models.PISCO.context_chunker import get_context_chunks
    from lexical_side_channel.lsc import LexicalSideChannelBaseline, get_lexical_side_channel_method

    directory.mkdir(parents=True, exist_ok=True)
    name, _, rate = method.partition("@")
    selector = get_lexical_side_channel_method(
        LexicalSideChannelBaseline(name), rate=float(rate) if rate else None,
    )
    cache = {}
    with (directory / f"{method}.jsonl").open("x") as file:
        for i, row in enumerate(samples(size)):
            for model, chunk_size in [("pisco", 128), ("xrag", 175)]:
                chunks = get_context_chunks(row["context"], chunk_size=chunk_size)
                key = tuple(chunks) if rate else " ".join(chunks)
                if key not in cache:
                    cache[key] = selector.process(chunks)
                row[model] = cache[key]
            print(json.dumps(row), file=file, flush=True)
            if i % 25 == 0:
                print(i, flush=True)


def prepare_span(directory, size):
    from lexical_side_channel.span_lsc import SpanLSC
    from models.PISCO.context_chunker import get_context_chunks

    directory.mkdir(parents=True, exist_ok=True)
    rows = list(samples(size))
    selector = SpanLSC()
    for model, chunk_size in [("pisco", 128), ("xrag", 175)]:
        contexts = [get_context_chunks(row["context"], chunk_size=chunk_size) for row in rows]
        outputs = selector.process_batch(contexts, [row["question"] for row in rows])
        for row, output in zip(rows, outputs, strict=True):
            row[model] = output
    with (directory / "span_lsc.jsonl").open("x") as file:
        for row in rows:
            print(json.dumps(row), file=file)


def run(directory, size, model, methods):
    from corpus.types import Dataset, Triplet
    from metrics.exact_match import compute_exact_match
    from models.model import Model, get_model
    from models.PISCO.context_chunker import get_context_chunks
    from run_benchmark import model_question
    from lexical_side_channel.tokens import decoder_tokenizer, extra_tokens

    tokenizer = decoder_tokenizer(Model(model))
    rows = list(samples(size))
    contexts = [get_context_chunks(row["context"], chunk_size=175 if model == "xrag" else 128)
                for row in rows]
    jobs = []
    for method in methods:
        # Keep the prompt and number of soft tokens fixed in the empty-passage control.
        selector = "span_lsc" if method == "span_empty" else method
        if method == "none":
            spans = [""] * len(rows)
        elif method == "span_offline":
            from lexical_side_channel.span_offline import lookup
            spans, _ = lookup((row["context"] for row in rows), path=directory / "index.sqlite")
        else:
            with (directory / f"{selector}.jsonl").open() as file:
                spans = []
                for row, line in zip(rows, file, strict=True):
                    saved = json.loads(line)
                    if any(saved[key] != value for key, value in row.items()):
                        raise ValueError(f"Stale {method} cache for {row['id']}")
                    spans.append(saved[model])
        for row, context, span in zip(rows, contexts, spans, strict=True):
            question = row["question"]
            prompt = model_question({"ds_question": question, "experiment_specific": {
                "lexical_side_channel_method": selector.partition("@")[0],
                "lexical_side_channel_output": span,
            }})
            # Include every added delimiter and label, accounting for token merges.
            cost = extra_tokens(tokenizer, Model(model), question, prompt)
            if method == "span_empty":
                context = [""] * len(context)
            triplet = Triplet(Dataset(row["dataset"]), row["id"], context, prompt, None)
            jobs.append((triplet, row, method, cost, span))
    # Batch different channels together so they share the exact same soft embeddings.
    jobs.sort(key=lambda job: len(job[0].question))
    path = directory / f"{model}-{'-'.join(methods)}.jsonl"
    with path.open("x") as file:
        reader = get_model(Model(model))
        for count, (i, answer) in enumerate(reader.iter_batch_answers([job[0] for job in jobs]), 1):
            _, row, method, cost, span = jobs[i]
            result = {
                "dataset": row["dataset"], "experiment": row["experiment"], "id": row["id"],
                "model": model, "method": method, "tokens": cost,
                "channel": span, "output": answer,
                "correct": compute_exact_match(answer, row["answers"]),
                "covered": compute_exact_match(span, row["answers"]),
            }
            print(json.dumps(result), file=file, flush=True)
            if count % 100 == 0:
                print(count, "/", len(jobs), flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("stage", choices=["prepare", "pisco", "xrag"])
    cli.add_argument("methods", nargs="+", choices=[
        "none", "span_lsc", "span_offline", "span_empty", "spacy_lsc", "gliner_lsc", "lingua_lsc@0.1", "lingua_lsc@0.04",
    ])
    cli.add_argument("--size", type=int, default=100)
    args = cli.parse_args()
    if args.stage == "prepare":
        for method in dict.fromkeys("span_lsc" if m == "span_empty" else m for m in args.methods):
            if method == "span_lsc":
                prepare_span(args.directory, args.size)
            elif method == "span_offline":
                from experiments.index_spans import index_passages
                index_passages((row["context"] for row in samples(args.size)), args.directory / "index.sqlite")
            elif method != "none":
                prepare(args.directory, args.size, method)
    else:
        run(args.directory, args.size, args.stage, args.methods)

"""Reproduce the NQ comparison on the paired sample from the span study."""
import json
from argparse import ArgumentParser
from pathlib import Path

from experiments.compare_channels import samples
from experiments.summarize_channels import predictions
from metrics.exact_match import compute_exact_match

STUDY = Path("results/span_study")
OUT = Path("results/nq_comparison")
LINGUA = ("lingua_lsc@0.04", "lingua_lsc@0.1", "lingua_lsc@0.25")
METHODS = (*LINGUA, "gliner_lsc", "spacy_lsc", "span_lsc")


def nq_rows():
    return [r for r in samples(100) if r["dataset"] == "nq"]


def key(row):
    return row["experiment"], row["id"]


def prepare():
    from lexical_side_channel.lingua.lingua_lsc import LinguaLSC
    from models.PISCO.context_chunker import get_context_chunks

    # For these NQ IDs the space-joined xRAG chunks equal the original text.
    # This permits reusing the three selectors that join chunks with spaces.
    shared = {(key(r), r["method"]): r["channel"] for r in predictions(STUDY)
              if r["dataset"] == "nq" and r["model"] == "xrag" and r["method"] in METHODS}
    selector = LinguaLSC()
    cache = {}
    with (OUT / "inputs.jsonl").open("x") as file:
        for i, row in enumerate(nq_rows(), 1):
            text = row["context"]
            xrag = get_context_chunks(text, chunk_size=175)
            if " ".join(xrag) != text:
                raise ValueError(f"Cannot reuse xRAG text for {key(row)}")
            # Lingua preserves chunk separators, so compress Mistral's unchunked text directly.
            channels = {m: shared[key(row), m] for m in METHODS if m not in LINGUA}
            pisco = get_context_chunks(text, chunk_size=128)
            for method in LINGUA:
                selector.rate = float(method.split("@")[1])
                sources = {"mistral": [text]}
                if method == LINGUA[-1]:
                    sources.update(pisco=pisco, xrag=xrag)
                for model, chunks in sources.items():
                    cache_key = (selector.rate, tuple(chunks))
                    if cache_key not in cache:
                        cache[cache_key] = selector.process(chunks)
                    channels[method if model == "mistral" else model] = cache[cache_key]
            print(json.dumps({"experiment": row["experiment"], "id": row["id"], "channels": channels}),
                  file=file, flush=True)
            if i % 50 == 0:
                print(i, "prepared", flush=True)


def run(model):
    from corpus.types import Dataset, Triplet
    from lexical_side_channel.tokens import decoder_tokenizer, extra_tokens
    from models.model import Model, get_model
    if model != "mistral":
        from models.PISCO.context_chunker import get_context_chunks

    tokenizer = decoder_tokenizer(Model(model))
    jobs = []
    with (OUT / "inputs.jsonl").open() as file:
        for row, line in zip(nq_rows(), file, strict=True):
            inp = json.loads(line)
            if key(row) != key(inp):
                raise ValueError("Mismatched question IDs")
            for method in METHODS if model == "mistral" else [LINGUA[-1]]:
                q = row["question"]
                if model == "mistral":
                    channel = inp["channels"][method]
                    context = [channel]
                    prompt = q
                    cost = len(tokenizer.encode(channel, add_special_tokens=False))
                else:
                    channel = inp["channels"][model]
                    context = get_context_chunks(row["context"], chunk_size=128 if model == "pisco" else 175)
                    prompt = f"{channel} {q}" if channel else q
                    cost = extra_tokens(tokenizer, Model(model), q, prompt)
                triplet = Triplet(Dataset.NQ, row["id"], context, prompt, None)
                jobs.append((triplet, row, method, channel, cost))

    output = OUT / f"{model}.jsonl"
    with output.open("x") as file:
        reader = get_model(Model(model))
        for count, (i, answer) in enumerate(reader.iter_batch_answers([job[0] for job in jobs]), 1):
            _, row, method, channel, cost = jobs[i]
            result = {
                "dataset": "nq", "experiment": row["experiment"], "id": row["id"], "model": model,
                "mode": "side-channel-only" if model == "mistral" else "passage",
                "method": method, "tokens": cost, "channel": channel, "output": answer,
                "correct": compute_exact_match(answer, row["answers"]),
            }
            print(json.dumps(result), file=file, flush=True)
            if count % 100 == 0:
                print(count, "/", len(jobs), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "mistral", "pisco", "xrag"])
    cli.add_argument("--directory", type=Path, default=OUT)
    args = cli.parse_args()
    OUT = args.directory
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "prepare":
        prepare()
    else:
        run(args.stage)

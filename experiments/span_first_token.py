"""Paired batch-one latency through one generated token, with precompressed passages."""
import json
import random
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch

from corpus.types import Dataset, Triplet
from experiments.nq_comparison import STUDY, key
from experiments.span_latency import samples, timed, save_csv, environment, describe
from experiments.summarize_channels import predictions
from lexical_side_channel.span_lsc import SpanLSC, with_span
from models.model import Model, get_model


def xrag_generator(model):
    # xRAG's batch runner normally loads a new decoder per invocation. Keep it
    # resident for the full trial and use the same prompt and generation settings.
    from models.xRAG.xrag_model import XMistralForCausalLM, XRAG_TOKEN, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model.xrag_name, padding_side="left",
                                              add_eos_token=False, use_fast=False)
    decoder = XMistralForCausalLM.from_pretrained(
        model.xrag_name, dtype=model.dtype, attn_implementation=model.ATTN_IMPLEMENTATION,
    ).to(model.device).eval()
    decoder.set_xrag_token_id(tokenizer.convert_tokens_to_ids(XRAG_TOKEN))

    @torch.inference_mode()
    def generate(triplet, embeddings):
        inputs = tokenizer(model._prompt(triplet), return_tensors="pt").to(model.device)
        outputs = decoder.generate(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            retrieval_embeds=torch.stack(embeddings).to(model.device, dtype=model.dtype),
            max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.batch_decode(outputs.cpu(), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0].strip()

    return generate


def benchmark(name, output):
    from models.PISCO.context_chunker import get_context_chunks

    rows = samples()
    trips = [Triplet(Dataset.NQ, r["id"], get_context_chunks(r["context"], 128 if name == "pisco" else 175),
                     r["question"], None) for r in rows]
    # Compare against both passage-only NER baselines with cached channel text.
    cached = {(key(r), r["method"]): r["channel"] for r in predictions(STUDY)
              if r["dataset"] == "nq" and r["model"] == name and r["method"] in ("gliner_lsc", "spacy_lsc")}
    model = get_model(Model(name))
    embeddings = model._compress_contexts(trips)
    if name == "pisco":
        def generate(triplet, context):
            return model._generate([(triplet.question, context)], max_new_tokens=1)[0]
    else:
        generate = xrag_generator(model)
    torch.cuda.empty_cache()
    info = environment()
    info["decoder_mib"] = torch.cuda.memory_allocated() / 2**20
    reader = SpanLSC()
    info["joint_resident_mib"] = torch.cuda.memory_allocated() / 2**20
    print(info, flush=True)

    # Recompute batch-one spans outside the trial to make the cached control
    # text-identical even if batching changes which span gets selected.
    spans = [reader.process(t.context, t.question) for t in trips]
    info["different_from_saved"] = sum(s != r["reference"] for s, r in zip(spans, rows, strict=True))
    conditions = ["none", "gliner_lsc", "spacy_lsc", "cached_span", "online_span"]

    def request(i, condition):
        t = trips[i]
        q = t.question
        if condition in ("online_span", "cached_span"):
            span = reader.process(t.context, q) if condition == "online_span" else spans[i]
            q = with_span(q, span)
            if span != spans[i]:
                raise ValueError("Span changed between cached and online trials")
        elif condition != "none":
            text = cached[key(rows[i]), condition]
            if text:
                q = f"{text} {q}"
        return generate(replace(t, question=q), embeddings[i])

    rng = random.Random(42)
    for i in rng.sample(range(len(rows)), 10):
        for condition in conditions:
            request(i, condition)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for n, i in enumerate(rng.sample(range(len(rows)), len(rows)), 1):
        times = {}
        for condition in rng.sample(conditions, len(conditions)):
            _, times[condition] = timed(lambda: request(i, condition))
        measurements.append(dict(experiment=rows[i]["experiment"], id=rows[i]["id"],
                                 **{c: times[c] for c in conditions}))
        if n % 50 == 0:
            print(n, "paired queries complete", flush=True)
    info["joint_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    summary = []
    for condition in conditions:
        summary.append(dict(condition=condition, **describe([r[condition] for r in measurements]),
                            delta_vs_none_ms=mean(r[condition] - r["none"] for r in measurements)))
    print(summary, flush=True)
    save_csv(output / f"{name}_pairs_ms.csv", measurements)
    save_csv(output / f"{name}.csv", summary)
    with (output / f"{name}.json").open("x") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["pisco", "xrag"])
    cli.add_argument("--output", type=Path, default=Path("results/span_latency"))
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    benchmark(args.model, args.output)

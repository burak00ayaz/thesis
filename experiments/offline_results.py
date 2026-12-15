"""Recompute the SPAN Offline paired study from saved predictions and reference runs."""
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from experiments.compare_channels import samples
from experiments.summarize_channels import paired_intervals, predictions, summarize, write_table
from lexical_side_channel.span_offline import DEFAULT_BUDGET, lookup
from metrics.exact_match import compute_exact_match


def key(row):
    return row["dataset"], row["experiment"], row["id"]


def report(directory):
    rows = list(samples(100))
    texts, _ = lookup([r["context"] for r in rows], path=directory / "index.sqlite")
    channels = dict(zip(map(key, rows), texts, strict=True))
    answers = {key(r): r["answers"] for r in rows}
    records = [r for r in predictions(Path("results/span_study")) if r["method"] != "span_empty"]
    for row in predictions(directory):
        if (row["method"] != "span_offline" or row["channel"] != channels[key(row)]
                or not 0 <= row["tokens"] <= DEFAULT_BUDGET):
            raise ValueError(f"Stale index or wrong method for {key(row)}")
        records.append(row)
    for r in records:
        if compute_exact_match(r["output"], answers[key(r)]) != r["correct"]:
            raise ValueError(f"Inconsistent labels for {key(r)}")
    if len(records) != 2 * 7 * len(rows):
        raise ValueError("Missing or unexpected predictions")
    write_table(directory / "summary.csv", list(summarize(records, 100)))
    write_table(directory / "intervals.csv", list(paired_intervals(records, target="span_offline")))

    nq = [r for r in records if r["dataset"] == "nq"]
    for model in ["pisco", "xrag"]:
        with Path(f"results/nq_comparison/{model}.jsonl").open() as source:
            for r in map(json.loads, source):
                r["covered"] = compute_exact_match(r["channel"], answers[key(r)])
                nq.append(r)
    list(summarize(nq, 100))  # Verify the NQ-only Lingua 25% predictions are paired.
    comparisons = []
    for subset, data in [("all", records), ("nq", nq)]:
        for model in ["pisco", "xrag"]:
            target = {key(r): r for r in data if r["model"] == model and r["method"] == "span_offline"}
            for method in sorted({r["method"] for r in data}):
                group = [r for r in data if r["method"] == method and r["model"] == model]
                wins = sum(target[key(r)]["correct"] and not r["correct"] for r in group)
                losses = sum(not target[key(r)]["correct"] and r["correct"] for r in group)
                comparisons.append(dict(
                    subset=subset, model=model, method=method, n=len(group),
                    correct=sum(r["correct"] for r in group),
                    accuracy_pct=round(100 * mean(r["correct"] for r in group), 2),
                    mean_tokens=round(mean(r["tokens"] for r in group), 2),
                    offline_wins=wins, offline_losses=losses,
                    offline_gain_pp=round(100 * (wins - losses) / len(group), 2),
                ))
    write_table(directory / "comparison.csv", comparisons)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, nargs="?", default=Path("results/span_offline"))
    report(cli.parse_args().directory)

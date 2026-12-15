"""Summarize paired predictions saved by experiments.compare_channels."""
import csv
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows, size):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["model"], row["dataset"], row["experiment"]
        entries = groups[key][row["method"]]
        if row["id"] in entries:
            raise ValueError(f"Duplicate question {row['id']} in {key}, {row['method']}")
        entries[row["id"]] = row

    methods = {method for group in groups.values() for method in group}
    if not {"span_lsc", "none"} <= methods:
        raise ValueError("Both span_lsc and none are needed to compare predictions")
    for (model, dataset, experiment), group in sorted(groups.items()):
        baseline = group["none"]
        if len(baseline) != size or group.keys() != methods:
            raise ValueError(f"Incomplete results for {model} {dataset} {experiment}")
        for method, entries in sorted(group.items()):
            if entries.keys() != baseline.keys():
                raise ValueError(f"Unpaired questions in {model} {dataset} {experiment} {method}")
            wins = sum(r["correct"] and not baseline[q]["correct"] for q, r in entries.items())
            losses = sum(not r["correct"] and baseline[q]["correct"] for q, r in entries.items())
            yield {
                "model": model, "dataset": dataset, "experiment": experiment, "method": method,
                "n": size, "correct": sum(r["correct"] for r in entries.values()),
                "wins_vs_none": wins, "losses_vs_none": losses,
                "gain_pp": round(100 * (wins - losses) / size, 2),
                "mean_tokens": round(mean(r["tokens"] for r in entries.values()), 2),
                "max_tokens": max(r["tokens"] for r in entries.values()),
                "channel_contains_gold": sum(r["covered"] for r in entries.values()),
                "correct_without_gold_in_channel": sum(r["correct"] and not r["covered"] for r in entries.values()),
                "missed_with_gold_in_channel": sum(not r["correct"] and r["covered"] for r in entries.values()),
            }


def predictions(directory):
    for model in ["pisco", "xrag"]:
        for path in sorted(directory.glob(f"{model}-*.jsonl")):
            with path.open() as file:
                yield from map(json.loads, file)


def replay_cutoffs(rows):
    """Drop whole transmissions from the fixed 14-token run without re-extracting."""
    for model in sorted({r["model"] for r in rows}):
        answers = defaultdict(dict)
        for row in rows:
            if row["model"] == model:
                answers[row["dataset"], row["experiment"], row["id"]][row["method"]] = row
        for cap in range(15):
            chosen = [pair["span_lsc"] if pair["span_lsc"]["tokens"] <= cap else pair["none"]
                      for pair in answers.values()]
            yield {"model": model, "cutoff": cap,
                   "transmissions": sum(r["tokens"] > 0 for r in chosen),
                   "mean_tokens": round(mean(r["tokens"] for r in chosen), 3),
                   "accuracy_pct": round(100 * mean(r["correct"] for r in chosen), 2)}


def paired_intervals(rows, target="span_lsc"):
    """Resample source IDs together with all their substitutions within each dataset."""
    import numpy as np

    for model in sorted({r["model"] for r in rows}):
        scores = defaultdict(dict)
        for row in rows:
            if row["model"] != model:
                continue
            record = scores[row["dataset"], row["id"], row["experiment"]]
            record[row["method"]] = int(row["correct"])
            if target == "span_lsc" and row["method"] == target:
                record["direct"] = int(row["covered"])

        rng = np.random.default_rng(42)
        methods = sorted(set(next(iter(scores.values()))) - {target})
        gains = []
        for dataset in sorted({d for d, _, _ in scores}):
            ids = sorted({q for d, q, _ in scores if d == dataset})
            count = len(ids)
            weights = rng.multinomial(count, np.full(count, 1 / count), size=10_000)
            for experiment in sorted({e for d, _, e in scores if d == dataset}):
                indices = [i for i, q in enumerate(ids) if (dataset, q, experiment) in scores]
                values = [scores[dataset, ids[i], experiment] for i in indices]
                delta = np.array([[v[target] - v[m] for m in methods] for v in values])
                sample = weights[:, indices]
                # Append the equally weighted observed gain as the last row.
                sample = np.vstack([sample, np.ones(len(indices), dtype=int)])
                # Ignore draws with no sampled IDs in this group (possible on tiny pilots).
                totals = sample.sum(axis=1, keepdims=True)
                gains.append((sample @ delta) / np.where(totals, totals, np.nan))
        averages = 100 * np.mean(gains, axis=0)
        for method, observed, draws in zip(methods, averages[-1], averages[:-1].T):
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            yield {"model": model, "reference": method, "gain_pp": round(observed, 2),
                   "lower_95": round(low, 2), "upper_95": round(high, 2)}


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--size", type=int, default=100)
    args = cli.parse_args()
    rows = list(predictions(args.directory))
    write_table(args.directory / "summary.csv", list(summarize(rows, args.size)))
    write_table(args.directory / "replay.csv", list(replay_cutoffs(rows)))
    write_table(args.directory / "intervals.csv", list(paired_intervals(rows)))

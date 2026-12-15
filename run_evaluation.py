from collections import defaultdict
from sqlite3 import DatabaseError

from models.model import Model
from parser import BenchmarkExperiment, QidPolicy, parse_args
from results_db.benchmark_paths import benchmark_results_path
from results_db.new_db import ExperimentResultsDatabase


def print_accuracy(label, entries):
    total = len(entries)
    correct = sum(entry["answer_in_output"] for entry in entries)
    score = f"{correct / total:.2%}" if total else "N/A"
    print(f"{label}: {correct}/{total} ({score})")


def evaluate(path, experiment, original_path, limit=None, *, qid_policy=QidPolicy.ENFORCED):
    entries = ExperimentResultsDatabase(path, read_only=True).get_all_entries()
    if limit is not None:
        entries = entries[:limit]
    print(f"\n{path}")
    costs = [row["experiment_specific"].get("lexical_side_channel_tokens") for row in entries]
    if costs and all(cost is not None for cost in costs):
        print(f"Side-channel tokens per question: mean {sum(costs) / len(costs):.2f}, max {max(costs)}")
    if experiment == BenchmarkExperiment.ENTITY_CENTRIC:
        print_accuracy("General accuracy", entries)
        by_type = defaultdict(list)
        for entry in entries:
            by_type[entry["entity_info"]["answer_type"]].append(entry)
        for answer_type, group in sorted(by_type.items()):
            print_accuracy(f"Accuracy for {answer_type}", group)
            if qid_policy == QidPolicy.NOT_ENFORCED and answer_type in {"LOCATION", "ORGANIZATION", "PERSON"}:
                linked = [entry for entry in group if entry["entity_info"]["ent_qid"]]
                unlinked = [entry for entry in group if not entry["entity_info"]["ent_qid"]]
                print_accuracy("  QID assigned", linked)
                print_accuracy("  No QID assigned", unlinked)
        return

    if any(entry["experiment_specific"].get("experiment") != experiment.value for entry in entries):
        raise ValueError(f"Expected {experiment.value} results")
    print_accuracy(f"{experiment.value} accuracy", entries)
    question_ids = {entry["question_id"] for entry in entries}

    if not original_path.is_file():
        print(f"Original accuracy unavailable. Missing {original_path}")
        return
    originals = ExperimentResultsDatabase(original_path, read_only=True).get_all_entries()
    matched = [entry for entry in originals if entry["question_id"] in question_ids]
    print_accuracy(f"Original accuracy ({len(matched)}/{len(question_ids)} questions matched)", matched)


def main():
    args = parse_args(evaluation=True)
    found = False
    for dataset in ([args.dataset] if args.dataset else ("squad", "nq")):
        for experiment in ([args.experiment] if args.experiment else BenchmarkExperiment):
            for model in ([args.model] if args.model else Model):
                path = args.results_db or benchmark_results_path(
                    dataset, model, experiment, args.side_channel, args.side_channel_rate,
                    budget=args.side_channel_budget, context_mode=args.context_mode, qid_policy=args.qid_policy,
                )
                if not path.is_file():
                    continue
                found = True
                original_path = benchmark_results_path(
                    dataset, model, BenchmarkExperiment.ENTITY_CENTRIC,
                    args.side_channel, args.side_channel_rate,
                    budget=args.side_channel_budget, context_mode=args.context_mode, qid_policy=args.qid_policy,
                )
                try:
                    evaluate(path, experiment, original_path, limit=args.limit, qid_policy=args.qid_policy)
                except (DatabaseError, KeyError, ValueError) as error:
                    raise SystemExit(f"Cannot evaluate {path}: {error}") from None
    if not found:
        raise SystemExit(f"No results database found. Last path checked: {path}")


if __name__ == "__main__":
    main()

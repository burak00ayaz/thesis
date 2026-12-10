"""Verify saved imaginary QA triplets with OpenRouter Decisions."""

import json
from argparse import ArgumentParser
from pathlib import Path

from requests import RequestException

from entity_benchmark.db import ImaginarySubstitutedBenchmarkDatabase
from dataset_augmentation.decisions_api import verify_mapping
from dataset_augmentation.outputs import (
    DATA_DIR,
    load_accepted_mappings,
    mappings_path,
    substituted_path,
)
from dataset_augmentation.substitution import substitute_triplet


def verify_triplet(row, imaginary):
    original = {
        "context": row["context"],
        "question": row["question"],
        "answers": json.loads(row["answers"]),
    }
    mappings = json.loads(row["entity_mappings"])
    if substitute_triplet(original, mappings) != imaginary:
        raise ValueError("The saved imaginary triplet differs from the current source mapping.")
    entities = [{**mapping, "occurrences": []} for mapping in mappings]
    return verify_mapping(original, imaginary, entities)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument("--input-db", type=Path, help="Combined substituted benchmark database.")
    parser.add_argument("--mappings-db", type=Path, help="Combined mappings database.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    input_db = args.input_db or substituted_path(args.dataset, "fictional_all")
    output = args.output or DATA_DIR / f"{args.dataset}_verification.jsonl"
    by_question = load_accepted_mappings(args.mappings_db or mappings_path(args.dataset), args.dataset)
    db = ImaginarySubstitutedBenchmarkDatabase(input_db, read_only=True)
    entries = [
        entry for entry in db.get_all_entries()
        if entry["ds"] == args.dataset and entry["variant"] == "imaginary"
    ][:args.limit]

    print(f"Loaded {len(entries)} imaginary triplets for {args.dataset}.", flush=True)
    verified = 0
    try:
        handle = output.open("x", encoding="utf-8")
    except FileExistsError:
        parser.error(f"Verification output already exists: {output}. Choose a new --output.")
    with handle:
        for index, entry in enumerate(entries, start=1):
            question_id = entry["question_id"]
            imaginary = {
                "context": entry["context"], "question": entry["ds_question"], "answers": entry["ds_answers"],
            }
            print(f"[{index}/{len(entries)}] Verifying question {question_id}.", flush=True)
            result = {"dataset": args.dataset, "question_id": question_id}
            try:
                row = by_question.get(question_id)
                if row is None:
                    raise ValueError("No source mapping was found.")
                result.update(verification=verify_triplet(row, imaginary), status="verified")
                verified += 1
            except (RequestException, ValueError, KeyError, TypeError, RuntimeError) as error:
                result.update(status="failed", error=str(error))
                print(f"  Failed: {error}", flush=True)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
    print(f"Received Decisions results for {verified}/{len(entries)} triplets.")
    print(f"Verification results: {output}")


if __name__ == "__main__":
    main()

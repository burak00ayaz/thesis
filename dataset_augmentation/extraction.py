"""Build fictional_all and fictional_answer arms from one mapping per QA triplet."""

import json
from argparse import ArgumentParser, BooleanOptionalAction
from collections import Counter
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from requests import RequestException

from entity_benchmark.db import ValidatedBenchmarkDatabase
from dataset_augmentation.outputs import (
    load_completed,
    load_saved_result,
    mappings_path,
    open_outputs,
    paths_match,
    save_result,
    substituted_path,
)
from dataset_augmentation.prompt_lite import VALUE_TYPES, build_entity_extraction_prompt, build_retry_prompt
from dataset_augmentation.substitution import build_arms
from dataset_augmentation.validation import parse_mappings, validate_extraction
from dataset_augmentation.wikidata_verification import load_label_index, verify_novelties
from open_router.api import MODEL, send_request


ROOT = Path(__file__).resolve().parents[1]
TRIPLET_FIELDS = ("context", "question", "answers")
MAPPING_FIELDS = ("id", "fictional_name", "alias_replacements")


def request_attempt(prompt, model, stage, attempts):
    attempt = {"stage": stage}
    attempts.append(attempt)
    try:
        attempt["response"] = send_request(prompt, model=model)
    except (RequestException, KeyError, IndexError, TypeError) as error:
        attempt["error"] = str(error)
    return attempt


def extract_and_validate(triplet, model, retry, attempts):
    prompt = build_entity_extraction_prompt(**triplet)
    for _ in range(retry + 1):
        attempt = request_attempt(prompt, model, "extraction", attempts)
        if "error" in attempt:
            break
        try:
            payload = json.loads(attempt["response"])
            validate_extraction(payload, **triplet, require_mappings=True)
        except (ValueError, TypeError) as error:
            attempt["rejection_reason"] = str(error)
        else:
            return {entity["id"]: entity for entity in payload["entities"]}
    return None


def verify_and_retry(inventory, mappings, triplet, model, retry, label_index, attempts):
    verification = verify_novelties(inventory, mappings, label_index)
    attempts[-1]["wikidata_verification"] = verification.copy()
    for _ in range(retry):
        rejected = {
            entity_id: inventory[entity_id]
            for entity_id, check in verification.items()
            if check["status"] == "rejected"
        }
        if not rejected:
            break
        prompt = build_retry_prompt(inventory, mappings, verification, triplet=triplet)
        attempt = request_attempt(prompt, model, "wikidata", attempts)
        if "error" in attempt:
            break
        try:
            replacements = parse_mappings(attempt["response"], rejected)
        except (ValueError, TypeError) as error:
            attempt["rejection_reason"] = str(error)
            continue
        checks = verify_novelties(rejected, replacements, label_index)
        attempt["wikidata_verification"] = checks
        mappings.update(replacements)
        verification.update(checks)
    return verification


def extract_entry(entry, model, get_label_index, *, retry=1, wikidata_verification=True):
    triplet = {field: entry[f"ds_{field}"] for field in TRIPLET_FIELDS}
    attempts = []
    result = {
        "dataset": entry["ds"],
        "question_id": entry["question_id"],
        **triplet,
        "answer_type": entry["answer_type"],
        "entity_mappings": [],
        "wikidata_verification": {},
        "attempts": attempts,
        "generation_model": model,
        "status": "rejected",
        "rejection_reason": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    entities = extract_and_validate(triplet, model, retry, attempts)
    if entities is None:
        if "error" in attempts[-1]:
            result.update(status="failed", rejection_reason=attempts[-1]["error"])
        else:
            result["rejection_reason"] = attempts[-1]["rejection_reason"]
        return result, None

    result["entity_mappings"] = list(entities.values())
    if wikidata_verification:
        inventory = {
            entity_id: {field: value for field, value in entity.items() if field not in MAPPING_FIELDS[1:]}
            for entity_id, entity in entities.items()
        }
        mappings = {
            entity_id: {field: entity[field] for field in MAPPING_FIELDS}
            for entity_id, entity in entities.items()
        }
        has_named_entity = any(entity["entity_type"] not in VALUE_TYPES for entity in inventory.values())
        try:
            label_index = get_label_index() if has_named_entity else {}
        except (OSError, ValueError) as error:
            result.update(status="failed", rejection_reason=f"Wikidata lookup failed: {error}")
            return result, None

        verification = verify_and_retry(inventory, mappings, triplet, model, retry, label_index, attempts)
        result["wikidata_verification"] = verification
        result["entity_mappings"] = [
            {**entity, **mappings[entity_id]} for entity_id, entity in entities.items()
        ]
        if "error" in attempts[-1]:
            result.update(status="failed", rejection_reason=attempts[-1]["error"])
            return result, None
        problems = [
            f"{entity_id}: {check['rejection_reason']}"
            for entity_id, check in verification.items()
            if check["status"] == "rejected"
        ]
        if problems:
            result["rejection_reason"] = "; ".join(problems)
            return result, None

    try:
        arms = build_arms(triplet, result["entity_mappings"])
    except ValueError as error:
        result["rejection_reason"] = f"Substitution failed: {error}"
        return result, None
    result["status"] = "accepted"
    return result, arms


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument("--limit", type=int, default=3, help="Maximum number of new eligible triplets to process.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--retry", type=int, default=1, help="Extra attempts per validation stage (default: 1).")
    parser.add_argument("--input-db", type=Path, help="Validated QA benchmark SQLite database.")
    parser.add_argument("--output-db", type=Path, help="Combined mappings and validation SQLite output.")
    parser.add_argument(
        "--fictional-all-db", "--substituted-db", type=Path, help="Fully fictionalized benchmark SQLite output.",
    )
    parser.add_argument("--fictional-answer-db", type=Path, help="Answer-only benchmark SQLite output.")
    parser.add_argument(
        "--continue", dest="resume", action=BooleanOptionalAction, default=True,
        help="Skip completed triplets on reruns (default: enabled).",
    )
    parser.add_argument(
        "--wikidata-verification", action=BooleanOptionalAction, default=True,
        help="Verify fictional names against Wikidata (default: enabled).",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if args.retry < 0:
        parser.error("--retry must be nonnegative.")

    input_db = args.input_db or ROOT / "entity_benchmark" / f"{args.dataset}_entity_benchmark_apple_validated.sqlite"
    output_db = args.output_db or mappings_path(args.dataset)
    fictional_all_db = args.fictional_all_db or substituted_path(args.dataset, "fictional_all")
    fictional_answer_db = args.fictional_answer_db or substituted_path(args.dataset, "fictional_answer")
    if any(paths_match(input_db, path) for path in (output_db, fictional_all_db, fictional_answer_db)):
        parser.error("Choose output paths separate from the input database.")
    print(f"Loading {args.dataset} triplets from {input_db}", flush=True)
    entries = [
        entry for entry in ValidatedBenchmarkDatabase(input_db, read_only=True).get_all_entries()
        if entry["ds"] == args.dataset
    ]
    print(f"Loaded {len(entries)} triplets. Model {args.model}. Limit {args.limit}.", flush=True)

    @cache
    def get_label_index():
        print("Loading the Wikidata label index into memory.", flush=True)
        return load_label_index()

    statuses = Counter()
    requests = skipped = processed = 0
    with open_outputs(output_db, fictional_all_db, fictional_answer_db) as db:
        completed = load_completed(db, args.dataset) if args.resume else {}
        for entry in entries:
            question_id = entry["question_id"]
            source = tuple(entry[f"ds_{field}"] for field in TRIPLET_FIELDS) + (entry["answer_type"],)
            if completed.get(question_id) == source:
                skipped += 1
                continue
            print(f"[{processed + 1}/{args.limit}] Processing question {question_id}.", flush=True)
            saved = load_saved_result(db, args.dataset, question_id) if args.resume else None
            if saved is not None and tuple(saved[field] for field in (*TRIPLET_FIELDS, "answer_type")) == source:
                triplet = {field: saved[field] for field in TRIPLET_FIELDS}
                result, arms = saved, build_arms(triplet, saved["entity_mappings"])
            else:
                result, arms = extract_entry(
                    entry, args.model, get_label_index, retry=args.retry,
                    wikidata_verification=args.wikidata_verification,
                )
                requests += len(result["attempts"])
            save_result(db, result, arms)
            status = result["status"]
            reason = result["rejection_reason"]
            print(f"  Saved as {status}." + (f" {reason}" if reason else ""), flush=True)
            processed += 1
            statuses[status] += 1
            if processed == args.limit:
                break

    print(f"\nMappings and validation: {output_db}")
    print(f"fictional_all: {fictional_all_db}")
    print(f"fictional_answer: {fictional_answer_db}")
    print(f"LLM requests: {requests}. Skipped completed: {skipped}.")
    for status in ("accepted", "rejected", "failed"):
        print(f"{status.capitalize()}: {statuses[status]}")


if __name__ == "__main__":
    main()

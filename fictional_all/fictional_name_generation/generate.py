"""Generate and inspect fictional mappings for accepted Stage 1 extractions."""

import json
import sqlite3
from argparse import ArgumentParser, BooleanOptionalAction
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from requests import RequestException

from fictional_all.entity_extraction.db import extraction_db_path
from fictional_all.fictional_name_generation.generation_prompt import (
    VALUE_TYPES,
    build_generation_prompt,
    build_retry_prompt,
)
from fictional_all.fictional_name_generation.db import (
    create_table,
    load_extractions,
    mappings_db_path,
    save_result,
)
from fictional_all.fictional_name_generation.wikidata_verification import load_label_index, verify_novelties
from open_router.api import MODEL, send_request


def parse_mappings(response, expected_entities):
    entities = json.loads(response)["entities"]
    if not isinstance(entities, list):
        raise ValueError("Expected an entities list in the generation response.")
    mappings = {entity["id"]: entity for entity in entities}
    if len(mappings) != len(entities) or mappings.keys() != expected_entities.keys():
        raise ValueError("Expected exactly one mapping for each requested entity ID.")
    for entity_id, mapping in mappings.items():
        if not isinstance(mapping["imaginary_name"], str) or not mapping["imaginary_name"].strip():
            raise ValueError(f"Expected a nonempty imaginary name for {entity_id}.")
        replacements = mapping["alias_replacements"]
        if not isinstance(replacements, dict) or replacements.keys() != set(
            expected_entities[entity_id]["original_aliases"]
        ) or not all(isinstance(value, str) and value.strip() for value in replacements.values()):
            raise ValueError(f"Expected a replacement for every original alias of {entity_id}.")
    return mappings


def generate_mapping(extraction, model, label_index, retry=1):
    inventory = extraction["entities"]
    entities_by_id = {entity["id"]: entity for entity in inventory}
    triplet = {field: extraction[field] for field in ("context", "question", "answers")}
    mappings = {}
    wikidata_verification = {}
    generation_requests = 0
    status = "generated"
    error_message = None
    try:
        if inventory:
            print(f"  Generating mappings for {len(inventory)} entities with {model}.", flush=True)
            generation_requests += 1
            response = send_request(build_generation_prompt(inventory, triplet), model=model)
            mappings = parse_mappings(response, entities_by_id)
            print(f"  Received {len(mappings)} entity mappings.", flush=True)
            wikidata_verification = verify_novelties(entities_by_id, mappings, label_index)
        else:
            print("  No entities to map.", flush=True)

        for attempt in range(1, retry + 1):
            rejected = {
                entity_id: entities_by_id[entity_id]
                for entity_id, check in wikidata_verification.items()
                if check["status"] == "rejected"
            }
            if not rejected:
                break
            print(f"  Regenerating Wikidata collisions for {', '.join(rejected)} ({attempt}/{retry}).", flush=True)
            prompt = build_retry_prompt(entities_by_id, mappings, wikidata_verification)
            generation_requests += 1
            replacements = parse_mappings(send_request(prompt, model=model), rejected)
            checks = verify_novelties(rejected, replacements, label_index)
            mappings.update(replacements)
            wikidata_verification.update(checks)

        problems = {
            entity_id: check for entity_id, check in wikidata_verification.items()
            if check["status"] in {"rejected", "failed"}
        }
        if problems:
            status = "failed" if any(check["status"] == "failed" for check in problems.values()) else "rejected"
            error_message = "; ".join(
                f"{entity_id}: {check['rejection_reason']}" for entity_id, check in problems.items()
            )
    except (RequestException, ValueError, TypeError, KeyError, AttributeError) as error:
        status = "failed"
        error_message = str(error)

    return {
        "extraction_id": extraction["id"], "dataset": extraction["dataset"],
        "question_id": extraction["question_id"], "original_triplet": triplet,
        "original_inventory": inventory,
        "original_context_tokens": extraction["context_token_count"],
        "entity_mappings": list(mappings.values()), "generation_model": model,
        "wikidata_verification": wikidata_verification,
        "generation_requests": generation_requests,
        "retries": max(0, generation_requests - 1),
        "status": status,
        "rejection_reason": error_message,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument("--limit", type=int, default=3, help="Maximum number of eligible triplets to process.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--extraction-path",
        type=Path,
        help="Input extraction SQLite database (defaults to the dataset's extraction database).",
    )
    parser.add_argument(
        "--output-db",
        type=Path,
        help="Output mappings SQLite database (defaults to the dataset's mappings database).",
    )
    parser.add_argument("--retry", type=int, default=1, help="Extra attempts for Wikidata collisions (default: 1).")
    parser.add_argument(
        "--continue",
        dest="resume",
        action=BooleanOptionalAction,
        default=True,
        help="Skip triplets with a saved generated or rejected mapping (default: enabled).",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if args.retry < 0:
        parser.error("--retry must be nonnegative.")

    extraction_path = args.extraction_path or extraction_db_path(args.dataset)
    output_db = args.output_db or mappings_db_path(args.dataset)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with closing(sqlite3.connect(output_db)) as db:
        create_table(db)
        extractions = load_extractions(
            extraction_path, args.dataset, args.limit,
            mappings_path=output_db if args.resume else None,
        )
        print(f"Loaded {len(extractions)} eligible {args.dataset} extractions.", flush=True)
        label_index = {}
        if any(
            entity["entity_type"] not in VALUE_TYPES
            for extraction in extractions
            for entity in extraction["entities"]
        ):
            print("Loading the Wikidata label index into memory.", flush=True)
            try:
                label_index = load_label_index()
            except (OSError, ValueError) as error:
                raise SystemExit(f"Local Wikidata lookup failed: {error}") from error
        for index, extraction in enumerate(extractions, start=1):
            started = monotonic()
            print(f"\n[{index}/{len(extractions)}] Processing question {extraction['question_id']}.", flush=True)
            result = generate_mapping(extraction, args.model, label_index, retry=args.retry)
            print(f"  Saving result with status {result['status']}.", flush=True)
            save_result(db, result)
            results.append(result)
            if result["rejection_reason"]:
                print(f"  Reason: {result['rejection_reason']}", flush=True)
            print(f"  Saved in {monotonic() - started:.1f}s.", flush=True)
    if results:
        print(f"\nSQLite results: {output_db}")
    print(f"Generated: {sum(result['status'] == 'generated' for result in results)}")
    print(f"Rejected: {sum(result['status'] == 'rejected' for result in results)}")
    print(f"Failed: {sum(result['status'] == 'failed' for result in results)}")


if __name__ == "__main__":
    main()

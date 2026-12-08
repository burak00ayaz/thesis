import json
from argparse import ArgumentParser, BooleanOptionalAction
from datetime import datetime, timezone
from pathlib import Path

from entity_benchmark.db import ValidatedBenchmarkDatabase
from fictional_all.entity_extraction.db import (
    extraction_db_path,
    load_extractions,
    open_extraction_db,
    save_extraction,
)
from fictional_all.entity_extraction.entity_extraction_prompt import build_entity_extraction_prompt
from fictional_all.entity_extraction.validation import validate_extraction
from fictional_all.entity_extraction.context_filter import context_token_count
from open_router.api import MODEL, send_request

from fictional_all.entity_extraction.nq_lite_p100_filter import is_in_p100 #remove later


OUTPUT_DIR = Path(__file__).resolve().parent
MAX_CONTEXT_TOKENS = 9999


def extract_entry(entry: dict, token_count: int, model: str) -> dict:
    triplet = {field: entry[f"ds_{field}"] for field in ("context", "question", "answers")}
    response = send_request(build_entity_extraction_prompt(**triplet), model=model)
    entities = None
    rejection_reason = None
    try:
        payload = json.loads(response)
        if isinstance(payload, dict) and isinstance(payload.get("entities"), list):
            entities = payload["entities"]
        validate_extraction(payload, **triplet)
    except (ValueError, TypeError) as error:
        rejection_reason = str(error)

    return {
        "dataset": entry["ds"],
        "question_id": entry["question_id"],
        **triplet,
        "answer_type": entry["answer_type"],
        "context_token_count": token_count,
        "entities": entities,
        "response": response,
        "extraction_model": model,
        "status": "accepted" if rejection_reason is None else "rejected",
        "rejection_reason": rejection_reason,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = ArgumentParser(description="Extract and validate entities from short QA triplets.")
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument("--limit", type=int, default=3, help="Maximum number of new eligible triplets to process.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--retry", type=int, default=1,
        help="Number of extra attempts after a rejected extraction (default: 1).",
    )
    parser.add_argument(
        "--output-db",
        type=Path,
        help="Output SQLite path (default: {dataset}_entity_extractions.sqlite under entity_extraction/data).",
    )
    parser.add_argument(
        "--continue",
        dest="resume",
        action=BooleanOptionalAction,
        default=True,
        help="Skip triplets with a saved result for this dataset (default: enabled).",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if args.retry < 0:
        parser.error("--retry must be nonnegative.")

    benchmark_dir = OUTPUT_DIR.parents[1] / "entity_benchmark"
    db_path = benchmark_dir / f"{args.dataset}_entity_benchmark_apple_validated.sqlite"
    print(f"Loading {args.dataset} triplets from {db_path}", flush=True)
    entries = ValidatedBenchmarkDatabase(db_path, read_only=True).get_all_entries()
    if args.dataset == "nq":  #remove later
        entries = [entry for entry in entries if is_in_p100(entry)]  #remove later
    output_db = args.output_db or extraction_db_path(args.dataset)
    print(f"Loaded {len(entries)} triplets. Model: {args.model}. Triplet limit: {args.limit}.", flush=True)
    print(f"Saving results to {output_db}", flush=True)
    results = []
    request_count = 0
    skipped = 0
    too_long = 0
    with open_extraction_db(output_db) as connection:
        saved = load_extractions(connection, args.dataset) if args.resume else []
        completed = {(row["context"], row["question"], tuple(row["answers"])) for row in saved}
        if args.resume:
            print(f"Resume enabled. Found {len(completed)} distinct saved triplets.", flush=True)
        for index, entry in enumerate(entries, start=1):
            position = f"[{index}/{len(entries)}] Question {entry['question_id']}"
            triplet_key = (entry["ds_context"], entry["ds_question"], tuple(entry["ds_answers"]))
            if args.resume and triplet_key in completed:
                skipped += 1
                print(f"{position} — skipped, result already saved", flush=True)
                continue
            token_count = context_token_count(entry["ds_context"])
            if token_count > MAX_CONTEXT_TOKENS:
                too_long += 1
                print(f"{position} — skipped, {token_count} context tokens exceeds {MAX_CONTEXT_TOKENS}", flush=True)
                continue
            print(f"{position} — extracting triplet {len(results) + 1}/{args.limit} ({token_count} context tokens)", flush=True)
            result = extract_entry(entry, token_count, args.model)
            request_count += 1
            for retry in range(1, args.retry + 1):
                if result["status"] == "accepted":
                    break
                print(f"{position} — rejected, retrying ({retry}/{args.retry}): {result['rejection_reason']}", flush=True)
                result = extract_entry(entry, token_count, args.model)
                request_count += 1
            save_extraction(connection, result)
            results.append(result)
            completed.add(triplet_key)
            print(f"{position} — {result['status']} and saved", flush=True)
            if result["rejection_reason"]:
                print(f"  Rejection reason: {result['rejection_reason']}", flush=True)
            if len(results) == args.limit:
                print("Reached the triplet limit.", flush=True)
                break

    accepted = sum(result["status"] == "accepted" for result in results)
    print(f"\nNew requests: {request_count}")
    print(f"Skipped over the context token limit: {too_long}")
    if args.resume:
        print(f"Skipped saved triplets: {skipped}")
    print(f"Accepted: {accepted}")
    print(f"Rejected: {len(results) - accepted}")


if __name__ == "__main__":
    main()

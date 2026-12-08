"""Build an imaginary QA benchmark from saved fictional entity mappings."""

import json
import sqlite3
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

from entity_benchmark.db import ImaginarySubstitutedBenchmarkDatabase
from fictional_all.entity_extraction.db import extraction_db_path
from fictional_all.fictional_name_generation.db import mappings_db_path
from fictional_all.substitution.substitution import substitute_triplet


DIRECTORY = Path(__file__).resolve().parent


def load_mapped_triplets(mappings_path, extraction_path, dataset):
    with closing(sqlite3.connect(mappings_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("ATTACH DATABASE ? AS source", (extraction_path.resolve().as_uri() + "?mode=ro",))
        return db.execute(
            """
            WITH latest AS (
                SELECT dataset, question_id, MAX(extraction_id) AS extraction_id
                FROM fictional_entity_mappings
                WHERE dataset = ?
                GROUP BY dataset, question_id
            )
            SELECT e.dataset, e.question_id, e.context, e.question, e.answers,
                   e.answer_type, e.entities AS original_entities, m.entity_mappings
            FROM latest
            JOIN fictional_entity_mappings AS m USING (extraction_id, dataset, question_id)
            JOIN source.entity_extractions AS e
                ON e.id = m.extraction_id AND e.dataset = m.dataset AND e.question_id = m.question_id
            WHERE e.status = 'accepted'
            ORDER BY m.extraction_id
            """,
            (dataset,),
        ).fetchall()


def build_dataset(rows, output_path):
    entries = []
    for row in rows:
        original = {
            "context": row["context"],
            "question": row["question"],
            "answers": json.loads(row["answers"]),
        }
        try:
            imaginary = substitute_triplet(original, json.loads(row["entity_mappings"]))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"Skipping question {row['question_id']}: {error}", flush=True)
            continue
        entries.append({
            "ds": row["dataset"],
            "question_id": row["question_id"],
            "variant": "imaginary",
            "ds_question": imaginary["question"],
            "context": imaginary["context"],
            "ds_answers": imaginary["answers"],
            "answer_type": row["answer_type"],
            "ent_qid": None,
            "wikidata": None,
        })

    db = ImaginarySubstitutedBenchmarkDatabase(output_path)
    if entries:
        db.save_entries(entries)
    return len(entries)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument(
        "--extraction-path",
        type=Path,
        help="Input extraction SQLite database (defaults to the dataset's extraction database).",
    )
    parser.add_argument(
        "--mappings-path",
        type=Path,
        help="Input mappings SQLite database (defaults to the dataset's mappings database).",
    )
    parser.add_argument("--output-db", type=Path)
    args = parser.parse_args()
    output_path = args.output_db or DIRECTORY / f"{args.dataset}_imaginary_substituted.sqlite"
    if output_path.exists():
        parser.error(f"Output database already exists: {output_path}. Choose a new --output-db.")

    mappings_path = args.mappings_path or mappings_db_path(args.dataset)
    extraction_path = args.extraction_path or extraction_db_path(args.dataset)
    rows = load_mapped_triplets(mappings_path, extraction_path, args.dataset)
    print(f"Loaded {len(rows)} mappings for {args.dataset}.", flush=True)
    written = build_dataset(rows, output_path)
    print(f"Wrote {written} imaginary triplets. Skipped {len(rows) - written} unusable substitutions.")
    print(f"Dataset: {output_path}")


if __name__ == "__main__":
    main()

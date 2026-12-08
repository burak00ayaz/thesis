"""List validated NQ entries whose original question and context appear in P100."""

import gzip
import json
import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ITEMS_PATH = ROOT / "lexfaith_all_fictional/nq-lite-p100/items.jsonl.gz"
DB_PATH = ROOT / "entity_benchmark/nq_entity_benchmark_apple_validated.sqlite"


def question_context_pair(question: str, context: str) -> tuple[str, str]:
    return " ".join(question.casefold().split()), " ".join(context.split())


@cache
def load_p100_pairs(items_path: Path) -> set[tuple[str, str]]:
    pairs = set()
    with gzip.open(items_path, "rt", encoding="utf-8") as items:
        for line in items:
            item = json.loads(line)
            if item["arm"] == "original":
                pairs.add(question_context_pair(item["question"], item["context"]))
    return pairs


def is_in_p100(entry: dict) -> bool:
    """Check whether a validated NQ entry matches an original P100 row."""
    return entry["ds"] == "nq" and question_context_pair(
        entry["ds_question"], entry["ds_context"]
    ) in load_p100_pairs(ITEMS_PATH)


def main() -> None:
    with closing(sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT ds, question_id, ds_question, ds_context
            FROM validated_benchmark
            WHERE ds = ?
            ORDER BY question_id
            """,
            ("nq",),
        )
        for entry in rows:
            if is_in_p100(entry):
                result = {"question_id": entry["question_id"], "question": entry["ds_question"]}
                print(json.dumps(result, ensure_ascii=False))

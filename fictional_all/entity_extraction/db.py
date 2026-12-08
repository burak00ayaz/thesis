import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS entity_extractions (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    question_id TEXT NOT NULL,
    context TEXT NOT NULL,
    question TEXT NOT NULL,
    answers TEXT NOT NULL,
    answer_type TEXT NOT NULL,
    context_token_count INTEGER NOT NULL,
    entities TEXT,
    response TEXT NOT NULL,
    extraction_model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('accepted', 'rejected')),
    rejection_reason TEXT,
    created_at TEXT NOT NULL
)
"""


def extraction_db_path(dataset: str) -> Path:
    return DATA_DIR / f"{dataset}_entity_extractions.sqlite"


@contextmanager
def open_extraction_db(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(CREATE_TABLE)
        yield connection


def save_extraction(connection: sqlite3.Connection, result: dict) -> None:
    row = {**result, "answers": json.dumps(result["answers"], ensure_ascii=False)}
    if result["entities"] is not None:
        row["entities"] = json.dumps(result["entities"], ensure_ascii=False)
    with connection:
        connection.execute(
            """
            INSERT INTO entity_extractions (
                dataset, question_id, context, question, answers, answer_type,
                context_token_count, entities, response, extraction_model,
                status, rejection_reason, created_at
            ) VALUES (
                :dataset, :question_id, :context, :question, :answers, :answer_type,
                :context_token_count, :entities, :response, :extraction_model,
                :status, :rejection_reason, :created_at
            )
            """,
            row,
        )


def load_extractions(connection: sqlite3.Connection, dataset: str) -> list[dict]:
    rows = connection.execute(
        "SELECT * FROM entity_extractions WHERE dataset = ? ORDER BY id", (dataset,)
    )
    results = []
    for row in rows:
        result = dict(row)
        del result["id"]
        result["answers"] = json.loads(result["answers"])
        if result["entities"] is not None:
            result["entities"] = json.loads(result["entities"])
        results.append(result)
    return results

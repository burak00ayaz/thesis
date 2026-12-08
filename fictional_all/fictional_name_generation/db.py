import json
import sqlite3
from contextlib import closing
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"


def mappings_db_path(dataset: str) -> Path:
    return DATA_DIR / f"{dataset}_fictional_entity_mappings.sqlite"


def load_extractions(path, dataset, limit, mappings_path=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if mappings_path is not None:
            db.execute(
                "ATTACH DATABASE ? AS saved",
                (mappings_path.resolve().as_uri() + "?mode=ro",),
            )
            resume_filter = """
                AND NOT EXISTS (
                    SELECT 1
                    FROM saved.fictional_entity_mappings AS m
                    JOIN entity_extractions AS previous
                        ON previous.id = m.extraction_id
                        AND previous.dataset = m.dataset
                        AND previous.question_id = m.question_id
                    WHERE m.dataset = e.dataset AND m.status IN ('generated') 
                        AND previous.context = e.context AND previous.question = e.question
                        AND json(previous.answers) = json(e.answers)
                )
            """
        else:
            resume_filter = ""
        rows = db.execute(
            f"""SELECT e.* FROM entity_extractions AS e
                WHERE e.status = 'accepted' AND e.dataset = ? {resume_filter}
                ORDER BY e.id LIMIT ?""",
            (dataset, limit),
        ).fetchall()
    return [{**row, "answers": json.loads(row["answers"]), "entities": json.loads(row["entities"])} for row in rows]


def create_table(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS fictional_entity_mappings (
            extraction_id INTEGER PRIMARY KEY,
            dataset TEXT NOT NULL,
            question_id TEXT NOT NULL,
            original_context_tokens INTEGER NOT NULL,
            entity_mappings TEXT NOT NULL,
            lexical_validation TEXT NOT NULL,
            wikidata_verification TEXT NOT NULL,
            attempts TEXT NOT NULL,
            generation_requests INTEGER NOT NULL,
            retries INTEGER NOT NULL,
            generation_model TEXT NOT NULL,
            status TEXT NOT NULL,
            rejection_reason TEXT,
            created_at TEXT NOT NULL
        )
    """)


def save_result(db, result):
    # Keep existing pilot databases writable without changing their schema.
    row = {
        **result,
        "lexical_validation": {},
        "attempts": [],
        "retries": result.get("retries", 0),
    }
    fields = (
        "extraction_id", "dataset", "question_id", "original_context_tokens",
        "entity_mappings", "lexical_validation",
        "wikidata_verification", "attempts", "generation_requests", "retries",
        "generation_model", "status", "rejection_reason", "created_at",
    )
    json_fields = {"entity_mappings", "lexical_validation", "wikidata_verification", "attempts"}
    values = [
        json.dumps(row[field], ensure_ascii=False) if field in json_fields else row[field]
        for field in fields
    ]
    with db:
        db.execute(
            f"INSERT OR REPLACE INTO fictional_entity_mappings ({', '.join(fields)}) "
            f"VALUES ({', '.join('?' for _ in fields)})",
            values,
        )

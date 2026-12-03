
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Union, Optional, List


class ExperimentResultsDatabase:
    def __init__(
        self, path: Union[str, Path], *, create_new: bool = False,
        read_only: bool = False, open_existing: bool = False,
    ):
        if create_new and (read_only or open_existing):
            raise ValueError("A new results database requires a writable new path")
        self.path = Path(path)
        self.read_only = read_only
        self.open_existing = open_existing
        if read_only or open_existing:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)

        if create_new:
            self.path.touch(exist_ok=False)

        with closing(self._connect()) as conn, conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    -- Dataset information
                    ds_id       TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    ds_question TEXT NOT NULL,
                    ds_context  TEXT NOT NULL CHECK (
                        json_valid(ds_context)
                        AND json_type(ds_context) = 'array'
                    ),
                    ds_answers  TEXT NOT NULL CHECK (
                        json_valid(ds_answers)
                        AND json_type(ds_answers) = 'array'
                    ),

                    -- Model information
                    model            TEXT NOT NULL,
                    model_output     TEXT NOT NULL,
                    answer_in_output INTEGER NOT NULL CHECK (
                        answer_in_output IN (0, 1)
                    ),

                    -- Entity information
                    entity_info TEXT NOT NULL CHECK (
                        json_valid(entity_info)
                        AND json_type(entity_info) = 'object'
                    ),

                    -- Experiment-specific information
                    experiment_specific TEXT NOT NULL CHECK (
                        json_valid(experiment_specific)
                        AND json_type(experiment_specific) = 'object'
                    ),

                    -- Timestamp (UTC)
                    created_at TEXT NOT NULL DEFAULT (
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    )
                )
            """)

    def _connect(self):
        if self.read_only or self.open_existing:
            mode = "ro" if self.read_only else "rw"
            return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode={mode}", uri=True)
        return sqlite3.connect(self.path)

    def save_entry(self, entry: dict) -> int:
        """
        Insert a single experiment result.

        Returns the automatically generated row ID.
        """

        row = {
            **entry,
            "ds_context": json.dumps(
                entry["ds_context"],
                ensure_ascii=False,
                allow_nan=False
            ),
            "ds_answers": json.dumps(
                entry["ds_answers"],
                ensure_ascii=False,
                allow_nan=False
            ),
            "answer_in_output": int(entry["answer_in_output"]),
            "entity_info": json.dumps(
                entry["entity_info"],
                ensure_ascii=False,
                allow_nan=False
            ),
            "experiment_specific": json.dumps(
                entry["experiment_specific"],
                ensure_ascii=False,
                allow_nan=False
            ),
        }

        with closing(self._connect()) as conn, conn:
            cursor = conn.execute("""
                INSERT INTO experiment_results (
                    ds_id,
                    question_id,
                    ds_question,
                    ds_context,
                    ds_answers,
                    model,
                    model_output,
                    answer_in_output,
                    entity_info,
                    experiment_specific
                ) VALUES (
                    :ds_id,
                    :question_id,
                    :ds_question,
                    :ds_context,
                    :ds_answers,
                    :model,
                    :model_output,
                    :answer_in_output,
                    :entity_info,
                    :experiment_specific
                )
            """, row)

            return cursor.lastrowid

    @staticmethod
    def _decode_row(row) -> dict:
        """Convert a SQLite row into a Python dictionary."""

        entry = dict(row)

        for field in (
            "ds_context",
            "ds_answers",
            "entity_info",
            "experiment_specific",
        ):
            entry[field] = json.loads(entry[field])

        entry["answer_in_output"] = bool(
            entry["answer_in_output"]
        )

        return entry

    def get_entry(self, result_id: int) -> Optional[dict]:
        """Retrieve a single result by its database ID."""

        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row

            row = conn.execute("""
                SELECT *
                FROM experiment_results
                WHERE id = ?
            """, (result_id,)).fetchone()

        if row is None:
            return None

        return self._decode_row(row)

    def get_all_entries(self) -> List[dict]:
        """Retrieve all experiment results in insertion order."""

        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT *
                FROM experiment_results
                ORDER BY id
            """).fetchall()

        return [
            self._decode_row(row)
            for row in rows
        ]

    def count_entries(self) -> int:
        """Return the number of stored experiment results."""

        with closing(self._connect()) as conn:
            return conn.execute("""
                SELECT COUNT(*)
                FROM experiment_results
            """).fetchone()[0]

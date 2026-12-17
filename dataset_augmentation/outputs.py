"""Store combined mappings and their substituted QA triplets."""

import json
import sqlite3
from contextlib import closing, contextmanager
from itertools import combinations
from pathlib import Path

from dataset_augmentation.substitution import build_arms
from entity_benchmark.db import ImaginarySubstitutedBenchmarkDatabase


DATA_DIR = Path(__file__).resolve().parent / "data"


ARMS = ("fictional_all", "fictional_answer")
JSON_FIELDS = ("answers", "entity_mappings", "wikidata_verification", "attempts")


def mappings_path(dataset):
    return DATA_DIR / f"{dataset}_mappings.sqlite"


def substituted_path(dataset, arm):
    return DATA_DIR / f"{dataset}_{arm}.sqlite"


def load_real_answer_entries(path):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        entries = [dict(row) for row in db.execute("SELECT * FROM real_answer_benchmark ORDER BY rowid")]
    for entry in entries:
        for field in ("ds_answers", "wikidata", "original_answers", "answer_alias_replacements", "alias_replacements"):
            if field in entry:  # Older databases only have ds_answers and wikidata.
                entry[field] = json.loads(entry[field])
    return entries


def paths_match(first, second):
    return first.resolve() == second.resolve() or (
        first.exists() and second.exists() and first.samefile(second)
    )


@contextmanager
def open_outputs(mappings_db, fictional_all_db, fictional_answer_db):
    arm_paths = dict(zip(ARMS, (fictional_all_db.resolve(), fictional_answer_db.resolve())))
    mappings_db = mappings_db.resolve()
    if any(paths_match(first, second) for first, second in combinations((mappings_db, *arm_paths.values()), 2)):
        raise ValueError("The mappings and both arms require distinct SQLite files.")

    mappings_db.parent.mkdir(parents=True, exist_ok=True)
    for path in arm_paths.values():
        ImaginarySubstitutedBenchmarkDatabase(path)
    with closing(sqlite3.connect(mappings_db)) as db:
        db.row_factory = sqlite3.Row
        for arm, path in arm_paths.items():
            db.execute(f"ATTACH DATABASE ? AS {arm}", (str(path),))
        # A file-backed rollback journal supports atomic commits across attached databases.
        for schema in ("main", *ARMS):
            (mode,) = db.execute(f"PRAGMA {schema}.journal_mode").fetchone()
            if mode not in {"delete", "truncate", "persist"}:
                raise ValueError(f"The {schema} output must use a rollback journal (found {mode}).")
        db.execute("""
            CREATE TABLE IF NOT EXISTS fictionalization_results (
                dataset TEXT NOT NULL,
                question_id TEXT NOT NULL,
                context TEXT NOT NULL,
                question TEXT NOT NULL,
                answers TEXT NOT NULL,
                answer_type TEXT NOT NULL,
                entity_mappings TEXT NOT NULL,
                wikidata_verification TEXT NOT NULL,
                attempts TEXT NOT NULL,
                generation_requests INTEGER NOT NULL,
                generation_model TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('accepted', 'rejected', 'failed')),
                rejection_reason TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY (dataset, question_id)
            )
        """)
        upgrade_answer_arm(db)
        yield db


def upgrade_answer_arm(db):
    """Refresh answer-arm rows saved before answer entities were replaced in all fields."""
    if db.execute("PRAGMA fictional_answer.user_version").fetchone()[0] != 0:
        return
    with db:
        rows = db.execute("""
            SELECT r.dataset, r.question_id, r.context, r.question, r.answers, r.entity_mappings
            FROM fictionalization_results AS r
            JOIN fictional_answer.imaginary_substituted_benchmark AS a
                ON a.ds = r.dataset AND a.question_id = r.question_id AND a.variant = 'imaginary'
            WHERE r.status = 'accepted'
        """).fetchall()
        for row in rows:
            original = {"context": row["context"], "question": row["question"], "answers": json.loads(row["answers"])}
            triplet = build_arms(original, json.loads(row["entity_mappings"]))["fictional_answer"]
            db.execute("""
                UPDATE fictional_answer.imaginary_substituted_benchmark
                SET context = ?, ds_question = ?, ds_answers = ?
                WHERE ds = ? AND question_id = ? AND variant = 'imaginary'
            """, (
                triplet["context"], triplet["question"], json.dumps(triplet["answers"], ensure_ascii=False),
                row["dataset"], row["question_id"],
            ))
        db.execute("PRAGMA fictional_answer.user_version = 1")


def load_completed(db, dataset):
    rows = db.execute("""
        SELECT r.question_id, r.context, r.question, r.answers, r.answer_type
        FROM fictionalization_results AS r
        LEFT JOIN fictional_all.imaginary_substituted_benchmark AS full_arm
            ON full_arm.ds = r.dataset AND full_arm.question_id = r.question_id AND full_arm.variant = 'imaginary'
        LEFT JOIN fictional_answer.imaginary_substituted_benchmark AS answer_arm
            ON answer_arm.ds = r.dataset AND answer_arm.question_id = r.question_id AND answer_arm.variant = 'imaginary'
        WHERE r.dataset = ?
            AND (r.status = 'rejected' OR (
                r.status = 'accepted' AND full_arm.question_id IS NOT NULL
                AND (r.answer_type IN ('DATE', 'NUMERIC') OR answer_arm.question_id IS NOT NULL)
            ))
    """, (dataset,))
    return {
        question_id: (context, question, json.loads(answers), answer_type)
        for question_id, context, question, answers, answer_type in rows
    }


def load_accepted_mappings(path, dataset):
    """Read the source triplets and mappings available for Decisions verification."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT question_id, context, question, answers, entity_mappings
            FROM fictionalization_results
            WHERE dataset = ? AND status = 'accepted'
        """, (dataset,))
        return {row["question_id"]: dict(row) for row in rows}


def load_saved_result(db, dataset, question_id):
    row = db.execute("""
        SELECT * FROM fictionalization_results
        WHERE dataset = ? AND question_id = ? AND status = 'accepted'
    """, (dataset, question_id)).fetchone()
    if row is None:
        return None
    return {field: json.loads(row[field]) if field in JSON_FIELDS else row[field] for field in row.keys()}


def save_result(db, result, arms):
    if (result["status"] == "accepted") != (arms is not None) or (
        arms is not None and arms.keys() != set(ARMS)
    ):
        raise ValueError("An accepted mapping must have both substituted triplets.")
    row = {**result, "generation_requests": len(result["attempts"])}
    for field in JSON_FIELDS:
        row[field] = json.dumps(row[field], ensure_ascii=False)
    with db:
        if arms is None:
            for arm in ARMS:
                db.execute(f"""
                    DELETE FROM {arm}.imaginary_substituted_benchmark
                    WHERE ds = :dataset AND question_id = :question_id AND variant = 'imaginary'
                        AND EXISTS (
                            SELECT 1 FROM fictionalization_results
                            WHERE dataset = :dataset AND question_id = :question_id AND status = 'accepted'
                        )
                """, row)
        db.execute("""
            INSERT OR REPLACE INTO fictionalization_results (
                dataset, question_id, context, question, answers, answer_type,
                entity_mappings, wikidata_verification, attempts,
                generation_requests, generation_model, status, rejection_reason, created_at
            ) VALUES (
                :dataset, :question_id, :context, :question, :answers, :answer_type,
                :entity_mappings, :wikidata_verification, :attempts,
                :generation_requests, :generation_model, :status, :rejection_reason, :created_at
            )
        """, row)
        if arms is not None:
            for arm, triplet in arms.items():
                if arm == "fictional_answer" and result["answer_type"] in ("DATE", "NUMERIC"):
                    continue
                db.execute(f"""
                    INSERT OR REPLACE INTO {arm}.imaginary_substituted_benchmark (
                        ds, question_id, variant, ds_question, context, ds_answers, answer_type
                    ) VALUES (?, ?, 'imaginary', ?, ?, ?, ?)
                """, (
                    result["dataset"], result["question_id"], triplet["question"],
                    triplet["context"], json.dumps(triplet["answers"], ensure_ascii=False),
                    result["answer_type"],
                ))

"""Read-only, content-addressed SPAN Offline lookup. No selector dependencies."""
import hashlib
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_BUDGET = 64
DEFAULT_INDEX = Path("results/span_offline/index.sqlite")
VERSION = "span_offline_v1"


def passage_key(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def lookup(passages, budget=DEFAULT_BUDGET, path=DEFAULT_INDEX):
    """Return stored strings in input order. Missing entries never trigger extraction."""
    path = Path(path)
    if budget < 1:
        raise ValueError("budget must be positive")
    hint = f"Run python -m experiments.index_spans --index {shlex.quote(str(path))} --budget {budget}"
    if not path.is_file():
        raise ValueError(f"Missing SPAN Offline index. {hint}.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        try:
            config = dict(db.execute("SELECT key, value FROM metadata"))
            if (config.get("version") != VERSION or not config.get("weights")
                    or config.get("packing") not in {"compact", "entities"}):
                raise ValueError(f"Incompatible SPAN Offline index {path}. Build a new index.")
            hint += f" --packing {config['packing']}"
            outputs = []
            for passage in passages:
                key = passage_key(passage)
                row = db.execute("SELECT channel FROM channels WHERE passage=? AND budget=?",
                                 (key, budget)).fetchone()
                if row is None:
                    raise ValueError(f"Missing passage {key.hex()} at budget {budget}. {hint}")
                outputs.append(row[0])
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"Invalid SPAN Offline index {path}. {hint}") from exc
    return outputs, {**config, "budget": budget}

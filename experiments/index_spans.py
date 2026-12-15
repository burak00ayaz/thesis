"""Build or extend a SPAN Offline index from passages, without queries."""
import hashlib
import json
import sqlite3
from argparse import ArgumentParser
from contextlib import closing
from itertools import batched
from pathlib import Path

from lexical_side_channel.span_offline import DEFAULT_BUDGET, DEFAULT_INDEX, VERSION, passage_key
from parser import BenchmarkExperiment, QidPolicy


def index_passages(passages, path=DEFAULT_INDEX, budget=DEFAULT_BUDGET, *, packing="compact", weights=None):
    from lexical_side_channel.salience import Scorer, WEIGHTS
    from lexical_side_channel.pack_spans import pack
    from lexical_side_channel.tokens import decoder_tokenizer
    from models.model import Model

    if packing not in ("compact", "entities"):
        raise ValueError(f"Unknown packing {packing}")
    if budget < 1:
        raise ValueError("budget must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = Path(weights) if weights else WEIGHTS
    metadata = {"version": VERSION, "weights": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "packing": packing}
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS channels (
                   passage BLOB, budget INTEGER, channel TEXT NOT NULL, PRIMARY KEY (passage, budget)
                   ) WITHOUT ROWID""")
        saved = dict(db.execute("SELECT key, value FROM metadata"))
        if saved and saved != metadata:
            raise ValueError("Packing, selector version or weights changed. Choose a new index path.")
        with db:
            db.executemany("INSERT OR IGNORE INTO metadata VALUES (?, ?)", metadata.items())

        known = {row[0] for row in db.execute("SELECT passage FROM channels WHERE budget=?", (budget,))}
        scorer = None
        count = 0
        for batch in batched(passages, 16):
            fresh = {}
            for passage in batch:
                key = passage_key(passage)
                if key not in known:
                    fresh[key] = passage
            if not fresh:
                continue
            if scorer is None:
                if packing == "entities":
                    from ner.spacy.spacy_ner import nlp
                scorer = Scorer(weights)
                tokenizer = decoder_tokenizer(Model.PISCO)
            scores = scorer.score(list(fresh.values()))
            spans = [None] * len(fresh)
            if packing == "entities":
                spans = [[(e.start_char, e.end_char) for e in doc.ents] for doc in nlp.pipe(fresh.values())]
            with db:
                for (key, text), tokens, entities in zip(fresh.items(), scores, spans, strict=True):
                    channel = pack(text, tokens, tokenizer, budget, entities)
                    db.execute("INSERT INTO channels VALUES (?, ?, ?)", (key, budget, channel))
            known.update(fresh)
            count += len(fresh)
            if count % 256 < len(fresh):
                print(f"Indexed {count} new passages", flush=True)
        return count


def benchmark_passages(dataset, experiment, policy):
    # Project only the passage column. No questions, IDs or answer annotations enter the indexer.
    if experiment == BenchmarkExperiment.ENTITY_CENTRIC:
        suffix = "not_enforced" if policy == QidPolicy.NOT_ENFORCED else "validated"
        path = Path("entity_benchmark") / f"{dataset}_entity_benchmark_apple_{suffix}.sqlite"
        sql = "SELECT ds_context FROM validated_benchmark WHERE ds=?"
    else:
        from dataset_augmentation.outputs import substituted_path
        path = substituted_path(dataset, experiment.value)
        if experiment == BenchmarkExperiment.REAL_ANSWER:
            sql = "SELECT context FROM real_answer_benchmark WHERE ds=?"
        else:
            sql = "SELECT context FROM imaginary_substituted_benchmark WHERE ds=? AND variant='imaginary'"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for (text,) in db.execute(sql, (dataset,)):
            yield text


def default_corpus():
    for experiment in BenchmarkExperiment:
        yield from benchmark_passages("nq", experiment, QidPolicy.ENFORCED)
    yield from benchmark_passages("squad", BenchmarkExperiment.ENTITY_CENTRIC, QidPolicy.ENFORCED)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--packing", choices=["compact", "entities"], default="compact",
                     help="Compact excerpts or entity-first packing with spaCy. Use a separate index for each.")
    cli.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    cli.add_argument("--weights", type=Path, help="Override the supplied salience head.")
    cli.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--jsonl", type=Path, help='Passages as JSON lines with a "context" field.')
    source.add_argument("--dataset", choices=["nq", "squad"], help="Default is all five validated tasks.")
    cli.add_argument("--experiment", choices=[e.value for e in BenchmarkExperiment])
    cli.add_argument("--qid-policy", choices=[p.value for p in QidPolicy])
    args = cli.parse_args()
    if not args.dataset and (args.experiment or args.qid_policy):
        cli.error("--experiment and --qid-policy require --dataset")
    if args.budget < 1:
        cli.error("--budget must be positive")
    if args.qid_policy == "not-enforced" and args.experiment not in (None, BenchmarkExperiment.ENTITY_CENTRIC.value):
        cli.error("--qid-policy not-enforced requires the entity-centric benchmark")
    options = dict(path=args.index, budget=args.budget, packing=args.packing, weights=args.weights)
    if args.jsonl:
        with args.jsonl.open() as source:
            count = index_passages((json.loads(line)["context"] for line in source), **options)
    else:
        if args.dataset:
            passages = benchmark_passages(args.dataset, BenchmarkExperiment(args.experiment)
                                          if args.experiment else BenchmarkExperiment.ENTITY_CENTRIC,
                                          QidPolicy(args.qid_policy) if args.qid_policy else QidPolicy.ENFORCED)
        else:
            passages = default_corpus()
        count = index_passages(passages, **options)
    print(f"Added {count} passages to {args.index} at budget {args.budget}")


if __name__ == "__main__":
    main()

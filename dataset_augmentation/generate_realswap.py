"""Generate the real_answer benchmark from saved aliases and a local Wikidata dump."""

import json
import random
import re
import sqlite3
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset_augmentation.outputs import load_accepted_mappings, mappings_path, paths_match, substituted_path
from dataset_augmentation.substitution import alias_pattern, apply_spans, find_replacement_spans
from dataset_augmentation.wikidata_verification import DUMP_PATH, iter_entities
from entity_benchmark.db import ValidatedBenchmarkDatabase


ROOT = Path(__file__).resolve().parents[1]
ANSWER_TYPES = {"PERSON", "LOCATION", "ORGANIZATION"}
HUMAN = "Q5"
POOL_SIZE = 2048
Span = tuple[int, int, str]


@dataclass
class SwapSource:
    question_id: str
    answer_type: str
    qid: str
    canonical_name: str
    context: str
    question: str
    answers: list[str]
    context_spans: list[Span]
    question_spans: list[Span]
    answer_spans: list[list[Span]]
    aliases: set[str]


def select_source(entry, mapping_row):
    answers = entry["ds_answers"]
    context = entry["ds_context"]
    question = entry["ds_question"]
    if (context, question, answers) != (
        mapping_row["context"], mapping_row["question"], json.loads(mapping_row["answers"]),
    ):
        raise ValueError("saved mapping is for a different triplet")
    mappings = json.loads(mapping_row["entity_mappings"])
    answer_spans = [find_replacement_spans(answer, mappings) for answer in answers]
    if not answer_spans or not all(answer_spans):
        raise ValueError("a gold answer has no mapped entity")
    answer_aliases = {
        answer[start:end] for answer, spans in zip(answers, answer_spans) for start, end, _ in spans
    }
    selected = [mapping for mapping in mappings if answer_aliases.intersection(mapping["alias_replacements"])]
    if len(selected) != 1:
        raise ValueError("gold answers do not resolve to one entity")

    target = selected[0]
    target_aliases = target["alias_replacements"]
    context_spans = [
        span for span in find_replacement_spans(context, mappings) if context[span[0]:span[1]] in target_aliases
    ]
    if not context_spans:
        raise ValueError("the answer entity has no mapped occurrence in the context")
    question_spans = [
        span for span in find_replacement_spans(question, mappings) if question[span[0]:span[1]] in target_aliases
    ]
    aliases = answer_aliases | {context[start:end] for start, end, _ in context_spans}
    aliases.update(question[start:end] for start, end, _ in question_spans)
    return SwapSource(
        entry["question_id"], entry["answer_type"], entry["ent_qid"], target["canonical_name"],
        context, question, answers, context_spans, question_spans, answer_spans, aliases,
    )


def load_source_entities(dump, qids):
    records = {}
    if qids:
        for qid, record in iter_entities(dump):
            if qid in qids:
                records[qid] = record
                if len(records) == len(qids):
                    break
    return records


def collect_candidates(dump, wanted_types, rng):
    """Keep a bounded, uniform random pool for each requested Wikidata class."""
    pools = {entity_type: [] for entity_type in wanted_types}
    counts = Counter()
    if wanted_types:
        for qid, record in iter_entities(dump):
            label = record.get("label")
            if not isinstance(label, str) or not label.strip():
                continue
            for entity_type in sorted(wanted_types.intersection(record.get("entity_types", ()))):
                counts[entity_type] += 1
                pool = pools[entity_type]
                if len(pool) < POOL_SIZE:
                    pool.append((qid, record))
                else:
                    index = rng.randrange(counts[entity_type])
                    if index < POOL_SIZE:
                        pool[index] = (qid, record)
    return pools, counts


def known_aliases(record):
    return [alias for alias in record.get("aliases", ()) if isinstance(alias, str) and alias.strip()]


def acronym(text):
    letters = text.replace(".", "").replace(" ", "")
    return len(letters) >= 2 and letters.isalpha() and letters.isupper()


def person_name_part(label, aliases, part):
    words = label.split()
    if len(words) < 2:
        return None
    word = words[part]
    if any(alias.casefold() == word.casefold() for alias in aliases):
        return word
    if len(words) == 2 and all(value.replace("-", "").isalpha() for value in words):
        return word
    return None


def replacement_for_alias(alias, canonical_name, source_record, candidate, is_person):
    label = candidate["label"]
    source_label = source_record["label"]
    candidate_aliases = known_aliases(candidate)
    source_aliases = known_aliases(source_record)
    folded = alias.casefold()
    if folded in {canonical_name.casefold(), source_label.casefold()}:
        replacement = label
    elif acronym(alias) or any(acronym(form) and form.casefold() == folded for form in source_aliases):
        choices = [form for form in (label, *candidate_aliases) if acronym(form)]
        replacement = min(choices, key=lambda form: (("." in form) != ("." in alias), abs(len(form) - len(alias))),
                          default=None)
    elif is_person and len(canonical_name.split()) > 1 and folded == canonical_name.split()[-1].casefold():
        replacement = person_name_part(label, candidate_aliases, -1)
    elif is_person and len(canonical_name.split()) > 1 and folded == canonical_name.split()[0].casefold():
        replacement = person_name_part(label, candidate_aliases, 0)
    elif any(form.casefold() == folded for form in source_aliases):
        if len(alias.split()) > 1:
            replacement = label
        else:
            replacement = next(
                (form for form in (label, *candidate_aliases) if len(form.split()) == 1 and not acronym(form)),
                None,
            )
    else:
        replacement = None

    if replacement is not None and alias.islower():
        return replacement.lower()
    if replacement is not None and alias.isupper():
        return replacement.upper()
    return replacement


def choose_swap(source, source_record, candidate_types, pools, counts, rng):
    """Try more specific shared classes first and require a replacement for every used alias."""
    seen = {source.qid}
    original_text = "\n".join((source.context, source.question, *source.answers))
    source_names = {source_record["label"].casefold(), *(alias.casefold() for alias in known_aliases(source_record))}
    for entity_type in sorted(candidate_types, key=lambda value: (counts[value], value)):
        pool = pools[entity_type].copy()
        rng.shuffle(pool)
        for qid, candidate in pool:
            if qid in seen:
                continue
            seen.add(qid)
            is_person = source.answer_type == "PERSON"
            if (HUMAN in candidate.get("entity_types", ())) != is_person:
                continue
            replacements = {
                alias: replacement_for_alias(alias, source.canonical_name, source_record, candidate, is_person)
                for alias in sorted(source.aliases)
            }
            forms = {candidate["label"], *replacements.values()}
            if None in forms or any(
                form.casefold() in source_names or re.search(alias_pattern(form), original_text, re.IGNORECASE)
                for form in forms
            ):
                continue
            return qid, candidate, entity_type, replacements
    return None


def rewrite(text, spans, replacements):
    return apply_spans(text, ((start, end, replacements[text[start:end]]) for start, end, _ in spans))


def make_row(dataset, source, swap, seed):
    qid, candidate, matched_type, replacements = swap
    answers = [rewrite(answer, spans, replacements) for answer, spans in zip(source.answers, source.answer_spans)]
    metadata = {
        "label": candidate["label"],
        "entity_types": candidate["entity_types"],
        "matched_type": matched_type,
        "popularity": candidate.get("popularity"),
        "seed": seed,
        "alias_replacements": replacements,
    }
    return (
        dataset, source.question_id, rewrite(source.question, source.question_spans, replacements),
        rewrite(source.context, source.context_spans, replacements), json.dumps(answers, ensure_ascii=False),
        source.answer_type, source.qid, qid, json.dumps(metadata, ensure_ascii=False),
    )


def write_output(path, rows):
    """Publish a complete database after all rows have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        with closing(sqlite3.connect(staged)) as db, db:
            db.execute("""
                CREATE TABLE real_answer_benchmark (
                    ds TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    ds_question TEXT NOT NULL,
                    context TEXT NOT NULL,
                    ds_answers TEXT NOT NULL,
                    answer_type TEXT NOT NULL,
                    source_qid TEXT NOT NULL,
                    ent_qid TEXT NOT NULL,
                    wikidata TEXT NOT NULL,
                    PRIMARY KEY (ds, question_id)
                )
            """)
            db.executemany("INSERT INTO real_answer_benchmark VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        path.hardlink_to(staged)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("squad", "nq"), default="squad")
    parser.add_argument("--input-db", type=Path, help="Original validated benchmark database.")
    parser.add_argument("--mappings-db", type=Path, help="Saved fictional entity mappings.")
    parser.add_argument("--wikidata-dump", type=Path, default=DUMP_PATH)
    parser.add_argument("--output-db", type=Path, help="New real-answer SQLite database.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset = args.dataset
    input_db = args.input_db or ROOT / "entity_benchmark" / f"{dataset}_entity_benchmark_apple_validated.sqlite"
    mappings_db = args.mappings_db or mappings_path(dataset)
    output_db = args.output_db or substituted_path(dataset, "real_answer")
    if any(paths_match(output_db, path) for path in (input_db, mappings_db, args.wikidata_dump)):
        parser.error("Choose an output path separate from the inputs.")
    if output_db.exists() or output_db.is_symlink():
        parser.error(f"Output already exists: {output_db}. Choose a new --output-db.")
    for path in (input_db, mappings_db, args.wikidata_dump):
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")

    saved = load_accepted_mappings(mappings_db, dataset)
    entries = ValidatedBenchmarkDatabase(input_db, read_only=True).get_all_entries()
    skipped = Counter()
    sources = []
    for entry in sorted(entries, key=lambda entry: entry["question_id"]):
        if entry["ds"] != dataset:
            continue
        if entry["answer_type"] not in ANSWER_TYPES:
            skipped["unsupported answer type"] += 1
            continue
        row = saved.get(entry["question_id"])
        if row is None:
            skipped["no accepted mapping"] += 1
            continue
        if not entry["ent_qid"]:
            skipped["no source QID"] += 1
            continue
        try:
            sources.append(select_source(entry, row))
        except ValueError as error:
            skipped[str(error)] += 1

    print(f"Resolved {len(sources)} rows to one answer entity. Looking up source QIDs.", flush=True)
    source_records = load_source_entities(args.wikidata_dump, {source.qid for source in sources})
    typed_sources = []
    wanted_types = set()
    for source in sources:
        record = source_records.get(source.qid, {})
        types = set(record.get("entity_types", ()))
        if not record.get("label") or not types:
            skipped["source QID has no label or types in the dump"] += 1
        elif (HUMAN in types) != (source.answer_type == "PERSON"):
            skipped["source QID type conflicts with the benchmark answer type"] += 1
        else:
            types = {HUMAN} if source.answer_type == "PERSON" else types
            typed_sources.append((source, record, types))
            wanted_types.update(types)

    print(f"Sampling candidates from {len(wanted_types)} Wikidata classes.", flush=True)
    rng = random.Random(args.seed)
    pools, counts = collect_candidates(args.wikidata_dump, wanted_types, rng)
    rows = []
    for source, record, types in typed_sources:
        swap = choose_swap(source, record, types, pools, counts, rng)
        if swap is None:
            skipped["no compatible replacement in the sampled Wikidata pool"] += 1
            continue
        rows.append(make_row(dataset, source, swap, args.seed))
    write_output(output_db, rows)
    print(f"Saved {len(rows)} real-answer triplets to {output_db}.")
    for reason, count in sorted(skipped.items()):
        print(f"Skipped {count} ({reason}).")


if __name__ == "__main__":
    main()

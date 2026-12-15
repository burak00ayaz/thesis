"""Score matched NQ predictions and write four tables of accuracy, gain and mean token cost."""
import csv
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.nq_comparison import STUDY, OUT, METHODS, key, nq_rows
from experiments.summarize_channels import predictions
from metrics.exact_match import compute_exact_match
from parser import BenchmarkExperiment
from results_db.new_db import ExperimentResultsDatabase

MODELS = {"pisco": "PISCO", "xrag": "xRAG", "mistral": "Mistral", "mistral_closed_book": "Mistral (closed book)"}
COLUMNS = dict(zip(("none", *METHODS),
                   ("No channel", "Lingua 4%", "Lingua 10%", "Lingua 25%", "GLiNER", "spaCy", "Span"), strict=True))


def baselines(questions):
    for experiment in BenchmarkExperiment:
        for model in ("mistral", "mistral_closed_book"):
            path = Path("results/nq") / experiment.value / "no_side_channel" / f"{model}.sqlite"
            for row in ExperimentResultsDatabase(path, read_only=True).get_all_entries():
                pair = experiment.value, row["question_id"]
                if pair not in questions:
                    continue
                q = questions[pair]
                expected_context = [] if model.endswith("closed_book") else [q["context"]]
                if (q["answers"] != row["ds_answers"] or q["question"] != row["ds_question"]
                        or row["ds_context"] != expected_context):
                    raise ValueError(f"Stale Mistral baseline for {pair}")
                yield dict(experiment=pair[0], id=pair[1], model=model, method="none", tokens=0,
                           output=row["model_output"], correct=row["answer_in_output"])


def records(questions):
    yield from baselines(questions)
    for row in predictions(STUDY):
        if row["dataset"] == "nq" and row["method"] in COLUMNS:
            yield row
    for model in ("mistral", "pisco", "xrag"):
        with (OUT / f"{model}.jsonl").open() as file:
            for row in map(json.loads, file):
                mode = "side-channel-only" if model == "mistral" else "passage"
                if row["model"] != model or row["mode"] != mode or row["dataset"] != "nq":
                    raise ValueError(f"Wrong model or context mode for {key(row)}")
                yield row


def summarize(questions, rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["experiment"], row["model"], row["method"]]
        score = compute_exact_match(row["output"], questions[key(row)]["answers"])
        if row["id"] in group or score != row["correct"]:
            raise ValueError(f"Duplicate or incorrect saved score for {key(row)}")
        group[row["id"]] = row

    for experiment in BenchmarkExperiment:
        name = experiment.value
        ids = {qid for e, qid in questions if e == name}
        for model in MODELS:
            for method in COLUMNS:
                if model == "mistral_closed_book" and method != "none":
                    continue
                entries = groups[name, model, method]
                reference = "mistral_closed_book" if model == "mistral" else model
                base = groups[name, reference, "none"]
                if not ids or entries.keys() != ids or base.keys() != ids:
                    raise ValueError(f"Unpaired results for {name} {model} {method}")
                wins = sum(r["correct"] and not base[q]["correct"] for q, r in entries.items())
                losses = sum(not r["correct"] and base[q]["correct"] for q, r in entries.items())
                correct = sum(r["correct"] for r in entries.values())
                yield dict(experiment=name, model=model, method=method, correct=correct, n=len(ids),
                           accuracy_pct=100 * correct / len(ids), reference=reference,
                           gain_pp=100 * (wins - losses) / len(ids), wins=wins, losses=losses,
                           mean_tokens=mean(r["tokens"] for r in entries.values()))


def full_lengths(questions):
    from lexical_side_channel.tokens import decoder_tokenizer
    from models.model import Model

    tokenizer = decoder_tokenizer(Model.MISTRAL)
    lengths = defaultdict(list)
    for (name, _), q in questions.items():
        lengths[name].append(len(tokenizer.encode(q["context"], add_special_tokens=False)))
    return {name: mean(values) for name, values in lengths.items()}


def markdown(summary):
    yield "# Natural Questions · Side-channel comparison\n"
    yield ("[PDF tables](nq_accuracy.pdf) · [Excel workbook](nq_accuracy.xlsx) · [Numeric results](summary.csv)\n")
    yield ("Each cell shows **accuracy (correct/100)**, mean channel tokens and the change in percentage points. "
           "PISCO and xRAG use their own no-channel baseline. Mistral uses closed book as the baseline.\n")
    yield ("Mistral receives the full passage in the no-channel column and only the channel text in the other "
           "columns. Closed book receives the question alone. A dash means the configuration does not apply.\n")
    data = {(r["experiment"], r["model"], r["method"]): r for r in summary}
    for experiment in BenchmarkExperiment:
        yield f"## {experiment.value}\n"
        yield "| Model | " + " | ".join(COLUMNS.values()) + " |"
        yield "| --- |" + " ---: |" * len(COLUMNS)
        for model, label in MODELS.items():
            cells = []
            for method in COLUMNS:
                row = data.get((experiment.value, model, method))
                if row is None:
                    cells.append("—")
                    continue
                score = f"{row['accuracy_pct']:.0f}% ({row['correct']}/{row['n']})"
                if row["passage_tokens"] != "":
                    score += f"<br>Full text · {row['passage_tokens']:.2f} tok"
                elif method != "none":
                    score += f"<br>{row['mean_tokens']:.2f} tok · {row['gain_pp']:+.0f} pp"
                cells.append(score)
            yield f"| {label} | " + " | ".join(cells) + " |"
        yield ""
    yield "## Reading the comparison\n"
    yield ("The sample matches the [span study](../span_study/README.md) at 100 questions per NQ variant. "
           "Scores use normalized reference containment. The no-channel column uses zero side-channel tokens. "
           "Means include empty outputs. PISCO and xRAG costs include prompt labels and separators. "
           "Mistral costs count raw channel text, excluding prompt framing. Lingua preserves chunk separators, "
           "so changing the model's chunking can change both its output and length. "
           "The span reader sees the question and passage. The other selectors see the passage only.\n")
    yield "The [CSV](summary.csv) includes paired wins and losses and uses the same reference for each model throughout."
    yield ("\nTo regenerate the tables from saved predictions run `.venv/bin/python -m experiments.nq_tables`. "
           "For new predictions, run `.venv/bin/python -m experiments.nq_comparison STAGE` with stages "
           "`prepare`, `mistral`, `pisco` and `xrag` in order. Pass the same `--directory PATH` to each stage "
           "and to the table command to use a fresh output directory. "
           "The soft model runs add the 25% configuration to the earlier study.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=OUT)
    OUT = cli.parse_args().directory
    questions = {key(r): r for r in nq_rows()}
    summary = list(summarize(questions, records(questions)))
    passage_lengths = full_lengths(questions)
    for row in summary:
        full = row["model"] == "mistral" and row["method"] == "none"
        row["passage_tokens"] = passage_lengths[row["experiment"]] if full else ""
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    (OUT / "README.md").write_text("\n".join(markdown(summary)) + "\n")

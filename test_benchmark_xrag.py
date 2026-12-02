from pathlib import Path

from entity_benchmark.db import ValidatedBenchmarkDatabase, PopSubstitutedBenchmarkDatabase, ImaginarySubstitutedBenchmarkDatabase
from models.model import Model, get_model
from models.PISCO.context_chunker import get_context_chunks
from results_db.new_db import ExperimentResultsDatabase
from metrics.exact_match import compute_exact_match
from corpus.types import Triplet

model_enum = Model.XRAG
dataset = "nq"

experiments = {
    f"{dataset}_entity_centric_benchmark": {
        "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/{dataset}_entity_benchmark_apple_validated.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{model_enum.value}_entity_centric_benchmark_results.sqlite")),
    },
    f"{dataset}_popularity_substitution_benchmark": {
        "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/{dataset}_pop_substituted.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{model_enum.value}_popularity_substitution_benchmark_results.sqlite")),
    },
    f"{dataset}_imaginary_substitution_benchmark": {
        "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/{dataset}_imaginary_substituted.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{model_enum.value}_imaginary_substitution_benchmark_results.sqlite"))
    }
}

current_experiment = experiments[f"{dataset}_imaginary_substitution_benchmark"]


skip_questions_info = {
    "nq": [
        "754",  # this NQ question results in a memory error for PISCO, so we skip it for now for all models
    ],
    "squad": []
}

###################################################################################################################################

model = get_model(model_enum)

db = current_experiment["db"]
entries = db.get_all_entries()
print(f"Total entries: {len(entries)}")

results_db = current_experiment["out_db"]
existing_results = [entry["question_id"] for entry in results_db.get_all_entries()]

skip_questions = skip_questions_info[dataset]

created = 0
questions = []
triplets = []

for i, entry in enumerate(entries):
    ds_id = entry["ds"]
    question_id = entry["question_id"]
    question = entry["ds_question"]
    answers = entry["ds_answers"]
    entity_info = {
        "answer_type": entry["answer_type"],
        "ent_qid": entry["ent_qid"],
        "wikidata": entry["wikidata"],
    }

    if isinstance(db, ValidatedBenchmarkDatabase):
        context = entry["ds_context"]
        experiment_specific = {}
    elif isinstance(db, PopSubstitutedBenchmarkDatabase):
        question_id = question_id + "_" + entry["bin"] # question ids need to be unique for xrag
        if entry["bin"] == "original":
            continue  # Skip original bin for popularity substitution benchmark
        context = entry["context"]
        experiment_specific = {
            "bin": entry["bin"],
        }
    elif isinstance(db, ImaginarySubstitutedBenchmarkDatabase):
        if entry["variant"] == "original":
            continue  # Skip original variant for imaginary substitution benchmark
        context = entry["context"]
        experiment_specific = {
            "variant": entry["variant"],
        }

    if existing_results and question_id in existing_results:
        print(f"Skipping entry {i + 1}/{len(entries)} (already processed)")
        continue
    if question_id in skip_questions:
        print(f"Skipping entry {i + 1}/{len(entries)} (skipped)")
        continue
    print(f"Processing entry {i + 1}/{len(entries)}")

    if model_enum == Model.XRAG:
        context = get_context_chunks(context, chunk_size=175)
    else:
        raise ValueError(f"Unsupported model: {model_enum}")


    questions.append(
        {
            "ds_id": ds_id,
            "question_id": question_id,
            "ds_question": question,
            "ds_context": context,
            "ds_answers": answers,
            "model": model_enum.value,
            "entity_info": entity_info,
            "experiment_specific": experiment_specific,
        }
    )

    triplets.append(
        Triplet(
            dataset=ds_id,
            question_id=question_id,
            context=context,
            question=question,
            answer=None
        )
    )

    created += 1
    if created >= 2000:
        break  # Limit to 2000 entries for testing purposes



outputs = model.answer_questions_batch(triplets)

for (entry, output) in zip(questions, outputs):
    answers = entry["ds_answers"]
    exact_match = compute_exact_match(model_output=output, gold_answers=answers)

    results_db.save_entry(
        {
            "ds_id": entry["ds_id"],
            "question_id": entry["question_id"],
            "ds_question": entry["ds_question"],
            "ds_context": entry["ds_context"],
            "ds_answers": entry["ds_answers"],
            "model": entry["model"],
            "model_output": output,
            "answer_in_output": exact_match,
            "entity_info": entry["entity_info"],
            "experiment_specific": entry["experiment_specific"],
        }
    )
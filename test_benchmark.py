from pathlib import Path

from entity_benchmark.db import ValidatedBenchmarkDatabase, PopSubstitutedBenchmarkDatabase, ImaginarySubstitutedBenchmarkDatabase
from lexical_side_channel.lsc import LexicalSideChannelBaseline, get_lexical_side_channel_method
from models.model import Model, get_model
from models.PISCO.context_chunker import get_context_chunks
from results_db.new_db import ExperimentResultsDatabase
from metrics.exact_match import compute_exact_match

model_enum = Model.MISTRAL
dataset = "squad"
lexical_side_channel_method_enum = None  # Set to LexicalSideChannelBaseline.LINGUA_LSC to enable Lingua.
lexical_side_channel_rate = None  # Set a Lingua retention rate, e.g. 0.25, or use its default.

side_channel_method = None
results_model_name = model_enum.value
if lexical_side_channel_method_enum is not None:
    side_channel_method = get_lexical_side_channel_method(
        lexical_side_channel_method_enum,
        rate=lexical_side_channel_rate,
    )
    results_model_name += f"_{lexical_side_channel_method_enum.value}"
    if lexical_side_channel_method_enum == LexicalSideChannelBaseline.LINGUA_LSC:
        results_model_name += f"_rate{side_channel_method.rate}"
elif lexical_side_channel_rate is not None:
    raise ValueError("Select the Lingua side channel to configure a retention rate")

experiments = {
    f"{dataset}_entity_centric_benchmark": {
        "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/{dataset}_entity_benchmark_apple_validated.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{results_model_name}_entity_centric_benchmark_results.sqlite")),
    },
    f"{dataset}_popularity_substitution_benchmark": {
        "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/{dataset}_pop_substituted.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{results_model_name}_popularity_substitution_benchmark_results.sqlite")),
    },
    f"{dataset}_imaginary_substitution_benchmark": {
        "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/{dataset}_imaginary_substituted.sqlite")),
        "out_db": ExperimentResultsDatabase(Path(f"results/{dataset}/{results_model_name}_imaginary_substitution_benchmark_results.sqlite"))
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
existing_results = {
    (entry["question_id"], entry["experiment_specific"].get("bin"))
    for entry in results_db.get_all_entries()
}

skip_questions = skip_questions_info[dataset]

created = 0

for i, entry in enumerate(entries):
    result_key = (entry["question_id"], entry.get("bin"))
    if result_key in existing_results:
        print(f"Skipping entry {i + 1}/{len(entries)} (already processed)")
        continue
    if entry["question_id"] in skip_questions:
        print(f"Skipping entry {i + 1}/{len(entries)} (skipped)")
        continue
    print(f"Processing entry {i + 1}/{len(entries)}")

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

    if model_enum == Model.PISCO:
        context = get_context_chunks(context, chunk_size=128)
    elif model_enum == Model.MISTRAL:
        context = [context]  # Mistral expects a single string context, not a list of chunks

    input_question = question
    if side_channel_method is not None:
        side_channel = side_channel_method.process(context)
        if side_channel:
            input_question = f"{side_channel} {question}"
        experiment_specific["lexical_side_channel_method"] = lexical_side_channel_method_enum.value
        experiment_specific["lexical_side_channel_output"] = side_channel
        if lexical_side_channel_method_enum == LexicalSideChannelBaseline.LINGUA_LSC:
            experiment_specific["lexical_side_channel_rate"] = side_channel_method.rate

    output = model.answer_question(input_question, context)
    exact_match = compute_exact_match(model_output=output, gold_answers=answers)

    results_db.save_entry(
        {
            "ds_id": ds_id,
            "question_id": question_id,
            "ds_question": question,
            "ds_context": context,
            "ds_answers": answers,
            "model": model_enum.value,
            "model_output": output,
            "answer_in_output": exact_match,
            "entity_info": entity_info,
            "experiment_specific": experiment_specific,
        }
    )
    existing_results.add(result_key)
    created += 1
    if created >= 2000:
        break  # Limit to 2000 entries for testing purposes

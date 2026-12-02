from pathlib import Path

from entity_benchmark.db import ValidatedBenchmarkDatabase, PopSubstitutedBenchmarkDatabase, ImaginarySubstitutedBenchmarkDatabase
from results_db.new_db import ExperimentResultsDatabase
from models.model import Model, get_model



experiments = {
    "nq": {
        "pisco": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/nq_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/pisco_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/pisco_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/pisco_imaginary_substitution_benchmark_results.sqlite"))
            }
        },
        "mistral": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/nq_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/mistral_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/mistral_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/mistral_imaginary_substitution_benchmark_results.sqlite"))
            }
        },
        "xrag": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/nq_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/xrag_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/xrag_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/nq_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/nq/xrag_imaginary_substitution_benchmark_results.sqlite"))
            }
        }
    },
    "squad": {
        "pisco": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/squad_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/pisco_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/pisco_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/pisco_imaginary_substitution_benchmark_results.sqlite"))
            }
        },
        "mistral": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/squad_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/mistral_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/mistral_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/mistral_imaginary_substitution_benchmark_results.sqlite"))
            }
        },
        "xrag": {
            "entity_centric_benchmark": {
                "db": ValidatedBenchmarkDatabase(Path(f"entity_benchmark/squad_entity_benchmark_apple_validated.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/xrag_entity_centric_benchmark_results.sqlite")),
            },
            "popularity_substitution_benchmark": {
                "db": PopSubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_pop_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/xrag_popularity_substitution_benchmark_results.sqlite")),
            },
            "imaginary_substitution_benchmark": {
                "db": ImaginarySubstitutedBenchmarkDatabase(Path(f"entity_benchmark/substitution/squad_imaginary_substituted.sqlite")),
                "out_db": ExperimentResultsDatabase(Path(f"results/squad/xrag_imaginary_substitution_benchmark_results.sqlite"))
            }
        }
    }
}


###################################################################################################################################



def entity_centric_eval(model: str, dataset: str):
    print(80 * "-")
    print(f"Evaluating entity-centric benchmark for model {model.upper()} on dataset {dataset.upper()}")

    current_experiment = experiments[dataset][model]["entity_centric_benchmark"]
    results_db = current_experiment["out_db"]
    entries = results_db.get_all_entries()

    print(f"Total entries: {len(entries)}")

    correct_count = [entry for entry in entries if entry["answer_in_output"]]
    print(f"General accuracy: {len(correct_count) / len(entries) * 100:.2f}%")

    # answer_type specific accuracy
    answer_types = set(entry["entity_info"]["answer_type"] for entry in entries)

    for answer_type in answer_types:
        type_entries = [entry for entry in entries if entry["entity_info"]["answer_type"] == answer_type]
        type_correct = [entry for entry in type_entries if entry["answer_in_output"]]
        print(f"Accuracy for {answer_type}: {len(type_correct)}/{len(type_entries)}: {len(type_correct) / len(type_entries) * 100:.2f}%")



def popularity_subst_eval(model: str, dataset: str):
    print(80 * "-")
    print(f"Evaluating popularity substitution benchmark for model {model.upper()} on dataset {dataset.upper()}")

    current_experiment = experiments[dataset][model]["popularity_substitution_benchmark"]
    results_db = current_experiment["out_db"]
    entries = results_db.get_all_entries()

    bins = ["1", "2", "3", "4", "5"]

    for bin in bins:
        bin_entries = [entry for entry in entries if entry["experiment_specific"]["bin"] == bin]
        correct_count = [entry for entry in bin_entries if entry["answer_in_output"]]
        print(f"Accuracy for popularity bin {bin}: {len(correct_count)}/{len(bin_entries)}: {len(correct_count) / len(bin_entries) * 100:.2f}%")

    # get results for the original bin
    db = current_experiment["db"]
    original_bin_ids = [entry["question_id"] for entry in db.get_all_entries() if entry["bin"] == "original"]

    entity_centric_results_db = experiments[dataset][model]["entity_centric_benchmark"]["out_db"]
    original_bin_entries = [entry for entry in entity_centric_results_db.get_all_entries() if entry["question_id"] in original_bin_ids]

    original_bin_correct = [entry for entry in original_bin_entries if entry["answer_in_output"]]
    print(f"original bin results: {len(original_bin_correct)}/{len(original_bin_entries)}: {len(original_bin_correct) / len(original_bin_entries) * 100:.2f}%")



def imaginary_subst_eval(model: str, dataset: str):
    print(80 * "-")
    print(f"Evaluating imaginary substitution benchmark for model {model.upper()} on dataset {dataset.upper()}")

    current_experiment = experiments[dataset][model]["imaginary_substitution_benchmark"]
    results_db = current_experiment["out_db"]
    entries = results_db.get_all_entries()

    # validate all entries have the variant 'imaginary'
    assert all(entry["experiment_specific"]["variant"] == "imaginary" for entry in entries), "Not all entries have the variant 'imaginary'"

    # get original variants
    question_ids = set(entry["question_id"] for entry in entries)
    entity_centric_results_db = experiments[dataset][model]["entity_centric_benchmark"]["out_db"]
    original_entries = [entry for entry in entity_centric_results_db.get_all_entries() if entry["question_id"] in question_ids]

    print(f"Total entries: {len(entries)}")
    print(f"Total original entries: {len(original_entries)}")

    img_correct_count = [entry for entry in entries if entry["answer_in_output"]]
    orig_correct_count = [entry for entry in original_entries if entry["answer_in_output"]]

    for label, group in (("Imaginary substitutions", entries), ("Original variants", original_entries)):
        total = len(group)
        correct = sum(1 for entry in group if entry["answer_in_output"])
        accuracy = f"{correct / total * 100:.2f}%" if total else "N/A"
        print(f"{label} accuracy: {correct}/{total}: {accuracy}")




print(80 * "=")
print("SQUAD EVALUATION")

entity_centric_eval(model='mistral', dataset='squad')
entity_centric_eval(model='pisco', dataset='squad')
entity_centric_eval(model='xrag', dataset='squad')

popularity_subst_eval(model='mistral', dataset='squad')
popularity_subst_eval(model='pisco', dataset='squad')
popularity_subst_eval(model='xrag', dataset='squad')

imaginary_subst_eval(model='mistral', dataset='squad')
imaginary_subst_eval(model='pisco', dataset='squad')
imaginary_subst_eval(model='xrag', dataset='squad')

print(80 * "=")
print("NQ EVALUATION")

entity_centric_eval(model='mistral', dataset='nq')
entity_centric_eval(model='pisco', dataset='nq')
entity_centric_eval(model='xrag', dataset='nq')

popularity_subst_eval(model='mistral', dataset='nq')
popularity_subst_eval(model='pisco', dataset='nq')
popularity_subst_eval(model='xrag', dataset='nq')

imaginary_subst_eval(model='mistral', dataset='nq')
imaginary_subst_eval(model='pisco', dataset='nq')
imaginary_subst_eval(model='xrag', dataset='nq')


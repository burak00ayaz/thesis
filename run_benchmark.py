from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from sqlite3 import DatabaseError

from corpus.types import Dataset, Triplet
from dataset_augmentation.outputs import load_real_answer_entries, substituted_path
from entity_benchmark.db import (
    ImaginarySubstitutedBenchmarkDatabase,
    ValidatedBenchmarkDatabase,
)
from lexical_side_channel.lingua.lingua_lsc import DEFAULT_RETENTION_RATE
from lexical_side_channel.lsc import LexicalSideChannelBaseline, get_lexical_side_channel_method
from metrics.exact_match import compute_exact_match
from models.model import Model, get_model
from parser import BenchmarkExperiment, ContextMode, QidPolicy, parse_args
from results_db.benchmark_paths import benchmark_results_path
from results_db.new_db import ExperimentResultsDatabase


def load_benchmark_entries(dataset, experiment, qid_policy):
    if experiment == BenchmarkExperiment.ENTITY_CENTRIC:
        suffix = "not_enforced" if qid_policy == QidPolicy.NOT_ENFORCED else "validated"
        path = Path("entity_benchmark") / f"{dataset}_entity_benchmark_apple_{suffix}.sqlite"
    else:
        path = substituted_path(dataset, experiment.value)
    if not path.is_file():
        raise SystemExit(f"Benchmark input database does not exist: {path}")
    try:
        if experiment == BenchmarkExperiment.ENTITY_CENTRIC:
            return ValidatedBenchmarkDatabase(path, read_only=True).get_all_entries()
        if experiment == BenchmarkExperiment.REAL_ANSWER:
            return load_real_answer_entries(path)
        entries = ImaginarySubstitutedBenchmarkDatabase(path, read_only=True).get_all_entries()
        return [entry for entry in entries if entry["variant"] == "imaginary"]
    except DatabaseError as error:
        raise SystemExit(f"Cannot load benchmark input {path}: {error}") from None


def main():
    args = parse_args()
    model_enum = args.model
    dataset = args.dataset
    entries = load_benchmark_entries(dataset, args.experiment, args.qid_policy)

    context_key = "ds_context" if args.experiment == BenchmarkExperiment.ENTITY_CENTRIC else "context"
    offline = args.side_channel == LexicalSideChannelBaseline.SPAN_OFFLINE
    run_metadata = {"experiment": args.experiment.value}
    if model_enum == Model.MISTRAL:
        from models.Mistral.mistral_model import MistralModel

        run_metadata["mistral_inference"] = {
            "dtype": str(MistralModel.DTYPE).removeprefix("torch."),
            "max_new_tokens": MistralModel.MAX_NEW_TOKENS,
            "batch_size": MistralModel.BATCH_SIZE,
            "long_context_batch_size": MistralModel.LONG_CONTEXT_BATCH_SIZE,
            "long_context_passages": MistralModel.LONG_CONTEXT_PASSAGES,
            "long_context_prompt_tokens": MistralModel.LONG_CONTEXT_PROMPT_TOKENS,
        }
    elif model_enum == Model.PISCO:
        from models.PISCO.pisco_model import PiscoModel

        run_metadata["pisco_inference"] = {
            "dtype": str(PiscoModel.DTYPE).removeprefix("torch."),
            "attn_implementation": PiscoModel.ATTN_IMPLEMENTATION,
            "max_new_tokens": PiscoModel.MAX_NEW_TOKENS,
            "compression_batch_size": PiscoModel.COMPRESSION_BATCH_SIZE,
            "answer_batch_sizes": [
                {"max_passages": limit, "batch_size": size}
                for limit, size in PiscoModel.ANSWER_BATCH_SIZES
            ],
            "decoder_adapter_merged": False,
        }
    elif model_enum == Model.XRAG:
        from models.xRAG.xrag_model import xRAGModel

        run_metadata["xrag_inference"] = {
            "dtype": str(xRAGModel.DTYPE).removeprefix("torch."),
            "attn_implementation": xRAGModel.ATTN_IMPLEMENTATION,
            "max_new_tokens": xRAGModel.MAX_NEW_TOKENS,
            "compression_max_length": xRAGModel.COMPRESSION_MAX_LENGTH,
            "compression_batch_size": xRAGModel.COMPRESSION_BATCH_SIZE,
            "batch_size": xRAGModel.BATCH_SIZE,
        }
    if args.qid_policy == QidPolicy.NOT_ENFORCED:
        run_metadata["qid_policy"] = args.qid_policy.value
    if args.context_mode != ContextMode.PASSAGE:
        run_metadata["context_mode"] = args.context_mode.value
    rate = args.side_channel_rate
    if args.side_channel is not None:
        run_metadata["lexical_side_channel_method"] = args.side_channel.value
        if args.side_channel == LexicalSideChannelBaseline.SPAN_LSC:
            from lexical_side_channel.span_lsc import READER, REVISION, LABEL
            run_metadata["span_config"] = {
                "reader": READER, "revision": REVISION, "budget": args.side_channel_budget, "label": LABEL,
            }
        if args.side_channel == LexicalSideChannelBaseline.LINGUA_LSC:
            if rate is None:
                rate = DEFAULT_RETENTION_RATE
            run_metadata["lexical_side_channel_rate"] = rate

    output_path = args.output_db or (
        benchmark_results_path(
            dataset, model_enum, args.experiment, args.side_channel, rate,
            budget=args.side_channel_budget, context_mode=args.context_mode, qid_policy=args.qid_policy,
        )
    )
    saved_entries = []
    if args.continue_run:
        if not output_path.is_file():
            raise SystemExit(f"Results database does not exist: {output_path}. Omit --continue to start a new run.")
        results_db = ExperimentResultsDatabase(output_path, open_existing=True)
        try:
            saved_entries = results_db.get_all_entries()
        except DatabaseError as error:
            raise SystemExit(f"Cannot resume {output_path}: {error}") from None

    remaining = {}
    for entry in entries:
        question_id = entry["question_id"]
        # This NQ question causes a memory error for PISCO.
        if entry["ds"] == dataset and not (dataset == "nq" and question_id == "754"):
            remaining.setdefault(question_id, entry)
    for saved in saved_entries:
        remaining.pop(saved["question_id"], None)
    entries = list(remaining.values())[:args.limit]

    if offline:
        from lexical_side_channel.span_offline import DEFAULT_INDEX, lookup
        # Resolve all pending passages before chunking or creating a new output file.
        try:
            side_channels, run_metadata["span_config"] = lookup(
                (r[context_key] for r in entries), args.side_channel_budget,
                args.side_channel_index or DEFAULT_INDEX,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    if args.continue_run:
        for saved in saved_entries:
            metadata = saved["experiment_specific"]
            saved_experiment = metadata.get("experiment")
            if saved_experiment is None and "bin" not in metadata and "variant" not in metadata:
                # Entity-centric runs created before the experiment name was stored.
                saved_experiment = BenchmarkExperiment.ENTITY_CENTRIC.value
            if (
                saved["ds_id"] != dataset
                or saved["model"] != model_enum.value
                or saved_experiment != args.experiment.value
                or metadata.get("qid_policy", QidPolicy.ENFORCED.value) != args.qid_policy.value
                or metadata.get("lexical_side_channel_method") != run_metadata.get("lexical_side_channel_method")
                or metadata.get("lexical_side_channel_rate") != rate
                or metadata.get("span_config") != run_metadata.get("span_config")
                or metadata.get("context_mode", ContextMode.PASSAGE.value) != args.context_mode.value
                or metadata.get("mistral_inference") != run_metadata.get("mistral_inference")
                or metadata.get("pisco_inference") != run_metadata.get("pisco_inference")
                or metadata.get("xrag_inference") != run_metadata.get("xrag_inference")
            ):
                raise SystemExit(f"Results database does not match the requested experiment configuration: {output_path}")
        print(f"Continuing {output_path} with {len(saved_entries)} saved entries.", flush=True)
    else:
        try:
            results_db = ExperimentResultsDatabase(output_path, create_new=True)
        except FileExistsError:
            raise SystemExit(
                f"Results path already exists: {output_path}. Use --continue to resume or --output-db with a new path."
            ) from None

    print(f"Total entries: {len(entries)}")
    if model_enum in (Model.PISCO, Model.XRAG):
        from models.PISCO.context_chunker import get_context_chunks

    batch_entries = []
    for i, entry in enumerate(entries, start=1):
        question_id = entry["question_id"]
        print(f"Preparing entry {i}/{len(entries)}")

        context = entry[context_key]
        if args.context_mode == ContextMode.CLOSED_BOOK:
            context = []
        elif model_enum == Model.PISCO:
            context = get_context_chunks(context, chunk_size=128)
        elif model_enum == Model.XRAG:
            context = get_context_chunks(context, chunk_size=175)
        else:
            context = [context]

        entity_info = {key: entry[key] for key in ("answer_type", "ent_qid", "wikidata")}
        if "source_qid" in entry:
            entity_info["source_qid"] = entry["source_qid"]
        row = {
            "ds_id": entry["ds"],
            "question_id": question_id,
            "ds_question": entry["ds_question"],
            "ds_context": context,
            "ds_answers": entry["ds_answers"],
            "model": model_enum.value,
            "entity_info": entity_info,
            "experiment_specific": dict(run_metadata),
        }
        batch_entries.append(row)

    if not batch_entries:
        print("No remaining eligible entries.")
        return

    if args.side_channel is not None:
        if not offline:
            print(f"Preparing {len(batch_entries)} side channels.", flush=True)
            contexts = [row["ds_context"] for row in batch_entries]
            # The worker exits before inference, releasing its entire CUDA context.
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
                side_channels = executor.submit(
                    build_side_channels, args.side_channel, rate, contexts,
                    [row["ds_question"] for row in batch_entries], args.side_channel_budget,
                ).result()
        from lexical_side_channel.tokens import decoder_tokenizer, extra_tokens

        tokenizer = decoder_tokenizer(model_enum)
        for row, side_channel in zip(batch_entries, side_channels, strict=True):
            metadata = row["experiment_specific"]
            metadata["lexical_side_channel_output"] = side_channel
            if args.context_mode == ContextMode.SIDE_CHANNEL_ONLY:
                cost = len(tokenizer.encode(side_channel, add_special_tokens=False))
            else:
                cost = extra_tokens(tokenizer, model_enum, row["ds_question"], model_question(row))
            if args.side_channel_budget is not None and cost > args.side_channel_budget:
                raise ValueError(f"Side channel exceeded budget for question {row['question_id']}")
            metadata["lexical_side_channel_tokens"] = cost

    print(f"Running inference on {len(batch_entries)} entries.", flush=True)
    model = get_model(model_enum)
    triplets = []
    for row in batch_entries:
        question = model_question(row)
        context = row["ds_context"]
        if args.context_mode == ContextMode.SIDE_CHANNEL_ONLY:
            question = row["ds_question"]
            context = [row["experiment_specific"]["lexical_side_channel_output"]]
        triplets.append(Triplet(Dataset(dataset), row["question_id"], context, question, None))

    for completed, (index, output) in enumerate(model.iter_batch_answers(triplets), start=1):
        row = batch_entries[index]
        save_answer(results_db, row, output)
        print(f"Inference completed {completed}/{len(batch_entries)} (question {row['question_id']})", flush=True)


def build_side_channels(method, rate, contexts, questions, budget=None):
    side_channel_method = get_lexical_side_channel_method(method, rate=rate, budget=budget)
    return side_channel_method.process_batch(contexts, questions)


def model_question(row):
    question = row["ds_question"]
    side_channel = row["experiment_specific"].get("lexical_side_channel_output")
    if row["experiment_specific"].get("lexical_side_channel_method") == LexicalSideChannelBaseline.SPAN_LSC.value:
        from lexical_side_channel.span_lsc import with_span
        return with_span(question, side_channel)
    return f"{side_channel} {question}" if side_channel else question


def save_answer(results_db, row, output):
    results_db.save_entry({
        **row,
        "model_output": output,
        "answer_in_output": compute_exact_match(model_output=output, gold_answers=row["ds_answers"]),
    })


if __name__ == "__main__":
    main()

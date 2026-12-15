from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from enum import Enum
from pathlib import Path

from lexical_side_channel.lsc import LexicalSideChannelBaseline
from models.model import Model


class ContextMode(Enum):
    PASSAGE = "passage"
    SIDE_CHANNEL_ONLY = "side-channel-only"
    CLOSED_BOOK = "closed-book"


class QidPolicy(Enum):
    ENFORCED = "enforced"
    NOT_ENFORCED = "not-enforced"


class BenchmarkExperiment(Enum):
    ENTITY_CENTRIC = "entity_centric_benchmark"
    FICTIONAL_ALL = "fictional_all"
    FICTIONAL_ANSWER = "fictional_answer"
    REAL_ANSWER = "real_answer"


def parse_args(argv: list[str] | None = None, *, evaluation: bool = False):
    parser = ArgumentParser(
        description="Evaluate saved benchmark results." if evaluation else "Configure an entity benchmark run.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", "--model-name", choices=[m.value for m in Model],
                        default=None if evaluation else Model.MISTRAL.value, help="Answering model.")
    parser.add_argument("--dataset", choices=["squad", "nq"], default=None if evaluation else "squad",
                        help="Benchmark dataset.")
    parser.add_argument(
        "--experiment", "--experiment-name",
        choices=[experiment.value for experiment in BenchmarkExperiment],
        default=None if evaluation else BenchmarkExperiment.ENTITY_CENTRIC.value,
        help="Benchmark to run.",
    )
    parser.add_argument(
        "--qid-policy", choices=[policy.value for policy in QidPolicy],
        default=QidPolicy.ENFORCED.value,
        help="Select the QID policy for the entity-centric benchmark.",
    )
    parser.add_argument(
        "--side-channel", "--side-channel-method",
        choices=["none", *(method.value for method in LexicalSideChannelBaseline)],
        default="none", help="Lexical side channel to generate from the passage.",
    )
    parser.add_argument(
        "--context-mode", choices=[mode.value for mode in ContextMode],
        default=ContextMode.PASSAGE.value,
        help="Use the passage, only the side channel (Mistral), or no context (Mistral).",
    )
    parser.add_argument(
        "--side-channel-rate", type=float,
        help="Lingua target retention in (0, 1]. If omitted, Lingua uses 0.25.",
    )
    parser.add_argument(
        "--side-channel-budget", type=int,
        help="Maximum extra Mistral tokens for span_lsc or span_offline, including labels.",
    )
    parser.add_argument(
        "--limit", type=int,
        help="Evaluate the first N saved rows per database." if evaluation else
        "Maximum number of benchmark entries to process.",
    )
    if evaluation:
        parser.add_argument("--results-db", type=Path, help="Evaluate a custom results file. Requires model, dataset, and experiment.")
    else:
        parser.add_argument("--side-channel-index", type=Path, help="Prebuilt SPAN Offline SQLite index.")
        parser.add_argument(
            "--output-db", type=Path,
            help="Path to the SQLite results database. Existing paths require --continue.",
        )
        parser.add_argument(
            "--continue", dest="continue_run", action="store_true",
            help="Resume an existing results database and skip saved entries.",
        )
    args = parser.parse_args(argv)
    args.qid_policy = QidPolicy(args.qid_policy)
    if args.qid_policy == QidPolicy.NOT_ENFORCED:
        if args.experiment not in (None, BenchmarkExperiment.ENTITY_CENTRIC.value):
            parser.error("--qid-policy not-enforced requires the entity-centric benchmark")
        if args.experiment is None:
            args.experiment = BenchmarkExperiment.ENTITY_CENTRIC.value
    if evaluation:
        if args.results_db and not all((args.model, args.dataset, args.experiment)):
            parser.error("--results-db requires --model, --dataset, and --experiment")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.side_channel_rate is not None:
        if args.side_channel != LexicalSideChannelBaseline.LINGUA_LSC.value:
            parser.error("--side-channel-rate requires --side-channel lingua_lsc")
        if not 0 < args.side_channel_rate <= 1:
            parser.error("--side-channel-rate must be greater than 0 and at most 1")

    offline = args.side_channel == LexicalSideChannelBaseline.SPAN_OFFLINE.value
    if not evaluation and args.side_channel_index is not None and not offline:
        parser.error("--side-channel-index requires --side-channel span_offline")
    if offline or args.side_channel == LexicalSideChannelBaseline.SPAN_LSC.value:
        if offline:
            from lexical_side_channel.span_offline import DEFAULT_BUDGET
        else:
            from lexical_side_channel.span_lsc import DEFAULT_BUDGET
        if args.side_channel_budget is None:
            args.side_channel_budget = DEFAULT_BUDGET
        if args.side_channel_budget < 1:
            parser.error("--side-channel-budget must be a positive integer")
    elif args.side_channel_budget is not None:
        parser.error("--side-channel-budget requires --side-channel span_lsc or span_offline")

    args.context_mode = ContextMode(args.context_mode)
    if args.context_mode == ContextMode.SIDE_CHANNEL_ONLY:
        if args.side_channel == "none":
            parser.error("--context-mode side-channel-only requires a side channel")
    if args.context_mode == ContextMode.CLOSED_BOOK and args.side_channel != "none":
        parser.error("--context-mode closed-book requires --side-channel none")
    if args.context_mode in (ContextMode.SIDE_CHANNEL_ONLY, ContextMode.CLOSED_BOOK):
        if args.model not in (None, Model.MISTRAL.value):
            parser.error(f"--context-mode {args.context_mode.value} requires --model mistral")
        args.model = Model.MISTRAL.value

    args.model = Model(args.model) if args.model else None
    args.experiment = BenchmarkExperiment(args.experiment) if args.experiment else None
    args.side_channel = (
        None if args.side_channel == "none" else LexicalSideChannelBaseline(args.side_channel)
    )
    return args


if __name__ == "__main__":
    parse_args()

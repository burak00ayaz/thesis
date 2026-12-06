from pathlib import Path

from lexical_side_channel.lsc import LexicalSideChannelBaseline
from lexical_side_channel.lingua.lingua_lsc import DEFAULT_RETENTION_RATE
from parser import ContextMode, QidPolicy


def benchmark_results_path(
    dataset, model, experiment, side_channel=None, rate=None, *,
    context_mode=ContextMode.PASSAGE, qid_policy=QidPolicy.ENFORCED,
):
    dataset_dir = Path("results") / dataset
    if qid_policy == QidPolicy.NOT_ENFORCED:
        dataset_dir /= "qid_not_enforced"
    directory = dataset_dir / "baseline"
    if side_channel is not None:
        directory = dataset_dir / "side_channels" / side_channel.value
        if side_channel == LexicalSideChannelBaseline.LINGUA_LSC:
            directory /= f"rate_{DEFAULT_RETENTION_RATE if rate is None else rate}"

    if context_mode == ContextMode.CLOSED_BOOK:
        directory = dataset_dir / "closed_book"
    elif context_mode == ContextMode.SIDE_CHANNEL_ONLY:
        directory /= "side_channel_only"

    experiment_name = experiment.value.replace("-", "_")
    return directory / f"{model.value}_{experiment_name}_results.sqlite"

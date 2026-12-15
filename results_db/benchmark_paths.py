from pathlib import Path

from lexical_side_channel.lsc import LexicalSideChannelBaseline
from lexical_side_channel.lingua.lingua_lsc import DEFAULT_RETENTION_RATE
from parser import ContextMode, QidPolicy


def benchmark_results_path(
    dataset, model, experiment, side_channel=None, rate=None, *, budget=None,
    context_mode=ContextMode.PASSAGE, qid_policy=QidPolicy.ENFORCED,
):
    experiment_dir = Path("results") / dataset / experiment.value
    directory = experiment_dir / ("side_channel" if side_channel is not None else "no_side_channel")
    name = [model.value]
    if side_channel is not None:
        name.append(side_channel.value)
        if side_channel == LexicalSideChannelBaseline.LINGUA_LSC:
            name.append(f"rate_{DEFAULT_RETENTION_RATE if rate is None else rate}")
        if side_channel in (LexicalSideChannelBaseline.SPAN_LSC, LexicalSideChannelBaseline.SPAN_OFFLINE):
            if side_channel == LexicalSideChannelBaseline.SPAN_OFFLINE:
                from lexical_side_channel.span_offline import DEFAULT_BUDGET
            else:
                from lexical_side_channel.span_lsc import DEFAULT_BUDGET
            name.append(f"budget_{DEFAULT_BUDGET if budget is None else budget}")
    if context_mode != ContextMode.PASSAGE:
        name.append(context_mode.value.replace("-", "_"))
    if qid_policy == QidPolicy.NOT_ENFORCED:
        name.append("qid_not_enforced")
    return directory / ("_".join(name) + ".sqlite")

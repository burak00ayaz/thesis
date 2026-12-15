"""Generate a vector figure for a thesis from the paired summary."""
import csv
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


STYLES = {
    "none": ("No channel", "o", "#677480"),
    "lingua_lsc@0.04": ("Lingua 4%", "v", "#965099"),
    "lingua_lsc@0.1": ("Lingua 10%", "^", "#724292"),
    "spacy_lsc": ("spaCy", "s", "#21629e"),
    "gliner_lsc": ("GLiNER", "D", "#088375"),
    "span_lsc": ("One span", "*", "#ca4d11"),
}


def plot(directory):
    with (directory / "summary.csv").open() as file:
        summary = list(csv.DictReader(file))

    with (directory / "replay.csv").open() as file:
        replay = list(csv.DictReader(file))

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": "#192d3e"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, model in zip(axes, ["PISCO", "xRAG"]):
        rows = [r for r in summary if r["model"] == model.lower()]
        direct = mean(int(r["channel_contains_gold"]) / int(r["n"]) for r in rows if r["method"] == "span_lsc")
        ax.axhline(direct, ls="--", lw=1, color="#a89789", label="Span alone")
        curve = [r for r in replay if r["model"] == model.lower()]
        ax.plot([float(r["mean_tokens"]) for r in curve], [float(r["accuracy_pct"]) / 100 for r in curve],
                color="#ca4d11", lw=1.5, alpha=0.65, label="Replay")
        for method, (label, marker, color) in STYLES.items():
            records = [r for r in rows if r["method"] == method]
            cost = mean(float(r["mean_tokens"]) for r in records)
            accuracy = mean(int(r["correct"]) / int(r["n"]) for r in records)
            ax.scatter(cost, accuracy, s=205 if marker == "*" else 65,
                       marker=marker, c=color, edgecolors="white", label=label, zorder=3)
        ax.set(title=model, xlabel="Mean additional decoder tokens", ylim=(0.15, 1),
               xlim=(-5, 90), xticks=[0, 20, 40, 60, 80])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#364e62")
        ax.set_axisbelow(True)
        ax.grid(color="#e1e6ea", lw=0.7)
    axes[0].set_ylabel("Mean accuracy across five benchmarks")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(labels),
               columnspacing=0.85, handletextpad=0.4, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(directory / "accuracy_budget.pdf")
    fig.savefig(directory / "accuracy_budget.png", dpi=180)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    plot(cli.parse_args().directory)

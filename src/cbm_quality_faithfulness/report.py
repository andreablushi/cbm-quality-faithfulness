"""The table and the figures of every finished evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    EVALUATE,
    EXPLANATIONS_FILE,
    METRICS_FILE,
    TRAIN,
)

COLORS = {
    "EA+": "#257de0",
    "TopK-Act": "#f47230",
    "TopK-Prod": "#00b894",
    "TopK-Wei": "#f2a600",
    "EA": "#ee7fac",
}


def list_finished_evaluations(output_root: Path) -> list[Path]:
    """Return the folder of every finished evaluation.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        runs: The folders, one per model and explainer, sorted by name.
    """
    return sorted(
        metrics.parent
        for metrics in (output_root / EVALUATE).glob(f"*/*/{METRICS_FILE}")
    )


def summarize_every_metric(output_root: Path) -> pd.DataFrame:
    """Return the metrics of every evaluation.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        metrics: One row per model and explainer, one column per metric.
    """
    return pd.DataFrame(
        {
            "model": run.parent.name,
            "explainer": run.name,
            **json.loads((run / METRICS_FILE).read_text()),
        }
        for run in list_finished_evaluations(output_root)
    )


def plot_every_compactness_curve(output_root: Path, directory: Path) -> None:
    """Draw the share of images explained within each size, one figure per model.

    Args:
        output_root: Where every stage writes its runs.
        directory: Where the figures are written.
    """
    runs = list_finished_evaluations(output_root)
    for name in sorted({run.parent.name for run in runs}):
        figure, axes = plt.subplots(figsize=(5, 3.4), layout="constrained")
        for run in (run for run in runs if run.parent.name == name):
            sizes = pd.read_csv(run / EXPLANATIONS_FILE)["size"]
            axes.ecdf(sizes, label=run.name, color=COLORS.get(run.name), linewidth=2)
        concepts = ConceptBottleneckModel.load(output_root / TRAIN / name).probe.k
        axes.set(
            xlim=(0, concepts * 1.02),
            ylim=(0, 1.02),
            xlabel="Concepts in the explanation, at most",
            ylabel="Share of images explained",
            title=name,
        )
        axes.yaxis.set_major_formatter("{x:.0%}")
        axes.grid(alpha=0.3)
        axes.spines[["top", "right"]].set_visible(False)
        axes.legend(frameon=False)
        figure.savefig(directory / f"compactness_curve_{name}.pdf")
        plt.close(figure)

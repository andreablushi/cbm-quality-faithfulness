"""The scatter of each quality against an outcome, one point per model."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

from cbm_quality_faithfulness.evaluation.correlation import OUTCOMES, QUALITIES
from cbm_quality_faithfulness.evaluation.visualization import PAPER_STYLE


def draw_labelled_scatter(
    axes: Axes, runs: pd.DataFrame, row: NamedTuple, label: str
) -> None:
    """Draw one point per model, labelled by corruption rate, under its correlations.

    Args:
        axes: The panel drawn on.
        runs: The comparable runs.
        row: The correlation of a metric with an outcome.
        label: The name of the metric.
    """
    axes.scatter(runs[row.quality], runs[row.outcome], s=22, color="black")
    for rate, x, y in zip(
        runs["corruption_rate"], runs[row.quality], runs[row.outcome]
    ):
        axes.annotate(
            f"{rate:g}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9
        )
    axes.margins(x=0.12, y=0.1)
    axes.set_title(
        f"Spearman ${row.spearman:.2f}$ ($p = {row.spearman_p:.2g}$)\n"
        f"Pearson ${row.pearson:.2f}$ ($p = {row.pearson_p:.2g}$)",
        fontsize=10,
    )
    axes.set_xlabel(label)


@plt.rc_context(PAPER_STYLE)
def plot_quality_scatters(
    comparable: dict[str, pd.DataFrame], correlations: pd.DataFrame, directory: Path
) -> None:
    """Draw each quality against each outcome, its points labelled by corruption rate.

    Args:
        comparable: The comparable runs, by name.
        correlations: The correlations of these runs.
        directory: Where the figures are written.
    """
    qualities = correlations[correlations["quality"].isin(QUALITIES)]
    for (name, outcome), rows in qualities.groupby(["name", "outcome"]):
        runs = comparable[name]
        figure, panels = plt.subplots(
            2, 3, figsize=(9.5, 6), sharey=True, layout="constrained"
        )
        for axes, row in zip(panels.flat, rows.itertuples()):
            draw_labelled_scatter(axes, runs, row, QUALITIES[row.quality])
        figure.supylabel(OUTCOMES[outcome])
        figure.savefig(directory / f"quality_vs_{outcome}_{name}.pdf")
        plt.close(figure)

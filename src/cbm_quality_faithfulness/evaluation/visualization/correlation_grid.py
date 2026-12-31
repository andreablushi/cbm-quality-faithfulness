"""The grid of correlations, red for negative and blue for positive ones."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from cbm_quality_faithfulness.evaluation.correlation import (
    OUTCOMES,
    QUALITIES,
    correlate_metrics,
)

SIGNS = LinearSegmentedColormap.from_list("signs", ["#ec4647", "#efefef", "#257de0"])
LABELS = QUALITIES | OUTCOMES


def draw_correlation_grid(correlations: pd.DataFrame, title: str, file: Path) -> None:
    """Draw a table of correlations.

    Args:
        correlations: The values, the undefined ones left blank.
        title: The title of the figure.
        file: Where the figure is written.
    """
    height, width = correlations.shape
    figure, axes = plt.subplots(
        figsize=(3 + 0.9 * width, 1.8 + 0.5 * height), layout="constrained"
    )
    image = axes.imshow(correlations, cmap=SIGNS, vmin=-1, vmax=1, aspect="auto")
    for (row, column), value in np.ndenumerate(correlations):
        if np.isfinite(value):
            axes.text(column, row, f"{value:+.2f}", ha="center", va="center")
    columns = [LABELS[metric] for metric in correlations.columns]
    axes.set_xticks(range(width), columns, rotation=30, ha="right")
    axes.set_yticks(range(height), [LABELS.get(row, row) for row in correlations.index])
    axes.spines[:].set_visible(False)
    axes.set_title(title)
    figure.colorbar(image, label="Spearman correlation")
    figure.savefig(file)
    plt.close(figure)


def plot_correlation_grids(
    comparable: dict[str, pd.DataFrame], correlations: pd.DataFrame, directory: Path
) -> None:
    """Draw each outcome against every quality, then every metric against the others.

    Args:
        comparable: The comparable runs, by name.
        correlations: The correlations of these runs.
        directory: Where the figures are written.
    """
    for outcome, rows in correlations.groupby("outcome"):
        draw_correlation_grid(
            rows.pivot(index="name", columns="quality", values="spearman")[
                list(QUALITIES)
            ],
            f"Correlation with: {OUTCOMES[outcome].lower()}",
            directory / f"correlation_with_{outcome}.pdf",
        )
    for name, runs in comparable.items():
        ranks = correlate_metrics(runs)
        below_diagonal = np.tril(np.ones(ranks.shape, dtype=bool), k=-1)
        draw_correlation_grid(
            ranks.where(below_diagonal).iloc[1:, :-1],
            f"{name}, {len(runs)} runs",
            directory / f"correlation_matrix_{name}.pdf",
        )

"""The table of the correlations, ruled like the tables of a paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cbm_quality_faithfulness.evaluation.correlation import OUTCOMES, QUALITIES
from cbm_quality_faithfulness.evaluation.visualization import PAPER_STYLE

COLUMNS = (0.46, 0.60, 0.79, 0.93)


@plt.rc_context(PAPER_STYLE)
def plot_correlation_table(correlations: pd.DataFrame, directory: Path) -> None:
    """Draw the Spearman and Pearson correlations of every quality, a block per name.

    Args:
        correlations: The correlations of the comparable runs.
        directory: Where the figure is written.
    """
    blocks = correlations.groupby("name")
    bottom = 2 + len(blocks) * (len(QUALITIES) + 1)
    figure, axes = plt.subplots(figsize=(6.5, 0.25 * bottom))
    axes.set(xlim=(0, 1), ylim=(bottom, 0))
    axes.axis("off")
    axes.hlines([0, bottom], 0, 1, color="black", linewidth=1.2)
    for number, title in enumerate(OUTCOMES.values()):
        left, right = COLUMNS[2 * number : 2 * number + 2]
        axes.text((left + right) / 2, 0.5, title, ha="center", va="center")
        axes.hlines(1, left - 0.06, right + 0.06, color="black", linewidth=0.5)
        axes.text(left, 1.5, "Spearman", ha="center", va="center")
        axes.text(right, 1.5, "Pearson", ha="center", va="center")
    for number, (name, rows) in enumerate(blocks):
        top = 2 + number * (len(QUALITIES) + 1)
        axes.hlines(top, 0, 1, color="black", linewidth=0.7)
        title = f"{name}, {rows['runs'].iloc[0]} runs"
        axes.text(0, top + 0.5, title, style="italic", va="center")
        table = rows.pivot(
            index="quality", columns="outcome", values=["spearman", "pearson"]
        )
        for line, (quality, label) in enumerate(QUALITIES.items(), start=1):
            axes.text(0.03, top + line + 0.5, label, va="center")
            values = [
                table.loc[quality, (coefficient, outcome)]
                for outcome in OUTCOMES
                for coefficient in ("spearman", "pearson")
            ]
            for column, value in zip(COLUMNS, values):
                axes.text(
                    column, top + line + 0.5, f"${value:.2f}$", ha="center", va="center"
                )
    figure.savefig(directory / "correlation_table.pdf", bbox_inches="tight")
    plt.close(figure)

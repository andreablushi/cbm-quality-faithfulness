"""The scatter of each quality against an outcome, one point per model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from cbm_quality_faithfulness.evaluation.correlation import OUTCOMES, QUALITIES

RATES = LinearSegmentedColormap.from_list("rates", ["#84b9f3", "#257de0", "#0e3d7e"])


def plot_quality_scatters(
    comparable: dict[str, pd.DataFrame], correlations: pd.DataFrame, directory: Path
) -> None:
    """Draw each quality against each outcome, darker where more labels are corrupted.

    Args:
        comparable: The comparable runs, by name.
        correlations: The correlations of these runs.
        directory: Where the figures are written.
    """
    for (name, outcome), rows in correlations.groupby(["name", "outcome"]):
        runs = comparable[name]
        figure, panels = plt.subplots(
            2, 3, figsize=(9.5, 6), sharey=True, layout="constrained"
        )
        for axes, row in zip(panels.flat, rows.itertuples()):
            points = axes.scatter(
                runs[row.quality],
                runs[outcome],
                s=64,
                c=runs["rate"],
                cmap=RATES,
                edgecolors="white",
            )
            axes.set_title(
                f"Spearman {row.spearman:+.2f} (p = {row.spearman_p:.2g})\n"
                f"Pearson {row.pearson:+.2f} (p = {row.pearson_p:.2g})",
                fontsize=9,
                loc="left",
            )
            axes.set_xlabel(QUALITIES[row.quality])
            axes.grid(alpha=0.3)
            axes.spines[["top", "right"]].set_visible(False)
        figure.supylabel(OUTCOMES[outcome])
        figure.suptitle(f"{name}, {len(runs)} runs")
        figure.colorbar(points, ax=panels, label="Corruption rate")
        figure.savefig(directory / f"quality_vs_{outcome}_{name}.pdf")
        plt.close(figure)

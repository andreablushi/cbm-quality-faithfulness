"""The scatter of each quality against an outcome, one point per model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cbm_quality_faithfulness.evaluation.correlation import OUTCOMES, QUALITIES
from cbm_quality_faithfulness.evaluation.visualization import PAPER_STYLE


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
    for (name, outcome), rows in correlations.groupby(["name", "outcome"]):
        runs = comparable[name]
        figure, panels = plt.subplots(
            2, 4, figsize=(12.5, 6), sharey=True, layout="constrained"
        )
        for axes, row in zip(panels.flat, rows.itertuples()):
            axes.scatter(runs[row.quality], runs[outcome], s=22, color="black")
            for rate, x, y in zip(
                runs["corruption_rate"], runs[row.quality], runs[outcome]
            ):
                axes.annotate(
                    f"{rate:g}",
                    (x, y),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=9,
                )
            axes.margins(x=0.12, y=0.1)
            axes.set_title(
                f"Spearman ${row.spearman:.2f}$ ($p = {row.spearman_p:.2g}$)\n"
                f"Pearson ${row.pearson:.2f}$ ($p = {row.pearson_p:.2g}$)",
                fontsize=10,
            )
            axes.set_xlabel(QUALITIES[row.quality])
        for axes in panels.flat[len(rows) :]:
            axes.axis("off")
        figure.supylabel(OUTCOMES[outcome])
        figure.suptitle(f"{name}, {len(runs)} runs, labelled by corruption rate")
        figure.savefig(directory / f"quality_vs_{outcome}_{name}.pdf")
        plt.close(figure)

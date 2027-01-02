"""The scatter of the concept confidence against each outcome, one point per model."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cbm_quality_faithfulness.evaluation.correlation import CONFIDENCE, OUTCOMES
from cbm_quality_faithfulness.evaluation.visualization import PAPER_STYLE
from cbm_quality_faithfulness.evaluation.visualization.quality_scatter import (
    draw_labelled_scatter,
)


@plt.rc_context(PAPER_STYLE)
def plot_confidence_scatters(
    comparable: dict[str, pd.DataFrame], correlations: pd.DataFrame, directory: Path
) -> None:
    """Draw the confidence against each outcome, its points labelled by corruption rate.

    Args:
        comparable: The comparable runs, by name.
        correlations: The correlations of these runs.
        directory: Where the figures are written.
    """
    confidences = correlations[correlations["quality"].isin(CONFIDENCE)]
    for name, rows in confidences.groupby("name"):
        runs = comparable[name]
        figure, panels = plt.subplots(
            1,
            len(rows),
            figsize=(3.5 * len(rows), 3.4),
            squeeze=False,
            layout="constrained",
        )
        for axes, row in zip(panels.flat, rows.itertuples()):
            draw_labelled_scatter(axes, runs, row, CONFIDENCE[row.quality])
            axes.set_ylabel(OUTCOMES[row.outcome])
        figure.savefig(directory / f"confidence_vs_compactness_{name}.pdf")
        plt.close(figure)

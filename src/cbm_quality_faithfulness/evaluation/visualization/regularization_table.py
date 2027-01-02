"""The table of the models by probe penalty, ruled like the tables of a paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from cbm_quality_faithfulness.evaluation.visualization import PAPER_STYLE

COLUMNS = {
    "probe_l2_strength": ("Probe L2", "g"),
    "concept_confidence": ("Confidence", ".3f"),
    "concept_f1": ("Concept F1", ".3f"),
    "label_f1": ("Class F1", ".3f"),
    "explanation_size": ("Explanation size", ".1f"),
}


@plt.rc_context(PAPER_STYLE)
def plot_regularization_table(scores: pd.DataFrame, directory: Path) -> None:
    """Draw the confidence, quality and explanation size of each model, one per row.

    Args:
        scores: The scores of the models of one experiment.
        directory: Where the figure is written.
    """
    rows = scores.sort_values("probe_l2_strength", ascending=False)
    bottom = len(rows) + 1
    figure, axes = plt.subplots(figsize=(6.5, 0.25 * bottom))
    axes.set(xlim=(0, len(COLUMNS)), ylim=(bottom, 0))
    axes.axis("off")
    axes.hlines([0, bottom], 0, len(COLUMNS), color="black", linewidth=1.2)
    axes.hlines(1, 0, len(COLUMNS), color="black", linewidth=0.7)
    for column, (key, (title, form)) in enumerate(COLUMNS.items()):
        cells = [title, *(format(value, form) for value in rows[key])]
        for line, cell in enumerate(cells):
            axes.text(column + 0.5, line + 0.5, cell, ha="center", va="center")
    figure.savefig(directory / "regularization_table.pdf", bbox_inches="tight")
    plt.close(figure)

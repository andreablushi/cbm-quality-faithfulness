"""The compactness curve: the share of images explained within each size."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from cbm_quality_faithfulness.explanation.artifacts import Explanations

COLORS = {
    "EA+": "#257de0",
    "TopK-Act": "#f47230",
    "TopK-Prod": "#00b894",
    "TopK-Wei": "#f2a600",
    "EA": "#ee7fac",
}


def plot_compactness_curves(
    explanations: dict[tuple[str, str], Explanations], directory: Path
) -> None:
    """Draw the share of images explained within each size, one figure per model.

    Args:
        explanations: The explanations, by model and explainer.
        directory: Where the figures are written.
    """
    for name in sorted({model for model, _ in explanations}):
        figure, axes = plt.subplots(figsize=(5, 3.4), layout="constrained")
        for (model, explainer), explained in explanations.items():
            if model == name:
                color = COLORS.get(explainer)
                axes.ecdf(explained.sizes, label=explainer, color=color, linewidth=2)
                concepts = explained.concept_count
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

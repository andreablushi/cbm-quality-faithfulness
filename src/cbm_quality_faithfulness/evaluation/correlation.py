"""How the quality of a model goes with the compactness of its explanations."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, pearsonr

CONTROL = "label_f1"
QUALITIES = {
    "concept_f1": "Concept F1 ↑",
    "concept_auc": "Concept AUC ↑",
    "disentanglement": "Disentanglement ↑",
    "leakage": "Leakage ↓",
    "impurity": "Impurity ↓",
    CONTROL: "Class F1 ↑",
}
OUTCOMES = {
    "explanation_size": "Mean explanation size",
    "values_per_group": "Values per concept group",
}
MINIMUM_RUNS = 4


def list_comparable_runs(scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return the runs that differ only in corruption rate and seed.

    Args:
        scores: The quality and compactness of every run.

    Returns:
        comparable: The runs of each corruption method beside the clean ones, by name.
    """
    comparable = {}
    for (setting, explainer), runs in scores.groupby(["setting", "explainer"]):
        clean = runs["rate"] == 0
        for method in runs.loc[~clean, "method"].unique():
            chosen = runs[clean | (runs["method"] == method)]
            if len(chosen) >= MINIMUM_RUNS:
                comparable[f"{setting}-{method}-{explainer}"] = chosen
    return comparable


def correlate_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the Spearman correlation of every two metrics.

    Args:
        runs: The quality and compactness of comparable runs.

    Returns:
        correlations: One row and one column per quality and outcome.
    """
    return runs[[*QUALITIES, *OUTCOMES]].corr("spearman")


def correlate_quality_with_compactness(
    comparable: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Return how each quality goes with each outcome.

    Args:
        comparable: The comparable runs, by name.

    Returns:
        correlations: One row per name, outcome and quality.
    """
    rows = []
    for name, runs in comparable.items():
        ranks = correlate_metrics(runs)
        for outcome, quality in product(OUTCOMES, QUALITIES):
            spearman = pearsonr(
                runs[quality].rank(),
                runs[outcome].rank(),
                method=PermutationMethod(rng=0),
            )
            pearson = pearsonr(runs[quality], runs[outcome])
            row = {
                "name": name,
                "outcome": outcome,
                "quality": quality,
                "runs": len(runs),
                "spearman": spearman.statistic,
                "spearman_p": spearman.pvalue,
                "pearson": pearson.statistic,
                "pearson_p": pearson.pvalue,
            }
            if quality != CONTROL:
                with_quality, with_outcome = ranks.loc[CONTROL, [quality, outcome]]
                row["spearman_at_equal_label_f1"] = (
                    ranks.loc[quality, outcome] - with_quality * with_outcome
                ) / np.sqrt((1 - with_quality**2) * (1 - with_outcome**2))
            rows.append(row)
    return pd.DataFrame(rows)

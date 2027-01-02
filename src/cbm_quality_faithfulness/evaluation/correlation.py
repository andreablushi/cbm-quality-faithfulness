"""How the quality of a model goes with the compactness of its explanations."""

from __future__ import annotations

from itertools import product

import pandas as pd
from scipy.stats import PermutationMethod, pearsonr

QUALITIES = {
    "concept_f1": "Concept F1 ↑",
    "concept_confidence": "Concept confidence",
    "concept_auc": "Concept AUC ↑",
    "disentanglement": "Disentanglement ↑",
    "leakage": "Leakage ↓",
    "impurity": "Impurity ↓",
    "label_f1": "Class F1 ↑",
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
        comparable: The runs of each setting and explainer, by name.
    """
    return {
        f"{setting}-{explainer}": runs
        for (setting, explainer), runs in scores.groupby(["setting", "explainer"])
        if len(runs) >= MINIMUM_RUNS
    }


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
        for outcome, quality in product(OUTCOMES, QUALITIES):
            spearman = pearsonr(
                runs[quality].rank(),
                runs[outcome].rank(),
                method=PermutationMethod(rng=0),
            )
            pearson = pearsonr(runs[quality], runs[outcome])
            rows.append(
                {
                    "name": name,
                    "outcome": outcome,
                    "quality": quality,
                    "runs": len(runs),
                    "spearman": spearman.statistic,
                    "spearman_p": spearman.pvalue,
                    "pearson": pearson.statistic,
                    "pearson_p": pearson.pvalue,
                }
            )
    return pd.DataFrame(rows)

"""What is measured on the explanations of a model, and how: their compactness."""

from __future__ import annotations

import numpy as np

from cbm_quality_faithfulness.explanation.artifacts import Explanations


def measure_mean_explanation_size(explanations: Explanations) -> float:
    """Return how many concepts an explanation holds on average.

    Args:
        explanations: The explanations of a model.

    Returns:
        size: The mean size.
    """
    return explanations.sizes.mean()


def measure_explanation_size_deviation(explanations: Explanations) -> float:
    """Return how much the explanations vary in size.

    Args:
        explanations: The explanations of a model.

    Returns:
        deviation: The standard deviation of the sizes.
    """
    return explanations.sizes.std(ddof=1)


def measure_concept_share(explanations: Explanations) -> float:
    """Return the share of the model's concepts an explanation holds on average.

    Args:
        explanations: The explanations of a model.

    Returns:
        share: The mean share, 1 when every concept is needed.
    """
    return explanations.sizes.mean() / explanations.concept_count


def measure_values_per_group(explanations: Explanations) -> float:
    """Return how many values the explanations hold for each concept group they touch.

    Args:
        explanations: The explanations of a model.

    Returns:
        values: The mean number, 1 when a single value of each group is enough.
    """
    owners = np.arange(explanations.concept_count)
    for group in explanations.groups:
        owners[group] = group[0]
    touched = [len(np.unique(owners[held])) for held in explanations.concepts]
    return explanations.sizes.sum() / np.sum(touched)

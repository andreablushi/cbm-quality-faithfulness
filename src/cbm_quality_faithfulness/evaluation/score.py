"""Scoring a run: the quality of its model, the compactness of its explanations."""

from __future__ import annotations

from joblib import parallel_config

from cbm_quality_faithfulness.evaluation.compactness import (
    measure_concept_share,
    measure_explanation_size_deviation,
    measure_mean_explanation_size,
    measure_values_per_group,
)
from cbm_quality_faithfulness.evaluation.quality import (
    measure_concept_auc,
    measure_concept_confidence,
    measure_concept_f1,
    measure_disentanglement,
    measure_impurity,
    measure_label_f1,
    measure_leakage,
)
from cbm_quality_faithfulness.explain import Explanations
from cbm_quality_faithfulness.infer import Predictions


def score_quality(
    predictions: Predictions, seed: int, workers: int
) -> dict[str, float]:
    """Return how good the concepts and the classes of a model are.

    Args:
        predictions: What the model says of the images.
        seed: The seed that splits the images and grows the trees of the metrics.
        workers: How many processes compute the metrics.

    Returns:
        scores: One value per metric.
    """
    with parallel_config(n_jobs=workers):
        return {
            "concept_f1": measure_concept_f1(predictions),
            "concept_confidence": measure_concept_confidence(predictions),
            "label_f1": measure_label_f1(predictions),
            "concept_auc": measure_concept_auc(predictions),
            "leakage": measure_leakage(predictions, seed),
            "disentanglement": measure_disentanglement(predictions, seed),
            "impurity": measure_impurity(predictions, seed),
        }


def score_compactness(explanations: Explanations) -> dict[str, float]:
    """Return how compact the explanations of a model are.

    Args:
        explanations: The explanations of the model.

    Returns:
        scores: One value per metric.
    """
    return {
        "explanation_size": measure_mean_explanation_size(explanations),
        "explanation_size_deviation": measure_explanation_size_deviation(explanations),
        "concept_share": measure_concept_share(explanations),
        "values_per_group": measure_values_per_group(explanations),
    }

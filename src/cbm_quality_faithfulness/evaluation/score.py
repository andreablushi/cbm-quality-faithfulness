"""Scoring a run: the quality of its model, the compactness of its explanations."""

from __future__ import annotations

from joblib import parallel_config

from cbm_quality_faithfulness.configs import EvaluationConfig
from cbm_quality_faithfulness.evaluation.compactness import (
    measure_concept_share,
    measure_explanation_size_deviation,
    measure_mean_explanation_size,
    measure_values_per_group,
)
from cbm_quality_faithfulness.evaluation.quality import (
    measure_concept_auc,
    measure_concept_f1,
    measure_concept_relevance,
    measure_disentanglement,
    measure_impurity,
    measure_label_f1,
    measure_leakage,
)
from cbm_quality_faithfulness.explanation.artifacts import Explanations
from cbm_quality_faithfulness.infer import Predictions


def score_quality(
    predictions: Predictions, evaluation_config: EvaluationConfig
) -> dict[str, float]:
    """Return how good the concepts and the classes of a model are.

    Args:
        predictions: What the model says of the images.
        evaluation_config: How the model is evaluated.

    Returns:
        scores: One value per metric.
    """
    concept_labels, seed = predictions.concept_labels, evaluation_config.seed
    with parallel_config(n_jobs=evaluation_config.workers):
        learned = measure_concept_relevance(
            predictions.activations, concept_labels, seed
        )
        true = measure_concept_relevance(concept_labels, concept_labels, seed)
        return {
            "concept_f1": measure_concept_f1(predictions),
            "label_f1": measure_label_f1(predictions),
            "concept_auc": measure_concept_auc(predictions),
            "leakage": measure_leakage(predictions, seed),
            "disentanglement": measure_disentanglement(learned),
            "impurity": measure_impurity(learned, true),
        }


def score_compactness(explanations: Explanations) -> dict[str, float]:
    """Return how compact the explanations of a model are.

    Args:
        explanations: The explanations of the model by one explainer.

    Returns:
        scores: One value per metric.
    """
    return {
        "explanation_size": measure_mean_explanation_size(explanations),
        "explanation_size_deviation": measure_explanation_size_deviation(explanations),
        "concept_share": measure_concept_share(explanations),
        "values_per_group": measure_values_per_group(explanations),
    }

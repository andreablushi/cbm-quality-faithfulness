"""Evaluating a trained model: its explanations, then every metric."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ccbm.data import Data
from joblib import parallel_config

from cbm_quality_faithfulness.configs import EvaluationConfig
from cbm_quality_faithfulness.dataset import Split
from cbm_quality_faithfulness.explainer import Explainer
from cbm_quality_faithfulness.metrics import (
    METRICS,
    Inference,
    measure_concept_relevance,
)
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel


def evaluate(
    model: ConceptBottleneckModel,
    explainer: Explainer,
    data: Data,
    features: np.ndarray,
    evaluation_config: EvaluationConfig,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Return the metrics of a model and the explanations of its predictions.

    Args:
        model: The trained model.
        explainer: The algorithm that explains it.
        data: The dataset.
        features: The features of its images.
        evaluation_config: How the model is evaluated.

    Returns:
        metrics: One value per key of `METRICS`.
        explanations: One row per explained image.
    """
    in_train, in_test = data.split == Split.train, data.split == Split.test
    activations = model.compute_activations(features[in_test])
    explanations = explainer.extract(model, activations, evaluation_config)
    concept_labels = data.concept_labels[in_test]
    with parallel_config(n_jobs=evaluation_config.workers):
        inference = Inference(
            groups=data.attribute_groups,
            concept_labels=concept_labels,
            concept_probabilities=model.probe.logits(features[in_test]),
            activations=activations,
            labels=data.labels[in_test],
            predicted_labels=model.predict_classes(activations),
            explanation_sizes=explanations["size"].to_numpy(),
            train_concept_labels=data.concept_labels[in_train],
            train_activations=model.compute_activations(features[in_train]),
            train_labels=data.labels[in_train],
            learned_relevance=measure_concept_relevance(
                activations, concept_labels, evaluation_config.seed
            ),
            true_relevance=measure_concept_relevance(
                concept_labels, concept_labels, evaluation_config.seed
            ),
        )
        metrics = {name: float(metric(inference)) for name, metric in METRICS.items()}
    return metrics, explanations

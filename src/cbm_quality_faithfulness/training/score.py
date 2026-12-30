"""Scoring a trained model on the test images."""

from __future__ import annotations

import numpy as np
from ccbm.data import Data
from ccbm.tables import concept_micro_f1, micro_f1

from cbm_quality_faithfulness.architecture.cbm import (
    ConceptBottleneckModel,
    compute_concept_activations,
)
from cbm_quality_faithfulness.dataset.load import TEST_SPLIT

SCORES_FILE = "scores.json"


def score_concept_bottleneck_model(
    model: ConceptBottleneckModel, data: Data, features: np.ndarray
) -> dict[str, float]:
    """Return the micro F1 of a model's concepts and classes.

    Args:
        model: The trained model.
        data: The dataset, whose groups the concepts are scored by.
        features: The features of its images.

    Returns:
        scores: `concept_f1` and `label_f1`, over the test images.
    """
    in_test = data.split == TEST_SPLIT
    activations = compute_concept_activations(
        model.probe, features[in_test], model.activation
    )
    return {
        "concept_f1": concept_micro_f1(
            data.concept_labels[in_test],
            model.probe.logits(features[in_test]),
            data.attribute_groups,
        ),
        "label_f1": micro_f1(data.labels[in_test], model.predict_classes(activations)),
    }

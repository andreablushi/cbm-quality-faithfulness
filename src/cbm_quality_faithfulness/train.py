"""Training a concept bottleneck model on the images of the training split."""

from __future__ import annotations

import numpy as np
from ccbm.data import Data

from cbm_quality_faithfulness.configs import ModelConfig
from cbm_quality_faithfulness.corrupt import corrupt_concept_labels
from cbm_quality_faithfulness.dataset import Split
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel


def train(
    data: Data,
    features: np.ndarray,
    model_config: ModelConfig,
    corruption_rate: float,
    seed: int,
) -> ConceptBottleneckModel:
    """Return a model whose probe, then linear layer, are fitted on the training images.

    Args:
        data: The dataset.
        features: The features of its images.
        model_config: Which model is trained.
        corruption_rate: The probability that a concept group gets a wrong value.
        seed: The seed that draws the wrong values.

    Returns:
        model: The trained model.
    """
    in_train = data.split == Split.train
    concept_labels = corrupt_concept_labels(
        data.concept_labels[in_train],
        data.attribute_groups,
        corruption_rate,
        seed,
    )
    model = ConceptBottleneckModel(model_config)
    model.fit(
        features[in_train],
        concept_labels,
        data.labels[in_train],
        data.attribute_groups,
    )
    return model

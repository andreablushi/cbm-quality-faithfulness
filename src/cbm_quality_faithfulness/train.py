"""Training a concept bottleneck model on the images of the training split."""

from __future__ import annotations

import numpy as np
from ccbm.data import Data

from cbm_quality_faithfulness.configs import CorruptionConfig, ModelConfig
from cbm_quality_faithfulness.corrupt import CORRUPTIONS
from cbm_quality_faithfulness.dataset import Split
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel


def train(
    data: Data,
    features: np.ndarray,
    model_config: ModelConfig,
    corruption_config: CorruptionConfig,
) -> ConceptBottleneckModel:
    """Return a model whose probe, then linear layer, are fitted on the training images.

    Args:
        data: The dataset.
        features: The features of its images.
        model_config: Which model is trained.
        corruption_config: How the concept labels it is trained on are corrupted.

    Returns:
        model: The trained model.
    """
    in_train = data.split == Split.train
    concept_labels = CORRUPTIONS[corruption_config.method](
        data.concept_labels[in_train],
        data.labels[in_train],
        data.attribute_groups,
        corruption_config.rate,
        corruption_config.seed,
    )
    model = ConceptBottleneckModel(model_config)
    model.fit(
        features[in_train],
        concept_labels,
        data.labels[in_train],
        data.attribute_groups,
    )
    return model

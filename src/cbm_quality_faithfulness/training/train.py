"""Fitting a concept bottleneck model in sequence: the probe, then the layer."""

from __future__ import annotations

import numpy as np
from ccbm.data import Data
from ccbm.model import fit_concept_probe, fit_inference_layer

from cbm_quality_faithfulness.architecture.cbm import (
    ConceptBottleneckModel,
    compute_concept_activations,
)
from cbm_quality_faithfulness.configs.schema import Activation, ModelConfig
from cbm_quality_faithfulness.dataset.load import TRAIN_SPLIT


def train_concept_bottleneck_model(
    data: Data, features: np.ndarray, model_config: ModelConfig
) -> ConceptBottleneckModel:
    """Return a model fit on the training images, its linear layer dense.

    Args:
        data: The dataset, whose concept groups only probabilities follow.
        features: The features of its images.
        model_config: Which model is trained.

    Returns:
        model: The trained model.
    """
    in_train = data.split == TRAIN_SPLIT
    probe = fit_concept_probe(
        features[in_train],
        data.concept_labels[in_train],
        groups=data.attribute_groups
        if model_config.activation == Activation.prob
        else [],
    )
    weights, bias = fit_inference_layer(
        compute_concept_activations(probe, features[in_train], model_config.activation),
        data.labels[in_train],
        lam=model_config.l2_strength,
    )
    return ConceptBottleneckModel(probe, model_config.activation, weights, bias)

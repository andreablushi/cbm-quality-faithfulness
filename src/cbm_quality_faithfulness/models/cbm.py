"""The concept bottleneck model: a concept probe and a linear layer on top."""

from __future__ import annotations

import pickle
from functools import partial
from pathlib import Path
from typing import Self
from unittest.mock import patch

import numpy as np
from ccbm.model import ConceptProbe, fit_concept_probe, fit_inference_layer
from sklearn.linear_model import LogisticRegression

from cbm_quality_faithfulness.configs import ModelConfig
from cbm_quality_faithfulness.paths import MODEL_FILE


class ConceptBottleneckModel:
    """A concept bottleneck model over frozen image features.

    Attributes:
        probe: What maps features to concepts, there once fitted.
        weights: The linear layer's weights, one row per class, there once fitted.
        bias: The linear layer's bias, one value per class, there once fitted.
        box: The lowest and highest value of each activation, there once fitted.
    """

    def __init__(self, model_config: ModelConfig) -> None:
        """Pick the concept activations the linear layer reads, and their range.

        Args:
            model_config: Which model is built.
        """
        self.activation = model_config.activation
        self.l2_strength = model_config.training.l2_strength
        self.probe_l2_strength = model_config.training.probe_l2_strength
        self.read_activations, self.low, self.high = {
            "prob": (ConceptProbe.logits, 0.0, 1.0),
            "logit": (ConceptProbe.raw_activations, -np.inf, np.inf),
        }[self.activation]

    def fit(
        self,
        features: np.ndarray,
        concept_labels: np.ndarray,
        labels: np.ndarray,
        groups: list[np.ndarray],
    ) -> None:
        """Fit the probe on the concepts, then the linear layer on its activations.

        Args:
            features: The features of the training images.
            concept_labels: Their concepts, one column per concept.
            labels: Their classes.
            groups: The mutually exclusive concepts, which only probabilities follow.
        """
        classifier = partial(LogisticRegression, alpha=self.probe_l2_strength)
        with patch("ccbm.model.LogisticRegression", classifier):
            self.probe = fit_concept_probe(
                features,
                concept_labels,
                groups=groups if self.activation == "prob" else [],
            )
        self.weights, self.bias = fit_inference_layer(
            self.compute_activations(features), labels, lam=self.l2_strength
        )
        self.box = np.full(self.probe.k, self.low), np.full(self.probe.k, self.high)

    def compute_activations(self, features: np.ndarray) -> np.ndarray:
        """Return the concept activations the linear layer reads.

        Args:
            features: The image features, one row per image.

        Returns:
            activations: One row per image, one column per concept.
        """
        return self.read_activations(self.probe, features)

    def predict_classes(self, activations: np.ndarray) -> np.ndarray:
        """Return the class predicted from each row of concept activations.

        Args:
            activations: The concept activations, one row per image.

        Returns:
            classes: One class index per row.
        """
        return np.argmax(activations @ self.weights.T + self.bias, axis=1)

    def save(self, directory: Path) -> None:
        """Write the model into a run's folder.

        Args:
            directory: The folder.
        """
        (directory / MODEL_FILE).write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Return the model a run's folder holds.

        Args:
            directory: The folder.

        Returns:
            model: The trained model.
        """
        return pickle.loads((directory / MODEL_FILE).read_bytes())

"""The concept bottleneck model: a concept probe and a linear layer on top."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from ccbm.model import ConceptProbe

from cbm_quality_faithfulness.configs.schema import Activation

MODEL_FILE = "model.pkl"


@dataclass(frozen=True)
class ConceptBottleneckModel:
    """A trained concept bottleneck model over frozen image features.

    Attributes:
        probe: What maps features to concepts.
        activation: The concept activations the linear layer reads.
        weights: The linear layer's weights, one row per class.
        bias: The linear layer's bias, one value per class.
    """

    probe: ConceptProbe
    activation: Activation
    weights: np.ndarray
    bias: np.ndarray

    @property
    def activation_box(self) -> tuple[np.ndarray, np.ndarray]:
        """The lowest and highest value each concept activation can take."""
        low, high = {
            Activation.prob: (0.0, 1.0),
            Activation.logit: (-np.inf, np.inf),
        }[self.activation]
        return np.full(self.probe.k, low), np.full(self.probe.k, high)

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


def compute_concept_activations(
    probe: ConceptProbe, features: np.ndarray, activation: Activation
) -> np.ndarray:
    """Return the concept activations a linear layer reads.

    Args:
        probe: What maps features to concepts.
        features: The image features, one row per image.
        activation: Which activations are read off the probe.

    Returns:
        activations: One row per image, one column per concept.
    """
    if activation == Activation.prob:
        return probe.logits(features)
    return probe.raw_activations(features)

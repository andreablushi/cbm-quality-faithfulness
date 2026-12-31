"""Running a trained model on the images, and what it says of them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import joblib
import numpy as np
from ccbm.data import Data

from cbm_quality_faithfulness.dataset import Split
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import PREDICTIONS_FILE


@dataclass(frozen=True)
class Predictions:
    """What a model says of the images, beside the clean truth.

    Attributes:
        groups: The mutually exclusive concepts of the dataset.
        concept_labels: The true concepts of the test images, one column per concept.
        concept_probabilities: The probabilities the model gives them.
        activations: The concept activations its linear layer reads.
        labels: The true classes.
        predicted_labels: The classes the model predicts.
        train_concept_labels: The true concepts of the training images.
        train_activations: Their concept activations.
        train_labels: Their true classes.
    """

    groups: list[np.ndarray]
    concept_labels: np.ndarray
    concept_probabilities: np.ndarray
    activations: np.ndarray
    labels: np.ndarray
    predicted_labels: np.ndarray
    train_concept_labels: np.ndarray
    train_activations: np.ndarray
    train_labels: np.ndarray

    def save(self, directory: Path) -> None:
        """Write the predictions into a run's folder.

        Args:
            directory: The folder.
        """
        joblib.dump(self, directory / PREDICTIONS_FILE, compress=3)

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Return the predictions a run's folder holds.

        Args:
            directory: The folder.

        Returns:
            predictions: The predictions.
        """
        return joblib.load(directory / PREDICTIONS_FILE)


def infer_predictions(
    model: ConceptBottleneckModel, data: Data, features: np.ndarray
) -> Predictions:
    """Return what a model says of the training and test images.

    Args:
        model: The trained model.
        data: The dataset, its concept labels clean.
        features: The features of its images.

    Returns:
        predictions: The outputs of the model beside the truth.
    """
    in_train, in_test = data.split == Split.train, data.split == Split.test
    activations = model.compute_activations(features[in_test])
    return Predictions(
        groups=data.attribute_groups,
        concept_labels=data.concept_labels[in_test],
        concept_probabilities=model.probe.logits(features[in_test]),
        activations=activations,
        labels=data.labels[in_test],
        predicted_labels=model.predict_classes(activations),
        train_concept_labels=data.concept_labels[in_train],
        train_activations=model.compute_activations(features[in_train]),
        train_labels=data.labels[in_train],
    )

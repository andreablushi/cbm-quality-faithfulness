"""Explaining a model with EA+: which concepts are enough to guarantee a prediction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from typing import Self

import numpy as np
from ccbm.cdf import sample_idx
from ccbm.experiments import seed_orders
from ccbm.oracle import grow_shrink
from joblib import Parallel, delayed, parallel_config

from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import EXPLANATIONS_FILE

RANKINGS = ("activation", "weight", "product")


@dataclass(frozen=True)
class Explanations:
    """The explanations of one model.

    Attributes:
        instances: The explained images, as positions in the test split.
        predicted: The class the model predicts for each.
        concepts: The concepts that guarantee each prediction.
        concept_count: How many concepts the model has.
        groups: The mutually exclusive concepts of the dataset.
    """

    instances: list[int]
    predicted: list[int]
    concepts: list[list[int]]
    concept_count: int
    groups: list[list[int]]

    @property
    def sizes(self) -> np.ndarray:
        """Return how many concepts each explanation holds.

        Returns:
            sizes: One size per explained image.
        """
        return np.array([len(concepts) for concepts in self.concepts])

    def save(self, directory: Path) -> None:
        """Write the explanations into a run's folder.

        Args:
            directory: The folder.
        """
        (directory / EXPLANATIONS_FILE).write_text(json.dumps(asdict(self)) + "\n")

    @classmethod
    def load(cls, directory: Path) -> Self:
        """Return the explanations a run's folder holds.

        Args:
            directory: The folder.

        Returns:
            explanations: The explanations.
        """
        return cls(**json.loads((directory / EXPLANATIONS_FILE).read_text()))


def extract_explanations(
    model: ConceptBottleneckModel,
    activations: np.ndarray,
    groups: list[np.ndarray],
    explained_images: int,
    seed: int,
    workers: int,
) -> Explanations:
    """Return the smallest explanation the rankings give for each drawn test image.

    Args:
        model: The explained model.
        activations: The concept activations of the test images.
        groups: The mutually exclusive concepts of the dataset.
        explained_images: How many test images are explained.
        seed: The seed that draws them.
        workers: How many processes explain them.

    Returns:
        explanations: The concepts that guarantee each prediction.
    """
    drawn = sample_idx(len(activations), explained_images, seed)
    activations = activations[drawn]
    predicted = model.predict_classes(activations)
    with parallel_config("loky", n_jobs=workers, inner_max_num_threads=1):
        candidates = Parallel()(
            delayed(grow_shrink)(
                model.weights,
                model.bias,
                label,
                image,
                *model.box,
                model.probe.groups,
                seed_orders(model.weights, label, image)[ranking],
            )
            for image, label in zip(activations, predicted)
            for ranking in RANKINGS
        )
    return Explanations(
        instances=drawn.tolist(),
        predicted=predicted.tolist(),
        concepts=[
            sorted(int(concept) for concept in min(grown, key=len))
            for grown in batched(candidates, len(RANKINGS))
        ],
        concept_count=model.probe.k,
        groups=[group.tolist() for group in groups],
    )

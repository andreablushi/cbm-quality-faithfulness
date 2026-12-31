"""What explaining a model leaves behind, kept in one file."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import numpy as np

from cbm_quality_faithfulness.paths import EXPLANATIONS_FILE


@dataclass(frozen=True)
class Explanations:
    """The explanations of one model by one explainer.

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

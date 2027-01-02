"""Corrupting the concept labels a model is trained on."""

from __future__ import annotations

import numpy as np


def corrupt_concept_labels(
    concept_labels: np.ndarray, groups: list[np.ndarray], rate: float, seed: int
) -> np.ndarray:
    """Return the concepts with a wrong value in each drawn group, the others flipped.

    Args:
        concept_labels: The true concepts, one row per image.
        groups: The mutually exclusive concepts, any other concept being a yes or no.
        rate: The probability that a group of an image gets another of its values.
        seed: The seed that draws the errors, those of a rate kept by higher ones.

    Returns:
        corrupted: The concepts, still one value per group.
    """
    generator = np.random.default_rng(seed)
    corrupted = concept_labels.copy()
    count = len(concept_labels)
    for group in (group for group in groups if len(group) > 1):
        steps = generator.integers(1, len(group), count)
        steps *= generator.random(count) < rate
        sources = (np.arange(len(group)) - steps[:, None]) % len(group)
        corrupted[:, group] = np.take_along_axis(
            concept_labels[:, group], sources, axis=1
        )
    concepts = np.arange(concept_labels.shape[1])
    ungrouped = concepts[~np.isin(concepts, [c for group in groups for c in group])]
    flipped = generator.random((count, len(ungrouped))) < rate
    corrupted[:, ungrouped] = np.abs(concept_labels[:, ungrouped] - flipped)
    return corrupted

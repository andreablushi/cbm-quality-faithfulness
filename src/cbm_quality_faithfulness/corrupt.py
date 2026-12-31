"""Corrupting the concept labels a model is trained on, one function per method."""

from __future__ import annotations

import numpy as np


def corrupt_drawn_groups(
    concept_labels: np.ndarray,
    draws: np.ndarray,
    groups: list[np.ndarray],
    rate: float,
    seed: int,
) -> np.ndarray:
    """Return the concepts with a wrong value in each drawn group, the others flipped.

    Args:
        concept_labels: The true concepts, one row per image.
        draws: The draw each image follows, equal numbers sharing their errors.
        groups: The mutually exclusive concepts, any other concept being a yes or no.
        rate: The probability that a group gets another of its values.
        seed: The seed that draws the errors, those of a rate kept by higher ones.

    Returns:
        corrupted: The concepts, still one value per group.
    """
    generator = np.random.default_rng(seed)
    corrupted = concept_labels.copy()
    count = draws.max() + 1
    for group in (group for group in groups if len(group) > 1):
        steps = generator.integers(1, len(group), count)
        steps *= generator.random(count) < rate
        sources = (np.arange(len(group)) - steps[draws, None]) % len(group)
        corrupted[:, group] = np.take_along_axis(
            concept_labels[:, group], sources, axis=1
        )
    concepts = np.arange(concept_labels.shape[1])
    ungrouped = concepts[~np.isin(concepts, [c for group in groups for c in group])]
    flipped = generator.random((count, len(ungrouped))) < rate
    corrupted[:, ungrouped] = np.abs(concept_labels[:, ungrouped] - flipped[draws])
    return corrupted


def corrupt_per_image(
    concept_labels: np.ndarray,
    labels: np.ndarray,
    groups: list[np.ndarray],
    rate: float,
    seed: int,
) -> np.ndarray:
    """Return the concepts with errors drawn for each image on its own.

    Args:
        concept_labels: The true concepts, one row per image.
        labels: The classes of the images, which this method does not read.
        groups: The mutually exclusive concepts.
        rate: The probability that a group gets another of its values.
        seed: The seed that draws the errors.

    Returns:
        corrupted: The concepts, still one value per group.
    """
    return corrupt_drawn_groups(
        concept_labels, np.arange(len(labels)), groups, rate, seed
    )


def corrupt_per_class(
    concept_labels: np.ndarray,
    labels: np.ndarray,
    groups: list[np.ndarray],
    rate: float,
    seed: int,
) -> np.ndarray:
    """Return the concepts with errors drawn once per class, shared by its images.

    Args:
        concept_labels: The true concepts, one row per image.
        labels: The classes of the images.
        groups: The mutually exclusive concepts.
        rate: The probability that a group gets another of its values.
        seed: The seed that draws the errors.

    Returns:
        corrupted: The concepts, still one value per group.
    """
    return corrupt_drawn_groups(concept_labels, labels, groups, rate, seed)


CORRUPTIONS = {"per_image": corrupt_per_image, "per_class": corrupt_per_class}

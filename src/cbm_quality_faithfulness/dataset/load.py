"""Reading a dataset with the features its images were embedded to."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ccbm.data import DATASETS, Data

from cbm_quality_faithfulness.configs.schema import DatasetConfig

FEATURES_FILE = "features.npy"

TRAIN_SPLIT = 0
TEST_SPLIT = 2


def load_dataset(dataset_config: DatasetConfig) -> Data:
    """Return the labels, concepts, splits and image paths of a dataset.

    Args:
        dataset_config: Which dataset is read, and from where.

    Returns:
        data: The dataset, as ccbm loads it.
    """
    return DATASETS[dataset_config.name].loader(dataset_config.root)


def load_embedded_dataset(
    dataset_config: DatasetConfig, embed_run: Path
) -> tuple[Data, np.ndarray]:
    """Return a dataset and the features of its images.

    Args:
        dataset_config: Which dataset is read, and from where.
        embed_run: The finished embed run of that dataset.

    Returns:
        data: The dataset, as ccbm loads it.
        features: One row per image, in the dataset's order.
    """
    return load_dataset(dataset_config), np.load(embed_run / FEATURES_FILE)

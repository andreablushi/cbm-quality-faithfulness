"""Reading a dataset, whichever one ccbm can load."""

from __future__ import annotations

from enum import IntEnum

from ccbm.data import DATASETS, Data

from cbm_quality_faithfulness.configs import DatasetConfig


class Split(IntEnum):
    """The part of a dataset an image belongs to, numbered as ccbm does."""

    train = 0
    validation = 1
    test = 2


def load_dataset(dataset_config: DatasetConfig) -> Data:
    """Return the labels, concepts, splits and image paths of a dataset.

    Args:
        dataset_config: Which dataset is read, and from where.

    Returns:
        data: The dataset, as ccbm loads it.
    """
    return DATASETS[dataset_config.name].loader(dataset_config.root)

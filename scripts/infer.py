"""Run one trained model, or a grid of them, on the images."""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset import load_dataset
from cbm_quality_faithfulness.infer import infer_predictions
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    CONFIG_FILE,
    FEATURES_FILE,
    INFER,
    PREDICTIONS_FILE,
    TRAIN,
    features_directory,
    run_directory,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Save the predictions of the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, INFER)
    if (directory / PREDICTIONS_FILE).exists():
        print(f"{directory} is finished: delete it to run again")
        return
    predictions = infer_predictions(
        ConceptBottleneckModel.load(run_directory(config, TRAIN)),
        load_dataset(config.dataset),
        np.load(features_directory(config) / FEATURES_FILE),
    )
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, directory / CONFIG_FILE)
    predictions.save(directory)
    print(f"{directory} is finished")


if __name__ == "__main__":
    main()

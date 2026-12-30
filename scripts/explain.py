"""Measure how large the faithful explanations of one trained model are."""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset import Split, load_dataset
from cbm_quality_faithfulness.explanation.sizes import measure_every_explanation_size
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    EXPLAIN,
    FEATURES_FILE,
    SIZES_FILE,
    TRAIN,
    features_directory,
    run_directory,
)
from cbm_quality_faithfulness.runs.stage import open_stage_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Explain the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, EXPLAIN)
    if directory.exists():
        print(f"{directory} is finished: delete it to run again")
        return
    model = ConceptBottleneckModel.load(run_directory(config, TRAIN))
    in_test = load_dataset(config.dataset).split == Split.test
    features = np.load(features_directory(config) / FEATURES_FILE)
    activations = model.compute_activations(features[in_test])
    with open_stage_run(directory, config) as partial:
        sizes = measure_every_explanation_size(model, activations, config.explanation)
        sizes.to_csv(partial / SIZES_FILE)
    print(f"{directory}:\n{sizes.mean()}")


if __name__ == "__main__":
    main()

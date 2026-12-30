"""Measure how large the faithful explanations of one trained model are."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.architecture.cbm import (
    ConceptBottleneckModel,
    compute_concept_activations,
)
from cbm_quality_faithfulness.dataset.load import TEST_SPLIT, load_embedded_dataset
from cbm_quality_faithfulness.explanation.sizes import (
    SIZES_FILE,
    measure_every_explanation_size,
)
from cbm_quality_faithfulness.runs.stage import (
    EXPLAIN,
    TRAIN,
    embed_run_directory,
    model_run_directory,
    open_stage_run,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Explain the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = model_run_directory(config, EXPLAIN)
    if directory.exists():
        print(f"{directory} is finished: delete it to run again")
        return
    model = ConceptBottleneckModel.load(model_run_directory(config, TRAIN))
    data, features = load_embedded_dataset(config.dataset, embed_run_directory(config))
    activations = compute_concept_activations(
        model.probe, features[data.split == TEST_SPLIT], model.activation
    )
    with open_stage_run(directory, config) as partial:
        sizes = measure_every_explanation_size(model, activations, config.explanation)
        sizes.to_csv(partial / SIZES_FILE)
    print(f"{directory}:\n{sizes.mean()}")


if __name__ == "__main__":
    main()

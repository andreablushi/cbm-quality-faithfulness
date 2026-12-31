"""Explain the predictions of one trained model, or of a grid of them."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.explanation.explainer import Explainer
from cbm_quality_faithfulness.infer import Predictions
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    CONFIG_FILE,
    EXPLAIN,
    EXPLANATIONS_FILE,
    INFER,
    TRAIN,
    run_directory,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Explain the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, EXPLAIN) / config.explainer.name
    if (directory / EXPLANATIONS_FILE).exists():
        print(f"{directory} is finished: delete it to run again")
        return
    predictions = Predictions.load(run_directory(config, INFER))
    explanations = Explainer(config.explainer).extract_explanations(
        ConceptBottleneckModel.load(run_directory(config, TRAIN)),
        predictions.activations,
        predictions.groups,
        config.explanation,
    )
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, directory / CONFIG_FILE)
    explanations.save(directory)
    print(f"{directory}: {explanations.sizes.mean()} concepts on average")


if __name__ == "__main__":
    main()

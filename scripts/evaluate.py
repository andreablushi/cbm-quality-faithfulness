"""Evaluate one trained model: its concept quality and its explanations."""

from __future__ import annotations

import json

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset import load_dataset
from cbm_quality_faithfulness.evaluate import evaluate
from cbm_quality_faithfulness.explainer import Explainer
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    CONFIG_FILE,
    EVALUATE,
    EXPLANATIONS_FILE,
    FEATURES_FILE,
    METRICS_FILE,
    TRAIN,
    features_directory,
    run_directory,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Evaluate the config's model and explainer, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, EVALUATE) / config.explainer.name
    if (directory / METRICS_FILE).exists():
        print(f"{directory} is finished: delete it to run again")
        return
    model = ConceptBottleneckModel.load(run_directory(config, TRAIN))
    features = np.load(features_directory(config) / FEATURES_FILE)
    metrics, explanations = evaluate(
        model,
        Explainer(config.explainer),
        load_dataset(config.dataset),
        features,
        config.evaluation,
    )
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, directory / CONFIG_FILE)
    explanations.to_csv(directory / EXPLANATIONS_FILE)
    (directory / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"{directory}: {metrics}")


if __name__ == "__main__":
    main()

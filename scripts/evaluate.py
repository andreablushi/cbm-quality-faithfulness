"""Score one explained model, or a grid of them: its quality and its explanations."""

from __future__ import annotations

import json

import hydra
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.evaluation.score import score_compactness, score_quality
from cbm_quality_faithfulness.explanation.artifacts import Explanations
from cbm_quality_faithfulness.infer import Predictions
from cbm_quality_faithfulness.paths import (
    COMPACTNESS_FILE,
    CONFIG_FILE,
    EVALUATE,
    EXPLAIN,
    INFER,
    QUALITY_FILE,
    run_directory,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Score the config's model once, and its explanations each time.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    explainer = config.explainer.name
    explanations = Explanations.load(run_directory(config, EXPLAIN) / explainer)
    directory = run_directory(config, EVALUATE)
    (directory / explainer).mkdir(parents=True, exist_ok=True)
    if (directory / QUALITY_FILE).exists():
        print(f"{directory / QUALITY_FILE} is finished: delete it to score it again")
    else:
        predictions = Predictions.load(run_directory(config, INFER))
        quality = json.dumps(score_quality(predictions, config.evaluation), indent=2)
        OmegaConf.save(config, directory / CONFIG_FILE)
        (directory / QUALITY_FILE).write_text(quality + "\n")
        print(f"{directory}: {quality}")
    compactness = json.dumps(score_compactness(explanations), indent=2)
    (directory / explainer / COMPACTNESS_FILE).write_text(compactness + "\n")
    print(f"{directory / explainer}: {compactness}")


if __name__ == "__main__":
    main()

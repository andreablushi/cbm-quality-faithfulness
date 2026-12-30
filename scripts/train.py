"""Train one concept bottleneck model on the embedded images and score it."""

from __future__ import annotations

import json

import hydra
from ccbm.parallel import init_single_threaded_worker
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset.load import load_embedded_dataset
from cbm_quality_faithfulness.runs.stage import (
    TRAIN,
    embed_run_directory,
    model_run_directory,
    open_stage_run,
)
from cbm_quality_faithfulness.training.score import (
    SCORES_FILE,
    score_concept_bottleneck_model,
)
from cbm_quality_faithfulness.training.train import train_concept_bottleneck_model


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Train and score the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = model_run_directory(config, TRAIN)
    if directory.exists():
        print(f"{directory} is finished: delete it to run again")
        return
    init_single_threaded_worker()
    data, features = load_embedded_dataset(config.dataset, embed_run_directory(config))
    with open_stage_run(directory, config) as partial:
        model = train_concept_bottleneck_model(data, features, config.model)
        model.save(partial)
        scores = score_concept_bottleneck_model(model, data, features)
        (partial / SCORES_FILE).write_text(json.dumps(scores, indent=2) + "\n")
    print(f"{directory}: {scores}")


if __name__ == "__main__":
    main()

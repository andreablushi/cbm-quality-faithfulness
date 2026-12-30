"""Train one concept bottleneck model on a dataset's CLIP features and score it."""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser

import hydra
import numpy as np
from ccbm.parallel import init_single_threaded_worker
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset import Split, load_dataset
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.paths import (
    FEATURES_FILE,
    SCORES_FILE,
    TRAIN,
    features_directory,
    run_directory,
)
from cbm_quality_faithfulness.runs.stage import open_stage_run
from cbm_quality_faithfulness.training.score import score_concept_bottleneck_model


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Train and score the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, TRAIN)
    if directory.exists() and not flags.clip_only:
        print(f"{directory} is finished: delete it to run again")
        return
    model = ConceptBottleneckModel(config.model)
    data = load_dataset(config.dataset)
    encoded = features_directory(config)
    if not encoded.exists():
        from cbm_quality_faithfulness.models.clip import encode_images

        with open_stage_run(encoded, config) as partial:
            features = encode_images(data.image_paths, config.model.clip)
            np.save(partial / FEATURES_FILE, features)
    if flags.clip_only:
        print(f"{encoded} is finished")
        return
    init_single_threaded_worker()
    features = np.load(encoded / FEATURES_FILE)
    in_train = data.split == Split.train
    with open_stage_run(directory, config) as partial:
        model.fit(
            features[in_train],
            data.concept_labels[in_train],
            data.labels[in_train],
            data.attribute_groups,
        )
        model.save(partial)
        scores = score_concept_bottleneck_model(model, data, features)
        (partial / SCORES_FILE).write_text(json.dumps(scores, indent=2) + "\n")
    print(f"{directory}: {scores}")


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--clip-only", action="store_true")
    flags, sys.argv[1:] = parser.parse_known_args()
    main()

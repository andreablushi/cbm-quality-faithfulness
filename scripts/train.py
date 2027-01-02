"""Train one concept bottleneck model, or a grid of them, on CLIP features."""

from __future__ import annotations

import sys
from argparse import ArgumentParser

import hydra
import numpy as np
from ccbm.parallel import init_single_threaded_worker
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset import load_dataset
from cbm_quality_faithfulness.paths import (
    CONFIG_FILE,
    FEATURES_FILE,
    MODEL_FILE,
    TRAIN,
    features_directory,
    run_directory,
)
from cbm_quality_faithfulness.train import train


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Train the config's model, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = run_directory(config, TRAIN)
    if (directory / MODEL_FILE).exists() and not flags.clip_only:
        print(f"{directory} is finished: delete it to run again")
        return
    data = load_dataset(config.dataset)
    features_file = features_directory(config) / FEATURES_FILE
    if not features_file.exists():
        from cbm_quality_faithfulness.models.clip import encode_images

        features = encode_images(data.image_paths, config.clip, config.workers)
        features_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(features_file, features)
    if flags.clip_only:
        print(f"{features_file} is finished")
        return
    init_single_threaded_worker()
    features = np.load(features_file)
    model = train(data, features, config.model, config.corruption_rate, config.seed)
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, directory / CONFIG_FILE)
    model.save(directory)
    print(f"{directory} is finished")


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--clip-only", action="store_true")
    flags, sys.argv[1:] = parser.parse_known_args()
    main()

"""Turn the images of a dataset into CLIP features, once for every model."""

from __future__ import annotations

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from cbm_quality_faithfulness.dataset.embed import embed_every_image
from cbm_quality_faithfulness.dataset.load import FEATURES_FILE, load_dataset
from cbm_quality_faithfulness.runs.stage import embed_run_directory, open_stage_run


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(composed: DictConfig) -> None:
    """Embed the config's dataset, unless a finished run already did.

    Args:
        composed: The config Hydra composed.
    """
    config = OmegaConf.to_object(composed)
    directory = embed_run_directory(config)
    if directory.exists():
        print(f"{directory} is finished: delete it to run again")
        return
    with open_stage_run(directory, config) as partial:
        features = embed_every_image(
            load_dataset(config.dataset).image_paths, config.embedding
        )
        np.save(partial / FEATURES_FILE, features)
    print(f"{directory}: {features.shape}")


if __name__ == "__main__":
    main()

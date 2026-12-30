"""Where every stage keeps its files, and what they are called."""

from __future__ import annotations

from pathlib import Path

from cbm_quality_faithfulness.configs import Config

FEATURES = "features"
TRAIN = "train"
EVALUATE = "evaluate"
REPORT = "report"

CONFIG_FILE = "config.yaml"
FEATURES_FILE = "features.npy"
MODEL_FILE = "model.pkl"
METRICS_FILE = "metrics.json"
EXPLANATIONS_FILE = "explanations.csv"


def features_directory(config: Config) -> Path:
    """Return where the CLIP features of the config's dataset are kept.

    Args:
        config: The run's config.

    Returns:
        directory: The folder, there only once every image is encoded.
    """
    clip = config.model.clip
    name = f"{config.dataset.name}-{clip.encoder}-{clip.weights}"
    return Path(config.output_root) / FEATURES / name


def run_directory(config: Config, stage: str) -> Path:
    """Return where one stage keeps the config's run.

    Args:
        config: The run's config.
        stage: The stage, `TRAIN` or `EVALUATE`.

    Returns:
        directory: The folder, there only once the run finished.
    """
    return Path(config.output_root) / stage / config.run_name

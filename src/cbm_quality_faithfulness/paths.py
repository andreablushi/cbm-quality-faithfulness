"""Where every stage keeps its files, and what they are called."""

from __future__ import annotations

from pathlib import Path

from cbm_quality_faithfulness.configs import Config

FEATURES = "features"
TRAIN = "train"
INFER = "infer"
EXPLAIN = "explain"
EVALUATE = "evaluate"
REPORT = "report"

CONFIG_FILE = "config.yaml"
FEATURES_FILE = "features.npy"
MODEL_FILE = "model.pkl"
PREDICTIONS_FILE = "predictions.pkl"
EXPLANATIONS_FILE = "explanations.json"
QUALITY_FILE = "quality.json"
COMPACTNESS_FILE = "compactness.json"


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
        stage: The stage, `TRAIN`, `INFER`, `EXPLAIN` or `EVALUATE`.

    Returns:
        directory: The folder, there only once the run finished.
    """
    return Path(config.output_root) / config.experiment_name / stage / config.run_name

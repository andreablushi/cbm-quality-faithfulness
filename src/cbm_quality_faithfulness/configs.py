"""What a config may hold, which is what Hydra checks a composed one against."""

from __future__ import annotations

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class DatasetConfig:
    """Which dataset a run reads, and from where.

    Attributes:
        name: The dataset, as ccbm names it.
        root: The folder it was extracted to.
    """

    name: str = MISSING
    root: str = MISSING


@dataclass
class ModelConfig:
    """Which concept bottleneck model is trained.

    Attributes:
        activation: The concept activations the linear layer reads.
        l2_strength: The strength of the L2 penalty on the linear layer.
        probe_l2_strength: The strength of the L2 penalty on the concept probe.
    """

    activation: str = MISSING
    l2_strength: float = MISSING
    probe_l2_strength: float = MISSING


@dataclass
class ClipConfig:
    """How CLIP turns the images into features.

    Attributes:
        encoder: The CLIP image encoder, as open_clip names it.
        weights: The encoder's weights, None for random ones.
        batch_size: How many images are encoded at once.
        device: Where the encoder runs.
    """

    encoder: str = MISSING
    weights: str | None = MISSING
    batch_size: int = MISSING
    device: str = MISSING


@dataclass
class Config:
    """Every setting of a run.

    Attributes:
        dataset: Which dataset is read.
        model: Which model is trained.
        corruption_rate: The probability that a concept group gets a wrong value.
        explained_images: How many test images are explained.
        seed: The seed of every random draw.
        workers: How many processes read images, explain them and compute metrics.
        clip: How the images become features.
        output_root: Where every stage writes its runs.
        experiment_name: What the folder of the run's experiment is called.
        run_name: What the run's folder is called in every stage.
    """

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    corruption_rate: float = MISSING
    explained_images: int = MISSING
    seed: int = MISSING
    workers: int = MISSING
    clip: ClipConfig = field(default_factory=ClipConfig)
    output_root: str = MISSING
    experiment_name: str = MISSING
    run_name: str = MISSING


ConfigStore.instance().store(name="schema", node=Config)

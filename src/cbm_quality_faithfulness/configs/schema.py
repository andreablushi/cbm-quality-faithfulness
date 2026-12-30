"""What a config may hold, which is what Hydra checks a composed one against."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


class Activation(StrEnum):
    """The concept activations a linear layer reads."""

    prob = "prob"
    logit = "logit"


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
class EmbeddingConfig:
    """How the images become CLIP features.

    Attributes:
        encoder: The CLIP image encoder, as open_clip names it.
        weights: The encoder's weights, None for random ones.
        batch_size: How many images are encoded at once.
        workers: How many processes read images.
        device: Where the encoder runs.
    """

    encoder: str = MISSING
    weights: str | None = MISSING
    batch_size: int = MISSING
    workers: int = MISSING
    device: str = MISSING


@dataclass
class ModelConfig:
    """Which concept bottleneck model is trained.

    Attributes:
        activation: The concept activations the linear layer reads.
        l2_strength: The strength of the L2 penalty on the linear layer.
    """

    activation: Activation = MISSING
    l2_strength: float = MISSING


@dataclass
class ExplanationConfig:
    """Which test instances are explained.

    Attributes:
        instances: How many the TopK heuristics and EA+ explain.
        ea_instances: How many of the first ones EA also explains.
        seed: The seed that draws them.
        workers: How many processes explain them.
    """

    instances: int = MISSING
    ea_instances: int = MISSING
    seed: int = MISSING
    workers: int = MISSING


@dataclass
class Config:
    """Every section of a run.

    Attributes:
        dataset: Which dataset is read.
        embedding: How the images become features.
        model: Which model is trained.
        explanation: Which test instances are explained.
        output_root: Where every stage writes its runs.
    """

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    explanation: ExplanationConfig = field(default_factory=ExplanationConfig)
    output_root: str = MISSING


ConfigStore.instance().store(name="schema", node=Config)

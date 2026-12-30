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
class ClipConfig:
    """How CLIP turns the images into features.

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
class TrainingConfig:
    """How the model is fitted.

    Attributes:
        l2_strength: The strength of the L2 penalty on the linear layer.
    """

    l2_strength: float = MISSING


@dataclass
class ModelConfig:
    """Which concept bottleneck model is trained.

    Attributes:
        activation: The concept activations the linear layer reads.
        training: How the model is fitted.
        clip: How its images become features.
    """

    activation: str = MISSING
    training: TrainingConfig = field(default_factory=TrainingConfig)
    clip: ClipConfig = field(default_factory=ClipConfig)


@dataclass
class ExplainerConfig:
    """Which algorithm explains the predictions.

    Attributes:
        name: The algorithm, as the paper calls it.
        rankings: The concept rankings it grows from, none to start from every concept.
        shrink: Whether the concepts the prediction does not need are removed.
    """

    name: str = MISSING
    rankings: list[str] = MISSING
    shrink: bool = MISSING


@dataclass
class EvaluationConfig:
    """How a trained model is evaluated.

    Attributes:
        instances: How many test instances are explained.
        seed: The seed that draws them and grows the forests of the metrics.
        workers: How many processes explain them and compute the metrics.
    """

    instances: int = MISSING
    seed: int = MISSING
    workers: int = MISSING


@dataclass
class Config:
    """Every section of a run.

    Attributes:
        dataset: Which dataset is read.
        model: Which model is trained.
        explainer: Which algorithm explains it.
        evaluation: How it is evaluated.
        run_name: What the run's folder is called in every stage.
        output_root: Where every stage writes its runs.
    """

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    explainer: ExplainerConfig = field(default_factory=ExplainerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    run_name: str = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="schema", node=Config)

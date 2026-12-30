"""Turning a dataset's images into CLIP features."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cbm_quality_faithfulness.configs.schema import EmbeddingConfig


class ImageFiles(Dataset):
    """Image files, each preprocessed as the encoder reads it."""

    def __init__(
        self, paths: list[str], preprocess: Callable[[Image.Image], torch.Tensor]
    ) -> None:
        """Keep what the images are read from and with.

        Args:
            paths: The image files.
            preprocess: The encoder's own preprocessing.
        """
        self.paths = paths
        self.preprocess = preprocess

    def __len__(self) -> int:
        """Return how many images there are.

        Returns:
            count: The number of files.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return one image, preprocessed.

        Args:
            index: The image's position.

        Returns:
            image: The tensor the encoder reads.
        """
        with Image.open(self.paths[index]) as image:
            return self.preprocess(image.convert("RGB"))


@torch.inference_mode()
def embed_every_image(
    paths: list[str], embedding_config: EmbeddingConfig
) -> np.ndarray:
    """Return the CLIP features of every image, each of unit length.

    Args:
        paths: The image files.
        embedding_config: The encoder and how images are fed to it.

    Returns:
        features: One row per image, in the order of the paths.
    """
    encoder, _, preprocess = open_clip.create_model_and_transforms(
        embedding_config.encoder, pretrained=embedding_config.weights
    )
    encoder = encoder.to(embedding_config.device).eval()
    loader = DataLoader(
        ImageFiles(paths, preprocess),
        batch_size=embedding_config.batch_size,
        num_workers=embedding_config.workers,
    )
    features = []
    for number, images in enumerate(loader, start=1):
        encoded = encoder.encode_image(
            images.to(embedding_config.device), normalize=True
        )
        features.append(encoded.float().cpu().numpy())
        print(f"batch {number}/{len(loader)}", flush=True)
    return np.concatenate(features)

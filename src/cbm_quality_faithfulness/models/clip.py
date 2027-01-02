"""The frozen CLIP image encoder every concept bottleneck model starts from."""

from __future__ import annotations

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader

from cbm_quality_faithfulness.configs import ClipConfig


@torch.inference_mode()
def encode_images(
    paths: list[str], clip_config: ClipConfig, workers: int
) -> np.ndarray:
    """Return the CLIP features of every image, each of unit length.

    Args:
        paths: The image files.
        clip_config: The encoder and how images are fed to it.
        workers: How many processes read images.

    Returns:
        features: One row per image, in the order of the paths.
    """
    encoder, _, preprocess = open_clip.create_model_and_transforms(
        clip_config.encoder, pretrained=clip_config.weights
    )
    encoder = encoder.to(clip_config.device).eval()
    loader = DataLoader(
        paths,
        batch_size=clip_config.batch_size,
        num_workers=workers,
        collate_fn=lambda batch: torch.stack(
            [preprocess(Image.open(path).convert("RGB")) for path in batch]
        ),
    )
    features = []
    for number, images in enumerate(loader, start=1):
        encoded = encoder.encode_image(images.to(clip_config.device), normalize=True)
        features.append(encoded.float().cpu().numpy())
        print(f"batch {number}/{len(loader)}", flush=True)
    return np.concatenate(features)

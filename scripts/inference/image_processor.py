"""
====================================
Inference Image Processing
====================================

Description:
Preprocess images for inference and batch prediction pipelines.

"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np

from config.classes import CLASS_NAMES
from config.settings import IMAGE_SIZE
from scripts.dataset.preprocessing import preprocess_image


# ---------------------------------------------------------------------------
# Inference Image Processing
# ---------------------------------------------------------------------------

def load_and_preprocess_image(
    image_path: str | Path,
    target_size: tuple[int, int] = IMAGE_SIZE,
    normalize: bool = True,
) -> np.ndarray:
    """
    Load and preprocess a single image for inference.

    Args:
        image_path: Path to the image file.
        target_size: Target image size.
        normalize: Whether to normalize pixel values.

    Returns:
        Preprocessed image array.
    """
    image_array = preprocess_image(image_path, target_size=target_size, normalize=normalize)
    return image_array


def load_batch_images(
    image_paths: Iterable[str | Path],
    target_size: tuple[int, int] = IMAGE_SIZE,
    normalize: bool = True,
) -> np.ndarray:
    """
    Load and preprocess a batch of images for inference.

    Args:
        image_paths: Iterable of image file paths.
        target_size: Target image size.
        normalize: Whether to normalize pixel values.

    Returns:
        Batch array of shape (batch, height, width, channels).
    """
    preprocessed_images = [load_and_preprocess_image(path, target_size=target_size, normalize=normalize) for path in image_paths]
    return np.stack(preprocessed_images, axis=0)

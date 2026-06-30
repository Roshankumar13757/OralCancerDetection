"""
====================================
Inference Predictor
====================================

Description:
Predict single images or batches using the trained model.

"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import tensorflow as tf

from config.classes import CLASS_NAMES
from scripts.inference.image_processor import load_batch_images, load_and_preprocess_image


# ---------------------------------------------------------------------------
# Inference Predictors
# ---------------------------------------------------------------------------

def load_model(path: str | Path, compile: bool = False) -> tf.keras.Model:
    """
    Load a saved Keras model for inference.

    Args:
        path: Path to the saved model.
        compile: Whether to compile the loaded model.

    Returns:
        Loaded Keras model.
    """
    return tf.keras.models.load_model(str(path), compile=compile)


def predict_image(
    model: tf.keras.Model,
    image_path: str | Path,
    top_k: int = 1,
) -> List[Tuple[str, float]]:
    """
    Predict a single image and return the top-k classes.

    Args:
        model: Loaded Keras model.
        image_path: Path to the image file.
        top_k: Number of top predictions to return.

    Returns:
        List of tuples containing (class_name, confidence).
    """
    image = load_and_preprocess_image(image_path)
    batch = np.expand_dims(image, axis=0)
    predictions = model.predict(batch, verbose=0)[0]
    return decode_predictions(predictions, top_k=top_k)


def predict_batch(
    model: tf.keras.Model,
    image_paths: Iterable[str | Path],
    top_k: int = 1,
) -> List[List[Tuple[str, float]]]:
    """
    Predict a batch of images and return top-k results for each image.

    Args:
        model: Loaded Keras model.
        image_paths: Iterable of image paths.
        top_k: Number of top predictions to return.

    Returns:
        List of prediction lists for each image.
    """
    batch = load_batch_images(image_paths)
    predictions = model.predict(batch, verbose=0)
    return [decode_predictions(pred, top_k=top_k) for pred in predictions]


def decode_predictions(
    predictions: np.ndarray,
    top_k: int = 1,
) -> List[Tuple[str, float]]:
    """
    Decode prediction probabilities into class names and confidences.

    Args:
        predictions: Prediction probabilities for one example.
        top_k: Number of top predictions to return.

    Returns:
        List of tuples containing (class_name, confidence).
    """
    if top_k < 1:
        raise ValueError('top_k must be >= 1')

    top_indices = np.argsort(predictions)[::-1][:top_k]
    return [(CLASS_NAMES[index], float(predictions[index])) for index in top_indices]

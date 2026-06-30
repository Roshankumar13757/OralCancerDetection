"""
====================================
Model Evaluation Utilities
====================================

Description:
Evaluate models on test datasets and compute prediction summaries.

"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import tensorflow as tf

from config.classes import CLASS_NAMES


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

def evaluate_model(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    steps: int | None = None,
) -> Dict[str, float]:
    """
    Evaluate a Keras model on a dataset and return metric values.

    Args:
        model: Compiled Keras model.
        dataset: Dataset to evaluate.
        steps: Optional number of evaluation steps.

    Returns:
        Dictionary of evaluation metric values.
    """
    results = model.evaluate(dataset, steps=steps, verbose=0)
    metric_names = model.metrics_names
    return dict(zip(metric_names, results))


def predict_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    steps: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions for a dataset and return predicted and true labels.

    Args:
        model: Keras model.
        dataset: Dataset of (image, label) pairs.
        steps: Optional number of prediction steps.

    Returns:
        Tuple of (predicted_labels, true_labels) as NumPy arrays.
    """
    predictions = model.predict(dataset, steps=steps)
    predicted_labels = np.argmax(predictions, axis=-1)

    true_labels = []
    for _, labels in dataset:
        labels_np = labels.numpy()
        if labels_np.ndim > 1:
            labels_np = np.argmax(labels_np, axis=-1)
        true_labels.append(labels_np)
    true_labels = np.concatenate(true_labels, axis=0)

    return predicted_labels, true_labels


def get_class_names() -> list[str]:
    """
    Return the ordered class names used by the model.

    Returns:
        List of class names.
    """
    return list(CLASS_NAMES)

"""
====================================
Grad-CAM Utilities
====================================

Description:
Generate Grad-CAM visualizations for explainable AI.

"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.cm as cm
import numpy as np
import tensorflow as tf
from PIL import Image


# ---------------------------------------------------------------------------
# Grad-CAM Helpers
# ---------------------------------------------------------------------------

def get_gradcam_heatmap(
    image_array: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str,
    pred_index: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a Grad-CAM heatmap for a single image.

    Args:
        image_array: Preprocessed image array of shape (H, W, C).
        model: Keras model.
        last_conv_layer_name: Name of the last convolutional layer.
        pred_index: Optional class index to target.

    Returns:
        Heatmap array normalized between 0 and 1.
    """
    image_tensor = tf.cast(image_array[np.newaxis, ...], tf.float32)

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(conv_outputs, pooled_grads), axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


def overlay_gradcam(
    original_image_path: str | Path,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.4,
    colormap: str = 'jet',
) -> Path:
    """
    Overlay a Grad-CAM heatmap on the original image and save the result.

    Args:
        original_image_path: Path to the original image.
        heatmap: Grad-CAM heatmap array.
        output_path: Destination path for the overlay image.
        alpha: Blending factor for the heatmap overlay.
        colormap: Matplotlib colormap name.

    Returns:
        Path to the saved overlay image.
    """
    image = Image.open(original_image_path).convert('RGB')
    heatmap = np.uint8(255 * heatmap)
    colormap = cm.get_cmap(colormap)
    heatmap_colored = colormap(heatmap)
    heatmap_colored = np.uint8(heatmap_colored[:, :, :3] * 255)
    heatmap_image = Image.fromarray(heatmap_colored).resize(image.size)

    overlay = Image.blend(image, heatmap_image, alpha=alpha)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path)
    return output_path

"""
====================================
EfficientNet Model Builder
====================================

Description:
Builds the EfficientNet classification model using
TensorFlow Keras and project configuration.

"""

from __future__ import annotations

from typing import Optional

import tensorflow as tf

from config.classes import NUM_CLASSES
from config.model import MODEL_CONFIG


# ---------------------------------------------------------------------------
# Model Builder
# ---------------------------------------------------------------------------

def build_efficientnet_model(
    num_classes: int = NUM_CLASSES,
    input_shape: tuple[int, int, int] = MODEL_CONFIG.input_shape,
    dropout_rate: float = MODEL_CONFIG.dropout_rate,
    pretrained_weights: str = MODEL_CONFIG.pretrained_weights,
    fine_tune: bool = MODEL_CONFIG.fine_tune,
    fine_tune_at: Optional[int] = MODEL_CONFIG.fine_tune_at,
) -> tf.keras.Model:
    """
    Build an EfficientNetB0 image classification model.

    Args:
        num_classes: Number of output classes.
        input_shape: Input image shape.
        dropout_rate: Dropout rate for classifier head.
        pretrained_weights: Pretrained weights ("imagenet" or None).
        fine_tune: Whether to fine-tune the EfficientNet backbone.
        fine_tune_at: Layer index from which fine-tuning starts.

    Returns:
        A tf.keras.Model instance.
    """

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=pretrained_weights,
        input_shape=input_shape,
        pooling="avg",
    )

    # Configure backbone
    base_model.trainable = fine_tune

    if fine_tune and fine_tune_at is not None:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=input_shape)

    # Backbone
    x = base_model(inputs, training=not base_model.trainable)

    # Classification Head
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Dropout(dropout_rate)(x)

    x = tf.keras.layers.Dense(
        256,
        activation="relu",
        kernel_initializer="he_normal",
    )(x)

    x = tf.keras.layers.Dropout(dropout_rate)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="efficientnet_classifier",
    )

    return model


def get_model_summary(model: tf.keras.Model) -> str:
    """
    Return the model summary as a string.

    Args:
        model: Keras model instance.

    Returns:
        A string containing the model summary.
    """
    string_list: list[str] = []

    model.summary(print_fn=lambda line: string_list.append(line))
    return '\n'.join(string_list)


def unfreeze_backbone(
    model: tf.keras.Model,
    fine_tune_from_layer: int,
) -> tf.keras.Model:
    """
    Unfreeze the EfficientNet backbone starting from
    a specified layer index.

    Args:
        model:
            Trained EfficientNet classifier.

        fine_tune_from_layer:
            Layer index from which training begins.

    Returns:
        Updated model.
    """

    # ---------------------------------------------------------
    # Locate EfficientNet Backbone
    # ---------------------------------------------------------

    base_model = None

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("EfficientNet backbone not found.")

    # ---------------------------------------------------------
    # Enable Fine-Tuning
    # ---------------------------------------------------------

    # Enable the backbone
    base_model.trainable = True

    # First, unfreeze every layer
    for layer in base_model.layers:
        layer.trainable = True

    # Freeze the lower layers
    for layer in base_model.layers[:fine_tune_from_layer]:
        layer.trainable = False

    # Keep BatchNormalization layers frozen
    for layer in base_model.layers[fine_tune_from_layer:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    total_layers = len(base_model.layers)

    frozen_layers = sum(
        not layer.trainable
        for layer in base_model.layers
    )

    trainable_layers = total_layers - frozen_layers

    trainable_variables = len(base_model.trainable_variables)

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("=" * 70)
    print("BACKBONE UNFROZEN")
    print("=" * 70)
    print(f"Backbone Name       : {base_model.name}")
    print(f"Total Layers        : {total_layers}")
    print(f"Frozen Layers       : {frozen_layers}")
    print(f"Trainable Layers    : {trainable_layers}")
    print(f"Trainable Variables : {trainable_variables}")
    print("=" * 70)

    return model
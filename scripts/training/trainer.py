"""
====================================
Training Pipeline
====================================

Description:
Defines training utilities, including model compilation and
fit execution for the training pipeline.

"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import tensorflow as tf

from config.model import MODEL_CONFIG
from config.paths import BEST_MODEL_DIR
from config.settings import EPOCHS, VERBOSE
from scripts.model.callbacks import get_training_callbacks
from scripts.model.losses import get_sparse_categorical_crossentropy_loss
from scripts.model.metrics import get_classification_metrics


# ---------------------------------------------------------------------------
# Training Utilities
# ---------------------------------------------------------------------------

def compile_model(
    model: tf.keras.Model,
    learning_rate: float = MODEL_CONFIG.learning_rate,
    loss: Optional[tf.keras.losses.Loss] = None,
    metrics: Optional[Sequence[tf.keras.metrics.Metric]] = None,
) -> tf.keras.Model:
    """
    Compile a Keras model using the project defaults.

    Args:
        model: Keras model instance.
        learning_rate: Learning rate for the optimizer.
        loss: Loss function.
        metrics: Metrics used during training.

    Returns:
        Compiled Keras model.
    """

    if loss is None:
        loss = get_sparse_categorical_crossentropy_loss(
            from_logits=False,
        )

    if metrics is None:
        metrics = get_classification_metrics()

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
    )

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=list(metrics),
    )

    print("=" * 70)
    print("MODEL COMPILED")
    print("=" * 70)
    print(f"Optimizer      : Adam")
    print(f"Learning Rate  : {learning_rate}")
    print(f"Loss           : {loss.name}")
    print(f"Metrics        : {[m.name for m in metrics]}")
    print("=" * 70)

    return model


def train_model(
    model: tf.keras.Model,
    train_dataset: tf.data.Dataset,
    valid_dataset: tf.data.Dataset,
    epochs: int = EPOCHS,
    callbacks: Optional[list[tf.keras.callbacks.Callback]] = None,
    steps_per_epoch: Optional[int] = None,
    validation_steps: Optional[int] = None,
) -> tf.keras.callbacks.History:
    """
    Train the model using the provided datasets.

    Args:
        model: Compiled Keras model.
        train_dataset: Training dataset.
        valid_dataset: Validation dataset.
        epochs: Number of epochs to train.
        callbacks: Optional list of callbacks.
        steps_per_epoch: Optional number of steps per epoch.
        validation_steps: Optional number of validation steps.

    Returns:
        The training History object.
    """
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if callbacks is None:
        callbacks = get_training_callbacks()

    history = model.fit(
        train_dataset,
        validation_data=valid_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=VERBOSE,
    )
    return history

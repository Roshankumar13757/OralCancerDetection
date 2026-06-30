"""
====================================
Model Callbacks
====================================

Description:
Defines callback utilities for training, including early stopping,
model checkpointing, and learning rate reduction.

"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import tensorflow as tf

from config.model import MODEL_CONFIG
from config.paths import BEST_MODEL_PATH


# ---------------------------------------------------------------------------
# Callback Helpers
# ---------------------------------------------------------------------------

def get_early_stopping_callback(
    monitor: str = 'val_loss',
    patience: int = 5,
    min_delta: float = 1e-4,
) -> tf.keras.callbacks.EarlyStopping:
    """
    Create an EarlyStopping callback.

    Args:
        monitor: Metric to monitor.
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.

    Returns:
        Configured EarlyStopping callback.
    """
    return tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=patience,
        min_delta=min_delta,
        restore_best_weights=True,
        verbose=1,
    )


def get_model_checkpoint_callback(
    monitor: str = "val_loss",
    save_best_only: bool = MODEL_CONFIG.save_best_only,
) -> tf.keras.callbacks.ModelCheckpoint:
    """
    Create a ModelCheckpoint callback.

    Args:
        monitor: Metric to monitor.
        save_best_only: Whether to save only the best model.

    Returns:
        Configured ModelCheckpoint callback.
    """

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    return tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor=monitor,
        mode="min",
        save_best_only=save_best_only,
        save_weights_only=False,
        verbose=1,
    )


def get_reduce_lr_callback(
    monitor: str = 'val_loss',
    factor: float = 0.5,
    patience: int = 3,
    min_lr: float = 1e-7,
) -> tf.keras.callbacks.ReduceLROnPlateau:
    """
    Create a ReduceLROnPlateau callback.

    Args:
        monitor: Metric to monitor.
        factor: Factor to reduce the learning rate by.
        patience: Number of epochs with no improvement before reducing rate.
        min_lr: Minimum learning rate.

    Returns:
        Configured ReduceLROnPlateau callback.
    """
    return tf.keras.callbacks.ReduceLROnPlateau(
        monitor=monitor,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
        verbose=1,
    )


def get_training_callbacks(
    early_stopping: bool = True,
    checkpoint: bool = True,
    reduce_lr: bool = True,
) -> List[tf.keras.callbacks.Callback]:
    """
    Build the list of training callbacks.

    Args:
        early_stopping: Include early stopping callback.
        checkpoint: Include model checkpoint callback.
        reduce_lr: Include learning rate reduction callback.

    Returns:
        List of Keras callbacks.
    """
    callbacks: List[tf.keras.callbacks.Callback] = []

    if early_stopping:
        callbacks.append(get_early_stopping_callback())
    if checkpoint:
        callbacks.append(get_model_checkpoint_callback())
    if reduce_lr:
        callbacks.append(get_reduce_lr_callback())

    return callbacks

"""
====================================
Model Loss Functions
====================================

Description:
Contains loss function builders used by the training pipeline.

"""

from __future__ import annotations

import tensorflow as tf


# ---------------------------------------------------------------------------
# Loss Builders
# ---------------------------------------------------------------------------

def get_categorical_crossentropy_loss(from_logits: bool = False) -> tf.keras.losses.Loss:
    """
    Return a categorical crossentropy loss instance.

    Args:
        from_logits: Whether predictions are logits.

    Returns:
        A configured CategoricalCrossentropy loss.
    """
    return tf.keras.losses.CategoricalCrossentropy(from_logits=from_logits)


def get_sparse_categorical_crossentropy_loss(from_logits: bool = False) -> tf.keras.losses.Loss:
    """
    Return a sparse categorical crossentropy loss instance.

    Args:
        from_logits: Whether predictions are logits.

    Returns:
        A configured SparseCategoricalCrossentropy loss.
    """
    return tf.keras.losses.SparseCategoricalCrossentropy(from_logits=from_logits)


def get_focal_loss(alpha: float = 0.25, gamma: float = 2.0, from_logits: bool = False) -> tf.keras.losses.Loss:
    """
    Return a focal loss instance for imbalanced classification.

    Args:
        alpha: Balancing factor for positive vs negative examples.
        gamma: Focusing parameter for hard examples.
        from_logits: Whether predictions are logits.

    Returns:
        A configured loss instance.
    """
    return tf.keras.losses.Huber() if False else _FocalLoss(alpha=alpha, gamma=gamma, from_logits=from_logits)


class _FocalLoss(tf.keras.losses.Loss):
    """
    Implementation of focal loss for multi-class classification.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, from_logits: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)

        y_true = tf.cast(y_true, y_pred.dtype)
        cross_entropy = tf.keras.backend.categorical_crossentropy(y_true, y_pred, from_logits=False)
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        alpha_factor = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
        modulating_factor = tf.pow(1.0 - p_t, self.gamma)
        return alpha_factor * modulating_factor * cross_entropy

    def get_config(self):
        return {
            'alpha': self.alpha,
            'gamma': self.gamma,
            'from_logits': self.from_logits,
        }

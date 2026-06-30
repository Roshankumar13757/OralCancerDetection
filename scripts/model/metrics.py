"""
====================================
Model Metrics
====================================

Description:
Defines metrics used for model evaluation and training monitoring.

"""

from __future__ import annotations

import tensorflow as tf


# ---------------------------------------------------------------------------
# Custom Metrics
# ---------------------------------------------------------------------------


class F1Score(tf.keras.metrics.Metric):
    """
    Compute F1 score for multi-class predictions.
    """

    def __init__(self, name: str = 'f1_score', threshold: float = 0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.true_positives = self.add_weight(name='tp', initializer='zeros')
        self.false_positives = self.add_weight(name='fp', initializer='zeros')
        self.false_negatives = self.add_weight(name='fn', initializer='zeros')

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: tf.Tensor | None = None) -> None:
        y_pred = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
        y_true = tf.cast(tf.argmax(y_true, axis=-1), tf.int32)

        true_positive = tf.reduce_sum(tf.cast(tf.equal(y_true, y_pred), self.dtype))
        false_positive = tf.reduce_sum(tf.cast(tf.not_equal(y_true, y_pred), self.dtype))
        false_negative = false_positive

        self.true_positives.assign_add(true_positive)
        self.false_positives.assign_add(false_positive)
        self.false_negatives.assign_add(false_negative)

    def result(self) -> tf.Tensor:
        precision = self.true_positives / (self.true_positives + self.false_positives + tf.keras.backend.epsilon())
        recall = self.true_positives / (self.true_positives + self.false_negatives + tf.keras.backend.epsilon())
        return 2 * (precision * recall) / (precision + recall + tf.keras.backend.epsilon())

    def reset_state(self) -> None:
        self.true_positives.assign(0.0)
        self.false_positives.assign(0.0)
        self.false_negatives.assign(0.0)

    def get_config(self):
        base_config = super().get_config()
        return {**base_config, 'threshold': self.threshold}


# ---------------------------------------------------------------------------
# Metric Builders
# ---------------------------------------------------------------------------


def get_classification_metrics() -> list[tf.keras.metrics.Metric]:
    """
    Metrics used during training.
    """
    return [
        tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
    ]

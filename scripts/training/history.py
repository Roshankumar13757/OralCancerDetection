"""
====================================
Training History Utilities
====================================

Description:
Utilities for visualizing and saving
training history.

====================================
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from config.paths import TRAINING_CURVES_DIR


# ---------------------------------------------------------
# History DataFrame
# ---------------------------------------------------------

def get_history_dataframe(
    history: tf.keras.callbacks.History,
) -> pd.DataFrame:
    """
    Convert a Keras History object into
    a pandas DataFrame.
    """
    return pd.DataFrame(history.history)


# ---------------------------------------------------------
# Plot History
# ---------------------------------------------------------

def plot_training_history(
    history: tf.keras.callbacks.History,
    metrics: Optional[List[str]] = None,
    figsize: tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Plot training history.

    Args:
        history: Keras History object.
        metrics: Metrics to plot.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """

    history_dict = history.history

    if metrics is None:
        metrics = [
            key
            for key in history_dict.keys()
            if not key.startswith("val_")
        ]

    fig, ax = plt.subplots(figsize=figsize)

    for metric in metrics:

        if metric not in history_dict:
            continue

        ax.plot(
            history_dict[metric],
            linewidth=2,
            label=metric,
        )

        val_metric = f"val_{metric}"

        if val_metric in history_dict:
            ax.plot(
                history_dict[val_metric],
                linewidth=2,
                label=val_metric,
            )

    ax.set_title("Training History")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig


# ---------------------------------------------------------
# Save Plot
# ---------------------------------------------------------

def save_training_history_plot(
    figure: plt.Figure,
    filename: str = "training_history.png",
) -> Path:
    """
    Save a training history plot.
    """

    TRAINING_CURVES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = TRAINING_CURVES_DIR / filename

    figure.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    return path


# ---------------------------------------------------------
# Save CSV
# ---------------------------------------------------------

def save_history_csv(
    history: tf.keras.callbacks.History,
    filename: str = "training_history.csv",
) -> Path:
    """
    Save training history as CSV.
    """

    TRAINING_CURVES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = TRAINING_CURVES_DIR / filename

    get_history_dataframe(history).to_csv(
        path,
        index=False,
    )

    return path
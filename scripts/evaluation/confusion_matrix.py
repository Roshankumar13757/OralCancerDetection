"""
====================================
Confusion Matrix Utilities
====================================

Description:
Generate and visualize confusion matrices for model predictions.

"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix


# ---------------------------------------------------------------------------
# Confusion Matrix Helpers
# ---------------------------------------------------------------------------

def build_confusion_matrix(
    true_labels: Iterable[int],
    predicted_labels: Iterable[int],
    labels: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Build a confusion matrix from true and predicted labels.

    Args:
        true_labels: Ground truth labels.
        predicted_labels: Predicted labels.
        labels: Optional label names for display.

    Returns:
        Confusion matrix array.
    """
    return sklearn_confusion_matrix(true_labels, predicted_labels)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    title: str = 'Confusion Matrix',
    normalize: bool = False,
    cmap: str = 'Blues',
    figsize: tuple[int, int] = (10, 8),
    save_path: Path | None = None,
) -> plt.Figure:
    """
    Plot a confusion matrix with optional normalization.

    Args:
        cm: Confusion matrix array.
        labels: List of class labels.
        title: Plot title.
        normalize: Whether to normalize values by row.
        cmap: Matplotlib colormap to use.
        figsize: Size of the figure.
        save_path: Optional path to save the figure.

    Returns:
        Matplotlib figure.
    """
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel='True label',
        xlabel='Predicted label',
        title=title,
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha='center',
                va='center',
                color='white' if cm[i, j] > thresh else 'black',
            )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
    return fig

"""
====================================
Classification Report Utilities
====================================

Description:
Generate classification reports for model predictions.

"""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np

from sklearn.metrics import classification_report as sklearn_classification_report


# ---------------------------------------------------------------------------
# Report Helpers
# ---------------------------------------------------------------------------

def build_classification_report(
    true_labels: Iterable[int],
    predicted_labels: Iterable[int],
    target_names: Optional[List[str]] = None,
    output_dict: bool = True,
) -> dict:
    """
    Build a classification report dictionary.

    Args:
        true_labels: Ground truth labels.
        predicted_labels: Predicted labels.
        target_names: Optional list of class names.
        output_dict: Whether to return a dict instead of a string.

    Returns:
        Classification report dictionary.
    """
    report = sklearn_classification_report(
        true_labels,
        predicted_labels,
        target_names=target_names,
        output_dict=output_dict,
        zero_division=0,
    )
    return report


def format_classification_report(report: dict, digits: int = 4) -> str:
    """
    Convert a classification report dictionary into a formatted string.

    Args:
        report: Classification report dictionary.
        digits: Decimal precision.

    Returns:
        Formatted report string.
    """
    lines: list[str] = []
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            precision = metrics.get('precision', 0.0)
            recall = metrics.get('recall', 0.0)
            f1_score = metrics.get('f1-score', 0.0)
            support = int(metrics.get('support', 0))
            lines.append(
                f"{label:>12}  precision={precision:.{digits}f}  recall={recall:.{digits}f}  f1-score={f1_score:.{digits}f}  support={support}"
            )
    return '\n'.join(lines)

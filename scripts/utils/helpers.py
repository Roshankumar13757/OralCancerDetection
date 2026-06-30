"""
====================================
Shared Helper Functions
====================================

Description:
Common helper functions used across the project.

"""

from __future__ import annotations

import datetime
import random
from pathlib import Path
from typing import Iterable, List, TypeVar

import numpy as np
import tensorflow as tf


T = TypeVar('T')


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def get_timestamp(format_string: str = '%Y-%m-%d_%H-%M-%S') -> str:
    """
    Return the current timestamp as a formatted string.

    Args:
        format_string: Timestamp format string.

    Returns:
        Formatted timestamp.
    """
    return datetime.datetime.now().strftime(format_string)


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducible behavior.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_list(value: T | Iterable[T]) -> List[T]:
    """
    Convert a value to a list if it is not already iterable.

    Args:
        value: A value or iterable of values.

    Returns:
        A list of values.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, (str, bytes)):
        return [value]
    return list(value)


def safe_cast(value: object, target_type: type[T], default: T) -> T:
    """
    Cast a value to a target type with a default fallback.

    Args:
        value: Value to cast.
        target_type: Target type.
        default: Default value if casting fails.

    Returns:
        Cast value or default.
    """
    try:
        return target_type(value)
    except (ValueError, TypeError):
        return default

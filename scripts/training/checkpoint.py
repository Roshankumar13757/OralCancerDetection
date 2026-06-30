"""
====================================
Checkpoint Utilities
====================================

Description:
Save and restore model checkpoints and final models.

"""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from config.paths import BEST_MODEL_DIR, CHECKPOINT_DIR, FINAL_MODEL_DIR


# ---------------------------------------------------------------------------
# Checkpoint Utilities
# ---------------------------------------------------------------------------

def get_best_model_path(filename: str = 'best_model.keras') -> Path:
    """
    Get the file path for the best model checkpoint.

    Args:
        filename: Checkpoint filename.

    Returns:
        Path object for the best model.
    """
    return BEST_MODEL_DIR / filename


def get_checkpoint_path(filename: str = 'checkpoint.keras') -> Path:
    """
    Get the file path for a checkpoint.

    Args:
        filename: Checkpoint filename.

    Returns:
        Path object for the checkpoint.
    """
    return CHECKPOINT_DIR / filename


def get_final_model_path(filename: str = 'final_model.keras') -> Path:
    """
    Get the file path for the final saved model.

    Args:
        filename: Final model filename.

    Returns:
        Path object for the final model.
    """
    return FINAL_MODEL_DIR / filename


def save_model(model: tf.keras.Model, path: str | Path) -> Path:
    """
    Save a Keras model to disk.

    Args:
        model: Keras model instance.
        path: Destination path.

    Returns:
        The path to the saved model.
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    model.save(path_obj)
    return path_obj


def load_model(
    path: str | Path,
    compile: bool = False,
    custom_objects: dict | None = None,
) -> tf.keras.Model:
    """
    Load a saved Keras model.

    Args:
        path: Path to the saved model.
        compile: Whether to compile the model after loading.
        custom_objects: Optional dictionary of custom layers,
            losses or metrics.

    Returns:
        Loaded Keras model.

    Raises:
        FileNotFoundError:
            If the model file does not exist.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found:\n{path}"
        )

    return tf.keras.models.load_model(
        filepath=path,
        compile=compile,
        custom_objects=custom_objects,
    )

"""
====================================
Project Logger
====================================

Description:
Logging utilities for console and file output.

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from config.paths import LOGS_DIR


# ---------------------------------------------------------------------------
# Logger Utilities
# ---------------------------------------------------------------------------

def get_logger(name: str, log_file: Optional[str | Path] = None, level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a logger.

    Args:
        name: Logger name.
        log_file: Optional file path to save logs.
        level: Logging level.

    Returns:
        Configured logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        log_path = Path(log_file)
    else:
        log_path = LOGS_DIR / f'{name}.log'

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger

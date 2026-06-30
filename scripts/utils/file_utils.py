"""
====================================
File Utilities
====================================

Description:
File handling utilities used across the project.

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List


# ---------------------------------------------------------------------------
# File Utilities
# ---------------------------------------------------------------------------

def create_directory(path: str | Path) -> Path:
    """
    Ensure a directory exists.

    Args:
        path: Directory path.

    Returns:
        The directory Path.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_path(path: str | Path) -> Path:
    """
    Resolve a file or directory path to an absolute Path.

    Args:
        path: Path string or Path object.

    Returns:
        Resolved absolute Path.
    """
    return Path(path).expanduser().resolve()


def list_files(path: str | Path, extensions: Iterable[str] | None = None) -> List[Path]:
    """
    List files in a directory optionally filtered by extensions.

    Args:
        path: Directory to search.
        extensions: Optional file extensions to include.

    Returns:
        Sorted list of file Paths.
    """
    directory = resolve_path(path)
    if not directory.is_dir():
        return []

    files = [child for child in directory.iterdir() if child.is_file()]
    if extensions:
        extensions = {ext.lower() if ext.startswith('.') else f'.{ext.lower()}' for ext in extensions}
        files = [file for file in files if file.suffix.lower() in extensions]

    return sorted(files)


def read_text(path: str | Path) -> str:
    """
    Read text content from a file.

    Args:
        path: Path to the text file.

    Returns:
        File contents as a string.
    """
    return resolve_path(path).read_text(encoding='utf-8')


def write_text(path: str | Path, content: str) -> Path:
    """
    Write text content to a file.

    Args:
        path: Destination file path.
        content: Text content to write.

    Returns:
        Path to the written file.
    """
    file_path = resolve_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding='utf-8')
    return file_path


def read_json(path: str | Path) -> dict:
    """
    Read JSON contents from a file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON dictionary.
    """
    return json.loads(read_text(path))


def write_json(path: str | Path, data: dict) -> Path:
    """
    Write a dictionary to a JSON file.

    Args:
        path: Destination file path.
        data: Dictionary to serialize.

    Returns:
        Path to the written JSON file.
    """
    file_path = resolve_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    return file_path

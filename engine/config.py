"""
Configuration module for the VSM Recommendation Engine.

Contains constants and helper functions for loading external resources
such as the Indonesian stopwords list.
"""

import os
import json
import warnings

# ---- Paths ------------------------------------------------------------------
# Base directory of the project (two levels up from this file)
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE_DIR, "data")
DEFAULT_STOPWORDS_PATH = os.path.join(DATA_DIR, "stopwords_id.txt")
DEFAULT_HIMA_PATH = os.path.join(DATA_DIR, "hima.json")

# ---- Constants --------------------------------------------------------------
MIN_QUERY_LENGTH = 50  # minimum character count for a valid query


# ---- Helpers ----------------------------------------------------------------
def load_stopwords(path: str | None = None) -> set[str]:
    """
    Load Indonesian stopwords from a plain-text file (one word per line).

    Args:
        path: Path to the stopwords file. Defaults to data/stopwords_id.txt.

    Returns:
        A set of lowercase stopword strings.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
    """
    filepath = path or DEFAULT_STOPWORDS_PATH

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Stopwords file not found at: {filepath}\n"
            "Make sure data/stopwords_id.txt exists in the project root."
        )

    with open(filepath, "r", encoding="utf-8") as f:
        stopwords = {
            line.strip().lower()
            for line in f
            if line.strip() and not line.startswith("#")
        }

    if not stopwords:
        raise ValueError(
            f"Stopwords file is empty or contains no valid entries: {filepath}"
        )

    return stopwords


def load_stopwords_safe(path: str | None = None) -> set[str]:
    """
    Load stopwords with graceful fallback.

    If the file is missing or unreadable, emits a RuntimeWarning and
    returns an **empty set** so the application can still run (stopword
    removal becomes a no-op).

    Args:
        path: Path to the stopwords file. Defaults to data/stopwords_id.txt.

    Returns:
        A set of lowercase stopword strings, or an empty set on failure.
    """
    try:
        return load_stopwords(path)
    except (FileNotFoundError, ValueError) as exc:
        warnings.warn(
            f"Tidak dapat memuat stopwords: {exc}. "
            "Stopword removal akan dilewati.",
            RuntimeWarning,
        )
        return set()


def load_hima_data(path: str | None = None) -> list[dict]:
    """
    Load Hima profiles from a JSON file.

    Args:
        path: Path to the Hima JSON file. Defaults to data/hima.json.

    Returns:
        List of Hima profile dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    filepath = path or DEFAULT_HIMA_PATH

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Hima data file not found at: {filepath}\n"
            "Make sure data/hima.json exists in the project root."
        )

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(
            f"Hima data file is empty or not a valid list: {filepath}"
        )

    return data

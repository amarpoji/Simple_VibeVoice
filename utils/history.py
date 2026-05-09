"""
utils/history.py
─────────────────
Generation history — stores metadata about every audio file produced by
VibeVoicer so users can browse, replay, and re-download past results.

Storage format: JSON-lines file (``outputs/history.jsonl``).
Each line is one JSON object representing a single generation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_HISTORY_FILE = Path("outputs") / "history.jsonl"


# ────────────────────────────────────────────────────────────────────────
#  Public API
# ────────────────────────────────────────────────────────────────────────

def append_record(
    audio_path: Path | str,
    text_snippet: str,
    model: str,
    speakers: list[str],
    settings: dict[str, Any],
    history_file: Path | str = _DEFAULT_HISTORY_FILE,
) -> dict[str, Any]:
    """
    Append a new generation record to the history file.

    Parameters
    ----------
    audio_path : Path | str
        Absolute path to the generated audio file.
    text_snippet : str
        First 200 characters of the input text (for display).
    model : str
        Model name used, e.g. "realtime" or "multispeaker".
    speakers : list[str]
        Voice names used in this generation.
    settings : dict
        Dict of TTS settings (temperature, speed, etc.).
    history_file : Path | str
        Path to the JSONL history file.

    Returns
    -------
    dict
        The record that was written.
    """
    history_file = Path(history_file)
    history_file.parent.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "id": int(time.time() * 1000),            # millisecond timestamp as ID
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audio_path": str(audio_path),
        "text_snippet": text_snippet[:200],
        "model": model,
        "speakers": speakers,
        "settings": settings,
    }

    with history_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(f"History record saved: {record['id']}")
    return record


def load_history(
    history_file: Path | str = _DEFAULT_HISTORY_FILE,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """
    Load the most recent *limit* records from the history file.

    Parameters
    ----------
    history_file : Path | str
        Path to the JSONL history file.
    limit : int
        Maximum number of records to return (most recent first).

    Returns
    -------
    list[dict]
        Records in reverse-chronological order (newest first).
    """
    history_file = Path(history_file)
    if not history_file.exists():
        return []

    records: list[dict[str, Any]] = []
    with history_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping malformed history line: {e}")

    # Newest first
    records.reverse()
    return records[:limit]


def clear_history(history_file: Path | str = _DEFAULT_HISTORY_FILE) -> int:
    """
    Delete all history records.

    Returns
    -------
    int
        Number of records deleted.
    """
    history_file = Path(history_file)
    count = len(load_history(history_file, limit=10_000))
    if history_file.exists():
        history_file.unlink()
        logger.info(f"History cleared — deleted {count} records")
    return count

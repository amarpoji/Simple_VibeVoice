"""
utils/env.py
────────────
Loads environment variables from a .env file and exposes
typed configuration values to the rest of the application.

Usage
-----
    from utils.env import load_env, cfg
    load_env()          # call once at app startup
    print(cfg.DEVICE)   # "auto" | "cuda" | "cpu"
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def load_env(env_file: str | Path = ".env") -> None:
    """
    Load variables from *env_file* into ``os.environ``.
    Silently does nothing if the file doesn't exist —
    that's fine when environment variables are set by the OS.
    """
    env_path = Path(env_file)
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


@dataclass
class Config:
    """
    Typed wrapper around the most commonly used env vars.
    Fields are read lazily from ``os.environ`` at access time.
    """

    # Hugging Face auth token (optional for public models)
    HUGGINGFACE_TOKEN: str = field(
        default_factory=lambda: os.getenv("HUGGINGFACE_TOKEN", "")
    )

    # "realtime" or "multispeaker"
    VIBEVOICE_MODEL: str = field(
        default_factory=lambda: os.getenv("VIBEVOICE_MODEL", "realtime")
    )

    # "auto", "cuda", or "cpu"
    DEVICE: str = field(
        default_factory=lambda: os.getenv("DEVICE", "auto")
    )

    # Directory for saving generated audio files
    OUTPUT_DIR: Path = field(
        default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "outputs"))
    )

    # Gradio server settings
    APP_HOST: str = field(
        default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0")
    )
    APP_PORT: int = field(
        default_factory=lambda: int(os.getenv("APP_PORT", "7860"))
    )
    APP_SHARE: bool = field(
        default_factory=lambda: os.getenv("APP_SHARE", "false").lower() == "true"
    )

    LOG_LEVEL: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper()
    )

    def ensure_dirs(self) -> None:
        """Create any required directories that don't exist yet."""
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Singleton — import and use directly:  from utils.env import cfg
cfg = Config()

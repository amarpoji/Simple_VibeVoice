"""
utils/audio.py
──────────────
Audio helper functions used across the project:
  - convert WAV → MP3
  - split long text into chunks for long-form generation
  - merge multiple audio segments
  - save generated audio with a timestamped filename
"""

from __future__ import annotations

import io
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.logger import get_logger

logger = get_logger(__name__)

# ── pydub for MP3 export (requires ffmpeg on PATH) ──────────────────────
try:
    from pydub import AudioSegment

    _PYDUB_AVAILABLE = True
except ImportError:
    _PYDUB_AVAILABLE = False
    logger.warning("pydub not found — MP3 export will save as WAV instead.")

# ── ffmpeg availability check ────────────────────────────────────────────
_FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None
if _PYDUB_AVAILABLE and not _FFMPEG_AVAILABLE:
    logger.warning(
        "ffmpeg not found on PATH — MP3 export disabled. "
        "Install ffmpeg: https://ffmpeg.org/download.html"
    )


# ────────────────────────────────────────────────────────────────────────
#  Public helpers
# ────────────────────────────────────────────────────────────────────────

def numpy_to_wav_bytes(audio_array: np.ndarray, sample_rate: int = 24_000) -> bytes:
    """
    Convert a numpy float32 array to WAV bytes in memory (no disk I/O).

    Parameters
    ----------
    audio_array : np.ndarray
        Float32 PCM samples, shape (samples,) or (samples, channels).
    sample_rate : int
        Sample rate in Hz.  VibeVoice outputs 24 000 Hz audio.

    Returns
    -------
    bytes
        Raw WAV file bytes.
    """
    buf = io.BytesIO()
    sf.write(buf, audio_array, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def save_audio(
    audio_array: np.ndarray,
    output_dir: Path,
    sample_rate: int = 24_000,
    prefix: str = "story",
    as_mp3: bool = True,
) -> Path:
    """
    Save *audio_array* to *output_dir* as MP3 (or WAV if ffmpeg unavailable).

    Parameters
    ----------
    audio_array : np.ndarray
        Float32 PCM audio.
    output_dir : Path
        Destination directory (created if it doesn't exist).
    sample_rate : int
        Sample rate of the audio.
    prefix : str
        Filename prefix, e.g. "story" → "story_20250901_143055.mp3".
    as_mp3 : bool
        If True and ffmpeg is available, encode to MP3.  Otherwise WAV.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    use_mp3 = as_mp3 and _PYDUB_AVAILABLE and _FFMPEG_AVAILABLE

    extension = "mp3" if use_mp3 else "wav"
    out_path = output_dir / f"{prefix}_{timestamp}.{extension}"

    if use_mp3:
        # Write WAV to memory, then convert to MP3 via pydub/ffmpeg
        wav_bytes = numpy_to_wav_bytes(audio_array, sample_rate)
        segment = AudioSegment.from_wav(io.BytesIO(wav_bytes))
        segment.export(str(out_path), format="mp3", bitrate="192k")
        logger.info(f"Saved MP3 → {out_path}")
    else:
        # Fallback: save as WAV directly
        sf.write(str(out_path), audio_array, sample_rate, subtype="PCM_16")
        logger.info(f"Saved WAV → {out_path}")

    return out_path


def merge_audio_segments(
    segments: list[np.ndarray],
    sample_rate: int = 24_000,
    silence_ms: int = 500,
) -> np.ndarray:
    """
    Concatenate multiple audio segments with a short silence between them.

    Parameters
    ----------
    segments : list[np.ndarray]
        List of float32 audio arrays to concatenate.
    sample_rate : int
        Sample rate in Hz.
    silence_ms : int
        Duration of silence to insert between segments, in milliseconds.

    Returns
    -------
    np.ndarray
        Single concatenated float32 audio array.
    """
    silence_samples = int(sample_rate * silence_ms / 1000)
    silence = np.zeros(silence_samples, dtype=np.float32)

    parts: list[np.ndarray] = []
    for i, seg in enumerate(segments):
        parts.append(seg.astype(np.float32))
        if i < len(segments) - 1:
            parts.append(silence)  # add pause between segments

    return np.concatenate(parts)


def chunk_text(text: str, max_chars: int = 1_000) -> list[str]:
    """
    Split *text* into chunks of at most *max_chars* characters,
    breaking on sentence boundaries when possible.

    This is useful for long-form narration where very long texts may
    exceed the model's context window.

    Parameters
    ----------
    text : str
        Input text to split.
    max_chars : int
        Soft maximum characters per chunk.

    Returns
    -------
    list[str]
        Ordered list of text chunks.
    """
    # Try to split on sentence-ending punctuation
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current_len + len(sentence) > max_chars and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += len(sentence) + 1

    if current:
        chunks.append(" ".join(current))

    return chunks

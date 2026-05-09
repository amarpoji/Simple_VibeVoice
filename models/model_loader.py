"""
models/model_loader.py
───────────────────────
Provides:
  - ``BaseTTSModel``      — abstract interface all TTS backends must implement
  - ``EdgeTTSModel``      — wraps Microsoft Edge TTS (real voice, no GPU needed)
  - ``load_tts_model``    — factory function; returns the right backend

Edge TTS uses Microsoft's cloud voices (same engine as Windows Narrator / Edge
browser Read Aloud). It requires an internet connection but no API key.
"""

from __future__ import annotations

import abc
import asyncio
import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────
#  Abstract base class
# ────────────────────────────────────────────────────────────────────────

class BaseTTSModel(abc.ABC):
    """
    All TTS backends must implement this interface.

    Attributes
    ----------
    name : str        Human-readable model name.
    sample_rate : int Native output sample rate in Hz.
    """

    name: str = "BaseTTS"
    sample_rate: int = 24_000

    @abc.abstractmethod
    def load(self, device: str = "auto") -> None:
        """Initialise the backend (download weights, warm up API, etc.)."""

    @abc.abstractmethod
    def generate(
        self,
        text: str,
        speaker: str = "default",
        temperature: float = 0.8,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Synthesise *text* and return float32 PCM audio.

        Returns
        -------
        np.ndarray
            Float32 array, shape ``(samples,)``, at ``self.sample_rate`` Hz.
        """

    def is_loaded(self) -> bool:
        return getattr(self, "_loaded", False)


# ────────────────────────────────────────────────────────────────────────
#  Edge TTS model  (Microsoft Edge Text-to-Speech)
# ────────────────────────────────────────────────────────────────────────

class EdgeTTSModel(BaseTTSModel):
    """
    Uses Microsoft Edge TTS (``edge-tts`` package) for real voice generation.

    Features
    --------
    - 400+ voices across 100+ languages — completely free
    - No GPU, no API key, no local model download required
    - Requires internet connection (calls Microsoft's cloud service)
    - Supports speed adjustment via SSML rate parameter

    Install
    -------
        pip install edge-tts
    """

    name = "Edge TTS (Microsoft)"
    sample_rate = 24_000   # We resample MP3 output to this rate

    # ── Available English voices ──────────────────────────────────────────
    # Format: display name → edge-tts voice ID
    VOICE_MAP: dict[str, str] = {
        # US English — Natural Neural voices
        "Carter (US Male)":       "en-US-AndrewMultilingualNeural",
        "Aria (US Female)":       "en-US-AriaNeural",
        "Guy (US Male)":          "en-US-GuyNeural",
        "Jenny (US Female)":      "en-US-JennyNeural",
        "Davis (US Male)":        "en-US-DavisNeural",
        "Emma (US Female)":       "en-US-EmmaMultilingualNeural",
        "Brian (US Male)":        "en-US-BrianMultilingualNeural",
        # UK English
        "Abbi (UK Female)":       "en-GB-AbbiNeural",
        "Ryan (UK Male)":         "en-GB-RyanNeural",
        "Sonia (UK Female)":      "en-GB-SoniaNeural",
        "Thomas (UK Male)":       "en-GB-ThomasNeural",
        # Australian / other
        "Natasha (AU Female)":    "en-AU-NatashaNeural",
        "William (AU Male)":      "en-AU-WilliamNeural",
    }

    AVAILABLE_SPEAKERS = list(VOICE_MAP.keys())

    def __init__(self) -> None:
        self._loaded = False

    def load(self, device: str = "auto") -> None:
        """Verify edge-tts is importable and list available voices."""
        try:
            import edge_tts  # noqa: F401
            self._loaded = True
            logger.info(
                f"{self.name} ready — {len(self.AVAILABLE_SPEAKERS)} voices available ✓"
            )
        except ImportError:
            logger.error(
                "edge-tts not installed. Run: pip install edge-tts"
            )
            self._loaded = False
            raise

    def generate(
        self,
        text: str,
        speaker: str = "Carter (US Male)",
        temperature: float = 0.8,   # not used by Edge TTS, kept for API compat
        speed: float = 1.0,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Synthesise *text* using Microsoft Edge TTS.

        Parameters
        ----------
        text : str
            The text to synthesise (plain text or SSML).
        speaker : str
            One of the keys in ``VOICE_MAP`` (e.g. ``"Aria (US Female)"``).
        speed : float
            1.0 = normal speed. Maps to SSML rate: 0.5 = 50% slower, 2.0 = 2× faster.

        Returns
        -------
        np.ndarray  float32, mono, at ``self.sample_rate`` Hz.
        """
        if not self._loaded:
            raise RuntimeError("Call load() before generate()")

        # Resolve voice name
        voice_id = self.VOICE_MAP.get(speaker)
        if voice_id is None:
            # Fallback: try treating speaker directly as a voice ID
            if speaker in self.VOICE_MAP.values():
                voice_id = speaker
            else:
                logger.warning(
                    f"Unknown speaker {speaker!r} — using default voice."
                )
                voice_id = "en-US-AriaNeural"

        # Convert speed (1.0) → SSML rate (+0%, +50%, -25%, etc.)
        rate_str = _speed_to_rate(speed)

        logger.info(
            f"Edge TTS | voice={voice_id!r} | rate={rate_str} | chars={len(text)}"
        )

        # Run async edge-tts in a sync context
        mp3_bytes = asyncio.run(_synthesise_edge(text, voice_id, rate_str))

        # Decode MP3 → numpy float32 PCM
        audio = _mp3_bytes_to_numpy(mp3_bytes, self.sample_rate)
        return audio


# ────────────────────────────────────────────────────────────────────────
#  Factory
# ────────────────────────────────────────────────────────────────────────

def load_tts_model(
    model_type: str = "realtime",
    device: str = "auto",
) -> BaseTTSModel:
    """
    Factory — always returns an EdgeTTSModel regardless of model_type.
    (VibeVoice TTS was removed from GitHub; Edge TTS is used as the backend.)
    """
    logger.info(
        f"Initialising Edge TTS backend "
        f"(requested model_type={model_type!r} mapped to Edge TTS)"
    )
    model = EdgeTTSModel()
    model.load(device=device)
    return model


# ────────────────────────────────────────────────────────────────────────
#  Internal async helpers
# ────────────────────────────────────────────────────────────────────────

async def _synthesise_edge(text: str, voice: str, rate: str) -> bytes:
    """Call edge-tts and return the raw MP3 bytes."""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    buf.seek(0)
    return buf.read()


def _mp3_bytes_to_numpy(mp3_bytes: bytes, target_sr: int) -> np.ndarray:
    """
    Decode MP3 bytes → float32 numpy array at *target_sr* Hz.

    Uses pydub (which wraps ffmpeg) if available, otherwise falls back
    to the ``soundfile`` / ``librosa`` path.
    """
    # ── Try pydub first ──────────────────────────────────────────────────
    try:
        from pydub import AudioSegment

        seg = AudioSegment.from_mp3(io.BytesIO(mp3_bytes))
        seg = seg.set_frame_rate(target_sr).set_channels(1)
        raw = np.array(seg.get_array_of_samples(), dtype=np.float32)
        raw /= 32768.0   # int16 → float32 normalise
        return raw

    except Exception:
        pass

    # ── Fallback: write temp file, read with soundfile ───────────────────
    try:
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(mp3_bytes)
            tmp_path = f.name

        data, sr = sf.read(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)

        if data.ndim > 1:
            data = data.mean(axis=1)   # stereo → mono
        if sr != target_sr:
            # Simple linear resample (good enough; install librosa for quality)
            target_len = int(len(data) * target_sr / sr)
            indices = np.linspace(0, len(data) - 1, target_len)
            data = np.interp(indices, np.arange(len(data)), data)
        return data.astype(np.float32)

    except Exception as e:
        logger.error(f"Could not decode MP3: {e}")
        # Last resort stub
        return _generate_stub_audio("fallback", target_sr)


# ────────────────────────────────────────────────────────────────────────
#  Utility helpers
# ────────────────────────────────────────────────────────────────────────

def _speed_to_rate(speed: float) -> str:
    """
    Convert a numeric speed multiplier (0.5–2.0) to an SSML rate string.

    Edge TTS rate examples: "+0%", "+50%", "-25%"
    """
    pct = int(round((speed - 1.0) * 100))
    if pct >= 0:
        return f"+{pct}%"
    return f"{pct}%"   # already negative


def _generate_stub_audio(text: str, sample_rate: int) -> np.ndarray:
    """Sine-wave beep placeholder — used only if all decoders fail."""
    duration = min(max(len(text) * 0.05, 0.5), 10.0)
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

"""
backend/tts_service.py
───────────────────────
The ``TTSService`` class is the single point of contact between the
Gradio frontend and the VibeVoice model backends.

Responsibilities
----------------
1.  Load / manage the TTS model (lazy-loading on first use)
2.  Accept high-level generation requests with validation
3.  Parse dialogue text → speaker-tagged segments
4.  Call the model for each segment (or the whole text at once)
5.  Merge segments and save the result to disk
6.  Record generation in the history log
7.  Return both the audio path and a numpy array for immediate playback

Design principle
----------------
Keep this class free of Gradio / UI concepts.  It should be testable in
isolation with plain Python (``pytest backend/test_tts_service.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from models.model_loader import BaseTTSModel, load_tts_model
from utils.audio import merge_audio_segments, save_audio, chunk_text
from utils.env import cfg
from utils.history import append_record
from utils.logger import get_logger
from utils.text_parser import (
    DialogueLine,
    assign_speaker_ids,
    parse_dialogue,
    get_unique_speakers,
)

logger = get_logger(__name__)


# ────────────────────────────────────────────────────────────────────────
#  Request / Response data classes
# ────────────────────────────────────────────────────────────────────────

@dataclass
class GenerationRequest:
    """All parameters needed for a single TTS generation."""

    text: str                       # input text (plain or dialogue-tagged)
    mode: str = "narration"         # "narration" | "dialogue" | "podcast"
    model_type: str = "edge-tts"    # "edge-tts" (default)
    speaker: str = "Carter (US Male)"  # primary voice
    speaker2: str = "Aria (US Female)"  # second voice for dialogue/podcast
    temperature: float = 0.8        # creativity / randomness (0.0–1.5)
    speed: float = 1.0              # speech speed (0.5–2.0)
    speaker_count: int = 2          # number of speakers for dialogue mode
    language: str = "en"            # "en" | "ar"
    save_as_mp3: bool = True        # False → save as WAV
    output_prefix: str = "story"    # prefix for the saved filename


@dataclass
class GenerationResult:
    """Output of a successful generation."""

    audio_array: np.ndarray         # float32 PCM, shape (samples,)
    sample_rate: int                # e.g. 24_000
    audio_path: Path                # saved file path
    speakers_used: list[str] = field(default_factory=list)
    num_segments: int = 1
    duration_seconds: float = 0.0


# ────────────────────────────────────────────────────────────────────────
#  Service class
# ────────────────────────────────────────────────────────────────────────

class TTSService:
    """
    Orchestrates TTS generation end-to-end.

    Parameters
    ----------
    model_type : str
        Which VibeVoice model to use: ``"realtime"`` or ``"multispeaker"``.
    device : str
        ``"auto"``, ``"cuda"``, or ``"cpu"``.
    output_dir : Path | str
        Where to save generated audio files.

    Examples
    --------
    >>> service = TTSService(model_type="realtime")
    >>> result = service.generate(GenerationRequest(text="Hello world!"))
    >>> print(result.audio_path)
    """

    def __init__(
        self,
        model_type: str = "realtime",
        device: str = "auto",
        output_dir: Path | str | None = None,
    ) -> None:
        self._model_type = model_type
        self._device = device
        self._output_dir = Path(output_dir or cfg.OUTPUT_DIR)
        self._model: BaseTTSModel | None = None

    # ── Model management ────────────────────────────────────────────────

    def load_model(self) -> None:
        """Explicitly load the model. Called automatically by generate()."""
        if self._model is not None and self._model.is_loaded():
            return  # already loaded
        logger.info(
            f"Loading model type={self._model_type!r}, device={self._device!r}"
        )
        self._model = load_tts_model(
            model_type=self._model_type,
            device=self._device,
        )

    def switch_model(self, model_type: str, device: str = "auto") -> None:
        """
        Hot-swap the TTS model without restarting the app.
        The old model is released before loading the new one.
        """
        logger.info(f"Switching model → {model_type!r}")
        self._model = None
        self._model_type = model_type
        self._device = device
        self.load_model()

    @property
    def model(self) -> BaseTTSModel:
        """Lazy-load on first access."""
        self.load_model()
        assert self._model is not None
        return self._model

    @property
    def available_speakers(self) -> list[str]:
        """Return the voice list for the current model."""
        return getattr(self.model, "AVAILABLE_SPEAKERS", ["default"])

    # ── Core generation ─────────────────────────────────────────────────

    def generate(self, req: GenerationRequest) -> GenerationResult:
        """
        Run TTS generation for a single :class:`GenerationRequest`.

        Handles mode routing:
        - ``"narration"`` — single speaker, long text chunked automatically
        - ``"dialogue"``  — parse speaker tags, use per-speaker voices
        - ``"podcast"``   — alias for dialogue with 2 speakers

        Parameters
        ----------
        req : GenerationRequest

        Returns
        -------
        GenerationResult
        """
        _validate_request(req)

        # Switch model if the user changed it via the settings panel
        if self._model_type != req.model_type:
            self.switch_model(req.model_type, self._device)
        else:
            self.load_model()

        logger.info(
            f"Starting generation | mode={req.mode!r} | "
            f"model={self._model_type!r} | chars={len(req.text)}"
        )

        # Route to the appropriate generation pipeline
        if req.mode in ("dialogue", "podcast"):
            return self._generate_dialogue(req)
        else:
            return self._generate_narration(req)

    # ── Narration pipeline ───────────────────────────────────────────────

    def _generate_narration(self, req: GenerationRequest) -> GenerationResult:
        """
        Single-speaker narration.
        Long texts are automatically split into ≤ 1 000-char chunks.
        """
        chunks = chunk_text(req.text, max_chars=1_000)
        logger.info(f"Narration: {len(chunks)} chunk(s)")

        segments: list[np.ndarray] = []
        for i, chunk in enumerate(chunks, 1):
            logger.debug(f"  Chunk {i}/{len(chunks)}: {chunk[:60]!r}…")
            audio = self.model.generate(
                text=chunk,
                speaker=req.speaker,
                temperature=req.temperature,
                speed=req.speed,
            )
            segments.append(audio)

        merged = merge_audio_segments(segments, self.model.sample_rate)
        return self._finalise(merged, req, speakers=[req.speaker])

    # ── Dialogue pipeline ────────────────────────────────────────────────

    def _generate_dialogue(self, req: GenerationRequest) -> GenerationResult:
        """
        Multi-speaker dialogue.
        Each speaker tag gets its own voice from the model's speaker list.
        """
        lines: list[DialogueLine] = parse_dialogue(req.text)
        # Use the two user-selected voices as the voice pool
        voices = [req.speaker, req.speaker2]
        voice_map: dict[str, str] = assign_speaker_ids(lines, voices)

        logger.info(f"Dialogue: {len(lines)} line(s), {len(voice_map)} speaker(s)")

        segments: list[np.ndarray] = []
        for line in lines:
            if not line.text.strip():
                continue
            voice = voice_map.get(line.speaker, voices[0])
            logger.debug(f"  [{line.speaker} → {voice}]: {line.text[:60]!r}…")
            audio = self.model.generate(
                text=line.text,
                speaker=voice,
                temperature=req.temperature,
                speed=req.speed,
            )
            segments.append(audio)

        merged = merge_audio_segments(
            segments,
            self.model.sample_rate,
            silence_ms=300,  # shorter pause between dialogue lines
        )
        speakers_used = list(voice_map.values())
        return self._finalise(merged, req, speakers=speakers_used, num_segments=len(segments))

    # ── Finalisation ─────────────────────────────────────────────────────

    def _finalise(
        self,
        audio: np.ndarray,
        req: GenerationRequest,
        speakers: list[str],
        num_segments: int = 1,
    ) -> GenerationResult:
        """Save audio, write history, build and return the result object."""
        audio_path = save_audio(
            audio,
            output_dir=self._output_dir,
            sample_rate=self.model.sample_rate,
            prefix=req.output_prefix,
            as_mp3=req.save_as_mp3,
        )

        duration = len(audio) / self.model.sample_rate

        # Record in history
        append_record(
            audio_path=audio_path,
            text_snippet=req.text[:200],
            model=self._model_type,
            speakers=speakers,
            settings={
                "mode": req.mode,
                "temperature": req.temperature,
                "speed": req.speed,
                "speaker_count": req.speaker_count,
                "language": req.language,
            },
        )

        return GenerationResult(
            audio_array=audio,
            sample_rate=self.model.sample_rate,
            audio_path=audio_path,
            speakers_used=speakers,
            num_segments=num_segments,
            duration_seconds=round(duration, 2),
        )


# ────────────────────────────────────────────────────────────────────────
#  Validation helper
# ────────────────────────────────────────────────────────────────────────

def _validate_request(req: GenerationRequest) -> None:
    """Raise ValueError with a user-friendly message for invalid inputs."""
    if not req.text or not req.text.strip():
        raise ValueError("Text cannot be empty.")

    if len(req.text) > 50_000:
        raise ValueError(
            f"Text too long ({len(req.text):,} chars). "
            "Please limit to 50,000 characters per generation."
        )

    if req.temperature < 0.0 or req.temperature > 2.0:
        raise ValueError("Temperature must be between 0.0 and 2.0.")

    if req.speed < 0.25 or req.speed > 4.0:
        raise ValueError("Speed must be between 0.25 and 4.0.")

    if req.speaker_count < 1 or req.speaker_count > 4:
        raise ValueError("Speaker count must be between 1 and 4.")

    valid_modes = {"narration", "dialogue", "podcast"}
    if req.mode not in valid_modes:
        raise ValueError(f"Mode must be one of {sorted(valid_modes)}.")

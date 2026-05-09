"""
backend/script_transformer.py
──────────────────────────────
Uses an LLM (Groq by default) to rewrite plain text into a
multi-speaker dialogue or podcast script with ``[Speaker]: `` tags.

Supported backends
------------------
- groq      → Groq Cloud (free tier, very fast). Set GROQ_API_KEY in .env
- ollama    → Local Ollama server. Set OLLAMA_BASE_URL (default: localhost:11434)
- openai    → OpenAI API. Set OPENAI_API_KEY in .env

Configure in .env:
    LLM_BACKEND=groq
    GROQ_API_KEY=gsk_...
    LLM_MODEL=llama-3.3-70b-versatile
"""

from __future__ import annotations

import os
from typing import Literal

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────

_DIALOGUE_SYSTEM = """\
You are a script writer. Convert the user's text into a natural two-person
dialogue. Use exactly this tag format for every line:

[Alice]: <what Alice says>
[Bob]: <what Bob says>

Rules:
- Preserve all key facts and ideas from the original.
- Make it flow naturally — not robotic.
- Keep turns roughly equal in length.
- Do NOT add any extra commentary, preamble, or markdown — output ONLY the tagged lines.
- Aim for 6–20 lines of dialogue.
"""

_PODCAST_SYSTEM = """\
You are a podcast script writer. Convert the user's text into a lively,
informative podcast-style conversation between two hosts named Alex and Sam.

Use exactly this tag format:

[Alex]: <what Alex says>
[Sam]: <what Sam says>

Rules:
- Alex is the main explainer; Sam asks clarifying questions and adds insights.
- Start with a brief intro by Alex ("Welcome to the show...").
- Preserve all key facts from the original text.
- Keep it engaging and conversational — contractions, natural speech.
- Do NOT add any extra commentary or markdown — output ONLY the tagged lines.
- Aim for 8–24 lines.
"""

_NARRATION_SYSTEM = """\
You are an audiobook narrator script editor. Clean up and lightly polish the
user's text for text-to-speech narration. 

Rules:
- Fix any awkward phrasing for spoken delivery.
- Expand abbreviations (e.g. "Dr." → "Doctor").
- Keep the original meaning exactly.
- Output ONLY the cleaned text — no tags, no commentary.
"""


# ────────────────────────────────────────────────────────────────────────
#  Main transformer class
# ────────────────────────────────────────────────────────────────────────

class ScriptTransformer:
    """
    Rewrites plain text into a tagged dialogue/podcast script using an LLM.

    Parameters
    ----------
    backend : str
        ``"groq"`` | ``"ollama"`` | ``"openai"``
    model : str
        Model name for the chosen backend.
    """

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
    ) -> None:
        self.backend = backend or os.getenv("LLM_BACKEND", "groq")
        self.model = model or os.getenv("LLM_MODEL", _default_model(self.backend))
        logger.info(
            f"ScriptTransformer: backend={self.backend!r}, model={self.model!r}"
        )

    # ── Public API ──────────────────────────────────────────────────────

    def transform(
        self,
        text: str,
        mode: Literal["dialogue", "podcast", "narration"] = "dialogue",
        speaker1: str = "Alice",
        speaker2: str = "Bob",
    ) -> str:
        """
        Transform *text* into the requested script format.

        Parameters
        ----------
        text : str
            Raw user input.
        mode : str
            ``"dialogue"`` | ``"podcast"`` | ``"narration"``
        speaker1, speaker2 : str
            Speaker names to use in the script (for dialogue mode).

        Returns
        -------
        str
            Tagged script ready for :func:`utils.text_parser.parse_dialogue`.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        system_prompt = self._build_system_prompt(mode, speaker1, speaker2)
        user_prompt = f"Here is the text to transform:\n\n{text.strip()}"

        logger.info(
            f"Transforming text | mode={mode!r} | backend={self.backend!r} | "
            f"chars={len(text)}"
        )

        if self.backend == "groq":
            return self._call_groq(system_prompt, user_prompt)
        elif self.backend == "ollama":
            return self._call_ollama(system_prompt, user_prompt)
        elif self.backend == "openai":
            return self._call_openai(system_prompt, user_prompt)
        else:
            raise ValueError(
                f"Unknown LLM backend: {self.backend!r}. "
                "Choose 'groq', 'ollama', or 'openai'."
            )

    def is_available(self) -> tuple[bool, str]:
        """
        Check if the configured backend has the required API key / server.

        Returns
        -------
        (available: bool, message: str)
        """
        if self.backend == "groq":
            key = os.getenv("GROQ_API_KEY", "")
            if not key:
                return False, (
                    "GROQ_API_KEY not set. Get a free key at https://console.groq.com "
                    "and add it to your .env file."
                )
            return True, "Groq ready ✓"

        elif self.backend == "ollama":
            import urllib.request
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            try:
                urllib.request.urlopen(f"{base}/api/tags", timeout=3)
                return True, f"Ollama ready at {base} ✓"
            except Exception:
                return False, (
                    f"Ollama not reachable at {base}. "
                    "Is Ollama running? (https://ollama.com)"
                )

        elif self.backend == "openai":
            key = os.getenv("OPENAI_API_KEY", "")
            if not key:
                return False, "OPENAI_API_KEY not set in .env."
            return True, "OpenAI ready ✓"

        return False, f"Unknown backend: {self.backend!r}"

    # ── Backend implementations ─────────────────────────────────────────

    def _call_groq(self, system: str, user: str) -> str:
        try:
            from groq import Groq
        except ImportError:
            raise RuntimeError(
                "groq package not installed. Run: pip install groq"
            )

        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Add it to your .env file.\n"
                "Get a free key at: https://console.groq.com"
            )

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.7,
            max_tokens=2048,
        )
        result = response.choices[0].message.content.strip()
        logger.info(f"Groq response: {len(result)} chars")
        return result

    def _call_ollama(self, system: str, user: str) -> str:
        import json
        import urllib.request

        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "stream": False,
        }).encode()

        req = urllib.request.Request(
            f"{base}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        result = data["message"]["content"].strip()
        logger.info(f"Ollama response: {len(result)} chars")
        return result

    def _call_openai(self, system: str, user: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError(
                "openai package not installed. Run: pip install openai"
            )

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.7,
            max_tokens=2048,
        )
        result = response.choices[0].message.content.strip()
        logger.info(f"OpenAI response: {len(result)} chars")
        return result

    # ── Helpers ─────────────────────────────────────────────────────────

    def _build_system_prompt(
        self, mode: str, speaker1: str, speaker2: str
    ) -> str:
        """Return the system prompt, substituting speaker names for dialogue."""
        if mode == "podcast":
            return _PODCAST_SYSTEM
        elif mode == "narration":
            return _NARRATION_SYSTEM
        else:
            # Replace Alice/Bob with the user's chosen voice names (display names only)
            s1 = _display_name(speaker1)
            s2 = _display_name(speaker2)
            return (
                _DIALOGUE_SYSTEM
                .replace("Alice", s1)
                .replace("Bob", s2)
            )


# ────────────────────────────────────────────────────────────────────────
#  Helpers
# ────────────────────────────────────────────────────────────────────────

def _default_model(backend: str) -> str:
    return {
        "groq":   "llama-3.3-70b-versatile",
        "ollama": "llama3.2",
        "openai": "gpt-4o-mini",
    }.get(backend, "llama-3.3-70b-versatile")


def _display_name(voice_label: str) -> str:
    """
    Convert a voice dropdown label to a clean speaker name.
    e.g. 'Carter (US Male)' → 'Carter'
    """
    return voice_label.split("(")[0].strip() if "(" in voice_label else voice_label

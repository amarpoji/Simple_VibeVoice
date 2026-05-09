"""
utils/text_parser.py
─────────────────────
Helpers for processing raw user text before it's sent to the TTS engine.

Key capabilities
----------------
1. Parse dialogue-format text into (speaker, line) pairs so that
   the multi-speaker TTS can assign voices automatically.
2. Detect simple speaker tags like ``[Narrator]``, ``Alice:``, etc.
3. Strip markdown formatting and normalise whitespace.
4. Language detection (basic heuristic — used for Arabic/English routing).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from utils.logger import get_logger

logger = get_logger(__name__)

# ────────────────────────────────────────────────────────────────────────
#  Data structures
# ────────────────────────────────────────────────────────────────────────

@dataclass
class DialogueLine:
    """A single line of dialogue or narration."""
    speaker: str       # e.g. "Alice", "Narrator", "Speaker 1"
    text: str          # the actual words to speak

    def is_narration(self) -> bool:
        return self.speaker.lower() in {"narrator", "narration", ""}


# ────────────────────────────────────────────────────────────────────────
#  Core parser
# ────────────────────────────────────────────────────────────────────────

# Supported tag formats:
#   [Alice]: Hello!
#   Alice: Hello!
#   ALICE: Hello!
#   **Alice**: Hello!    (markdown bold)
_DIALOGUE_PATTERN = re.compile(
    r"^\s*(?:\[(?P<tag1>[^\]]+)\]|(?P<tag2>[A-Za-z][A-Za-z0-9 _\-]{0,30}))\s*:\s*(?P<text>.+)$",
    re.MULTILINE,
)


def parse_dialogue(raw_text: str) -> list[DialogueLine]:
    """
    Parse *raw_text* and return a list of :class:`DialogueLine` objects.

    If no speaker tags are found the entire text is returned as a single
    ``Narrator`` line.

    Parameters
    ----------
    raw_text : str
        Raw input from the user (may contain markdown, blank lines, etc.).

    Returns
    -------
    list[DialogueLine]
        Ordered list of dialogue lines with speaker assignments.
    """
    text = strip_markdown(raw_text)
    lines = text.splitlines()

    result: list[DialogueLine] = []
    found_any_tag = False

    for line in lines:
        line = line.strip()
        if not line:
            continue  # skip blank lines

        m = _DIALOGUE_PATTERN.match(line)
        if m:
            found_any_tag = True
            speaker = (m.group("tag1") or m.group("tag2")).strip().title()
            dialogue_text = m.group("text").strip()
            result.append(DialogueLine(speaker=speaker, text=dialogue_text))
        else:
            # Plain paragraph — treat as Narrator
            result.append(DialogueLine(speaker="Narrator", text=line))

    if not found_any_tag:
        # No tags at all → wrap everything as a single narration
        return [DialogueLine(speaker="Narrator", text=" ".join(
            l.text for l in result
        ))]

    logger.debug(f"Parsed {len(result)} dialogue lines")
    return result


def get_unique_speakers(lines: list[DialogueLine]) -> list[str]:
    """
    Return the ordered list of unique speaker names in *lines*.
    Narrator is always first if present.
    """
    seen: dict[str, None] = {}
    for dl in lines:
        seen.setdefault(dl.speaker, None)
    speakers = list(seen.keys())
    # Move "Narrator" to front if present
    if "Narrator" in speakers:
        speakers.insert(0, speakers.pop(speakers.index("Narrator")))
    return speakers


def assign_speaker_ids(
    lines: list[DialogueLine],
    available_voices: list[str],
) -> dict[str, str]:
    """
    Map each unique speaker name to one of the *available_voices*.

    If there are more speakers than voices, voices are reused in order.

    Parameters
    ----------
    lines : list[DialogueLine]
    available_voices : list[str]
        E.g. ["Carter", "Aria", "Ethan", "Sofia"].

    Returns
    -------
    dict[str, str]
        Mapping ``{speaker_name: voice_name}``.
    """
    speakers = get_unique_speakers(lines)
    mapping: dict[str, str] = {}
    for i, speaker in enumerate(speakers):
        mapping[speaker] = available_voices[i % len(available_voices)]
    logger.info(f"Speaker→Voice mapping: {mapping}")
    return mapping


# ────────────────────────────────────────────────────────────────────────
#  Text normalisation
# ────────────────────────────────────────────────────────────────────────

def strip_markdown(text: str) -> str:
    """
    Remove common markdown formatting from *text*.

    Handles: **bold**, *italic*, `code`, ## headings, [links](url),
    horizontal rules, blockquotes, and list prefixes.
    """
    # Remove headings (## Heading)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic markers
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    # Remove inline code
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove links — keep the link text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove blockquote markers
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    # Remove list markers
    text = re.sub(r"^[\-\*\+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\d+\.\s+", "", text, flags=re.MULTILINE)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(text: str) -> str:
    """
    Very simple heuristic language detector.

    Returns ``"ar"`` if the text contains a significant proportion of
    Arabic Unicode characters, otherwise ``"en"``.

    For production use consider replacing this with ``langdetect``:
        pip install langdetect
    """
    arabic_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    ratio = arabic_chars / max(len(text), 1)
    lang = "ar" if ratio > 0.15 else "en"
    logger.debug(f"Detected language: {lang!r} (arabic ratio={ratio:.2%})")
    return lang

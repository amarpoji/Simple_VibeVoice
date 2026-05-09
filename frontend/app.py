"""
frontend/app.py
───────────────
Gradio UI for VibeVoicer — AI Storytelling Assistant.

Layout (tabs)
─────────────
Tab 1 — Generate      Text input, settings panel, generate button, audio player
Tab 2 — History       Table of past generations with playback
Tab 3 — About         Project info & quick-start guide

All UI callbacks delegate to the backend TTSService — the frontend
never calls model code directly.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import gradio as gr
import numpy as np

from backend.script_transformer import ScriptTransformer
from backend.tts_service import GenerationRequest, TTSService
from utils.env import cfg, load_env
from utils.history import clear_history, load_history
from utils.logger import get_logger

load_env()
cfg.ensure_dirs()
logger = get_logger(__name__)

# ── Instantiate service and transformer ─────────────────────────────────
service = TTSService(
    model_type=cfg.VIBEVOICE_MODEL,
    device=cfg.DEVICE,
    output_dir=cfg.OUTPUT_DIR,
)
transformer = ScriptTransformer()

# ────────────────────────────────────────────────────────────────────────
#  Constants & theme
# ────────────────────────────────────────────────────────────────────────

_TITLE = "🎙️ VibeVoicer — AI Storytelling Assistant"
_DESCRIPTION = (
    "Convert text into expressive multi-speaker audio using Microsoft's "
    "open-source **VibeVoice** models. Paste a story, add dialogue tags, "
    "or upload a `.txt` / `.md` file."
)

_EXAMPLE_NARRATION = (
    "The old lighthouse keeper lit his lamp as the storm clouds gathered "
    "on the horizon. For forty years he had guided ships safely past the "
    "treacherous reef, and tonight would be no different. The wind howled "
    "through the iron stairs as he climbed, one hand gripping the cold railing."
)

_EXAMPLE_DIALOGUE = (
    "[Narrator]: The marketplace was alive with colour and noise.\n"
    "[Merchant]: Fresh dates! Best in all of Madinah!\n"
    "[Child]: Can I have some, please?\n"
    "[Merchant]: For you, little one, they are free.\n"
    "[Narrator]: The child smiled and ran back to her mother."
)

_EXAMPLE_SEERAH = (
    "[Narrator]: In the blessed city of Makkah, before the light of "
    "prophethood, the young Muhammad (peace be upon him) was known by all "
    "as Al-Amin — the Trustworthy.\n"
    "[Abu Bakr]: I have never met a man more honest in all my travels.\n"
    "[Narrator]: And so his reputation spread, reaching even those who had "
    "never spoken with him."
)

# ────────────────────────────────────────────────────────────────────────
#  Callback functions (called by Gradio event handlers)
# ────────────────────────────────────────────────────────────────────────

def load_uploaded_file(file_obj) -> str:
    """Read a .txt or .md file uploaded by the user and return its content."""
    if file_obj is None:
        return ""
    try:
        file_path = Path(file_obj.name)
        content = file_path.read_text(encoding="utf-8")
        logger.info(f"Loaded file: {file_path.name} ({len(content)} chars)")
        return content
    except Exception as e:
        logger.error(f"Could not read uploaded file: {e}")
        return f"[Error reading file: {e}]"


def run_generation(
    text: str,
    mode: str,
    model_type: str,
    speaker: str,
    temperature: float,
    speed: float,
    speaker_count: int,
    language: str,
    save_as_mp3: bool,
    speaker2: str = "Aria (US Female)",
) -> tuple[tuple[int, np.ndarray] | None, str, str]:
    """
    Main generate callback.

    Returns
    -------
    (audio_tuple, status_message, output_path_str)
    """
    if not text or not text.strip():
        return None, "⚠️ Please enter some text first.", ""

    try:
        req = GenerationRequest(
            text=text.strip(),
            mode=mode.lower(),
            model_type=model_type.lower(),
            speaker=speaker,
            speaker2=speaker2,
            temperature=temperature,
            speed=speed,
            speaker_count=int(speaker_count),
            language=language.lower(),
            save_as_mp3=save_as_mp3,
            output_prefix=mode.lower(),
        )

        # If the user switched model, propagate to the service
        if service._model_type != req.model_type:
            service.switch_model(req.model_type, cfg.DEVICE)

        result = service.generate(req)

        status = (
            f"✅ Generated **{result.duration_seconds:.1f}s** of audio "
            f"({result.num_segments} segment(s)) | "
            f"Speakers: {', '.join(result.speakers_used)}"
        )
        logger.info(f"Generation complete → {result.audio_path}")
        return (
            (result.sample_rate, result.audio_array),
            status,
            str(result.audio_path),
        )

    except ValueError as e:
        msg = f"❌ Validation error: {e}"
        logger.warning(msg)
        return None, msg, ""

    except Exception as e:
        msg = f"❌ Error: {e}"
        logger.error(f"Generation error:\n{traceback.format_exc()}")
        return None, msg, ""


def refresh_history() -> list[list[str]]:
    """Return the history table data for the History tab."""
    records = load_history(limit=30)
    rows: list[list[str]] = []
    for r in records:
        audio_file = Path(r.get("audio_path", ""))
        rows.append([
            r.get("timestamp", ""),
            r.get("model", ""),
            ", ".join(r.get("speakers", [])),
            r.get("text_snippet", "")[:80] + "…",
            audio_file.name if audio_file.exists() else "❌ deleted",
        ])
    return rows


def do_clear_history() -> tuple[list, str]:
    count = clear_history()
    return [], f"🗑️ Cleared {count} record(s)"


def transform_script(
    text: str,
    mode: str,
    speaker1: str,
    speaker2: str,
) -> tuple[str, str]:
    """
    Call the LLM transformer and return (script_text, status_message).
    The script is placed in the editable preview box so users can tweak it.
    """
    if not text or not text.strip():
        return "", "⚠️ Please enter some text first."

    mode_key = mode.lower()  # "narration", "dialogue", "podcast"
    if mode_key == "narration":
        return text, "ℹ️ Narration mode — AI transform not needed. Using original text."

    available, msg = transformer.is_available()
    if not available:
        return "", f"❌ LLM not configured: {msg}"

    try:
        script = transformer.transform(
            text=text,
            mode=mode_key,
            speaker1=speaker1,
            speaker2=speaker2,
        )
        line_count = len([l for l in script.splitlines() if l.strip()])
        return script, f"✅ Script generated — {line_count} lines. Edit below if needed, then click Generate Audio."
    except Exception as e:
        logger.error(f"Transform error: {traceback.format_exc()}")
        return "", f"❌ Transform failed: {e}"


def get_example_text(example_name: str) -> str:
    mapping = {
        "📖 Narration": _EXAMPLE_NARRATION,
        "💬 Dialogue": _EXAMPLE_DIALOGUE,
        "🕌 Seerah Story": _EXAMPLE_SEERAH,
    }
    return mapping.get(example_name, "")


# ────────────────────────────────────────────────────────────────────────
#  UI construction
# ────────────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Assemble and return the Gradio Blocks UI."""

    # Pick a default speaker list from the loaded model
    default_speakers = service.available_speakers

    with gr.Blocks(title="VibeVoicer") as demo:

        # ── Header ──────────────────────────────────────────────────────
        gr.Markdown(f"# {_TITLE}")
        gr.Markdown(_DESCRIPTION)

        with gr.Tabs():

            # ══════════════════════════════════════════════════════════
            #  Tab 1: Generate
            # ══════════════════════════════════════════════════════════
            with gr.Tab("🎙️ Generate"):

                with gr.Row():

                    # ── Left column: text input ──────────────────────
                    with gr.Column(scale=3):
                        gr.Markdown("### 📝 Step 1 — Input Text")

                        # Quick-load examples
                        with gr.Row():
                            example_dropdown = gr.Dropdown(
                                choices=["📖 Narration", "💬 Dialogue", "🕌 Seerah Story"],
                                label="Load example",
                                value=None,
                                interactive=True,
                                scale=2,
                            )
                            load_example_btn = gr.Button(
                                "Load ↗", variant="secondary", scale=1
                            )

                        text_input = gr.Textbox(
                            label="Raw Text (paste anything here)",
                            placeholder=(
                                "Paste any text — article, story, notes, essay…\n\n"
                                "Then pick a mode on the right and click ✨ Transform with AI\n"
                                "to turn it into a voiced dialogue or podcast script!"
                            ),
                            lines=12,
                            max_lines=40,
                        )

                        # File upload
                        file_upload = gr.File(
                            label="📂 Upload .txt / .md file",
                            file_types=[".txt", ".md"],
                            type="filepath",
                        )

                        # ── AI Transform panel ───────────────────────
                        gr.Markdown("### ✨ Step 2 — AI Script Transform")
                        gr.Markdown(
                            "*For Dialogue/Podcast mode: click the button below to let the AI "
                            "rewrite your text into a multi-speaker script. "
                            "You can edit the result before generating audio.*"
                        )

                        transform_btn = gr.Button(
                            "✨ Transform with AI",
                            variant="secondary",
                            size="lg",
                        )
                        transform_status = gr.Markdown("")

                        script_preview = gr.Textbox(
                            label="📋 Script Preview (editable — this is what gets voiced)",
                            placeholder=(
                                "The AI-generated script will appear here.\n"
                                "You can edit it before clicking Generate Audio.\n\n"
                                "For Narration mode, leave this empty and use the text above."
                            ),
                            lines=14,
                            max_lines=50,
                            visible=True,
                        )

                        gr.Markdown("### 🎙️ Step 3 — Generate Audio")
                        generate_btn = gr.Button(
                            "🎙️ Generate Audio",
                            variant="primary",
                            size="lg",
                        )

                    # ── Right column: settings ───────────────────────
                    with gr.Column(scale=2):
                        gr.Markdown("### ⚙️ Settings")

                        mode_radio = gr.Radio(
                            choices=["Narration", "Dialogue", "Podcast"],
                            value="Narration",
                            label="Generation Mode",
                            info=(
                                "Narration = 1 voice | "
                                "Dialogue/Podcast = AI rewrites text into multi-speaker script"
                            ),
                        )

                        model_radio = gr.Radio(
                            choices=["edge-tts"],
                            value="edge-tts",
                            label="TTS Engine",
                            info="Microsoft Edge TTS — free, 400+ voices, internet required",
                            interactive=False,
                        )

                        speaker_dropdown = gr.Dropdown(
                            choices=default_speakers,
                            value=default_speakers[0] if default_speakers else "Carter (US Male)",
                            label="🎤 Voice 1 (Narrator / Speaker 1)",
                            info="Primary voice — used for narration or first dialogue speaker",
                        )

                        speaker2_dropdown = gr.Dropdown(
                            choices=default_speakers,
                            value=default_speakers[3] if len(default_speakers) > 3 else default_speakers[-1],
                            label="🎤 Voice 2 (Speaker 2)",
                            info="Second voice — used in Dialogue and Podcast modes",
                        )

                        language_radio = gr.Radio(
                            choices=["en", "ar"],
                            value="en",
                            label="Language",
                            info="Arabic support is experimental",
                        )

                        speed_slider = gr.Slider(
                            minimum=0.5,
                            maximum=2.0,
                            value=1.0,
                            step=0.05,
                            label="Speed",
                            info="1.0 = normal speed",
                        )

                        mp3_checkbox = gr.Checkbox(
                            value=True,
                            label="Export as MP3",
                            info="Requires ffmpeg on PATH. Falls back to WAV.",
                        )

                        gr.Markdown("---")
                        gr.Markdown(
                            "**🤖 AI Transform requires a free Groq API key.**\n\n"
                            "Get one at [console.groq.com](https://console.groq.com) "
                            "and add it to your `.env` file as `GROQ_API_KEY=gsk_...`"
                        )

                # ── Output area ──────────────────────────────────────
                gr.Markdown("### 🔊 Output")

                status_text = gr.Markdown("*Ready. Click 'Generate Audio' to begin.*")

                audio_player = gr.Audio(
                    label="Generated Audio",
                    type="numpy",
                    interactive=False,
                )

                output_path_box = gr.Textbox(
                    label="Saved File Path",
                    interactive=False,
                )

                # ── Download button ──────────────────────────────────
                download_btn = gr.DownloadButton(
                    label="⬇️ Download Audio",
                    visible=False,
                )

                # ── Event: file upload ───────────────────────────────
                file_upload.change(
                    fn=load_uploaded_file,
                    inputs=[file_upload],
                    outputs=[text_input],
                )

                # ── Event: example loader ────────────────────────────
                load_example_btn.click(
                    fn=get_example_text,
                    inputs=[example_dropdown],
                    outputs=[text_input],
                )

                # ── Event: AI transform ──────────────────────────────
                transform_btn.click(
                    fn=transform_script,
                    inputs=[text_input, mode_radio, speaker_dropdown, speaker2_dropdown],
                    outputs=[script_preview, transform_status],
                )

                # ── Event: generate audio ────────────────────────────
                def on_generate(
                    raw_text, script_text, mode, model_type, speaker, speaker2,
                    speed, language, save_as_mp3,
                ):
                    # Use script_preview if filled, otherwise fall back to raw_text
                    text_to_use = script_text.strip() if script_text and script_text.strip() else raw_text
                    audio_tuple, status, out_path = run_generation(
                        text_to_use, mode, model_type, speaker,
                        0.8, speed, 2, language, save_as_mp3,
                        speaker2=speaker2,
                    )
                    if out_path:
                        dl_btn_update = gr.DownloadButton(value=out_path, visible=True)
                    else:
                        dl_btn_update = gr.DownloadButton(visible=False)
                    return audio_tuple, status, out_path, dl_btn_update

                generate_btn.click(
                    fn=on_generate,
                    inputs=[
                        text_input, script_preview, mode_radio, model_radio,
                        speaker_dropdown, speaker2_dropdown,
                        speed_slider, language_radio, mp3_checkbox,
                    ],
                    outputs=[audio_player, status_text, output_path_box, download_btn],
                )

            # ══════════════════════════════════════════════════════════
            #  Tab 2: History
            # ══════════════════════════════════════════════════════════
            with gr.Tab("📜 History"):
                gr.Markdown(
                    "### Generation History\n"
                    "All generated audio files are saved in the `outputs/` folder."
                )

                with gr.Row():
                    refresh_btn = gr.Button("🔄 Refresh", variant="secondary")
                    clear_btn   = gr.Button("🗑️ Clear All", variant="stop")

                history_status = gr.Markdown("")

                history_table = gr.Dataframe(
                    headers=["Timestamp", "Model", "Speakers", "Text Preview", "File"],
                    datatype=["str", "str", "str", "str", "str"],
                    value=refresh_history(),
                    interactive=False,
                    wrap=True,
                )

                refresh_btn.click(
                    fn=refresh_history,
                    outputs=[history_table],
                )
                clear_btn.click(
                    fn=do_clear_history,
                    outputs=[history_table, history_status],
                )

            # ══════════════════════════════════════════════════════════
            #  Tab 3: About
            # ══════════════════════════════════════════════════════════
            with gr.Tab("ℹ️ About"):
                gr.Markdown(_ABOUT_MD)

    return demo, {
        "theme": gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="indigo",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
        ),
        "css": _CUSTOM_CSS,
    }


# ────────────────────────────────────────────────────────────────────────
#  Custom CSS
# ────────────────────────────────────────────────────────────────────────

_CUSTOM_CSS = """
/* Make the Generate button stand out */
#component-generate-btn {
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    border: none;
    color: white;
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
#component-generate-btn:hover {
    filter: brightness(1.1);
}

/* Subtle card style for columns */
.block.svelte-1gfkn6j {
    border-radius: 12px;
}
"""

# ────────────────────────────────────────────────────────────────────────
#  About page content
# ────────────────────────────────────────────────────────────────────────

_ABOUT_MD = """
## 🎙️ VibeVoicer — AI Storytelling Assistant

VibeVoicer is a voice-based storytelling application built on top of Microsoft's
open-source **VibeVoice** family of models.

---

### Models

| Model | Size | Speakers | Best for |
|-------|------|----------|----------|
| VibeVoice-Realtime-0.5B | 0.5B | 1 | Fast narration, demos |
| VibeVoice-1.5B | 1.5B | Up to 4 | Podcasts, dialogues, long-form |

---

### Dialogue Tag Format

Use these tags in your text to assign voices automatically:

```
[Narrator]: Once upon a time…
[Alice]: Are you sure about that?
[Bob]: Absolutely!
```

Or the shorter `Speaker:` format:

```
Narrator: The storm was approaching fast.
Captain: All hands on deck!
```

---

### Modes

| Mode | Description |
|------|-------------|
| **Narration** | Single-speaker, good for books, stories |
| **Dialogue** | Multi-speaker, parses `[Speaker]:` tags |
| **Podcast** | Two hosts — alias for Dialogue with 2 speakers |

---

### Links

- 📦 [microsoft/VibeVoice on GitHub](https://github.com/microsoft/VibeVoice)
- 🤗 [VibeVoice-Realtime-0.5B on HuggingFace](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B)
- 🤗 [VibeVoice-1.5B on HuggingFace](https://huggingface.co/microsoft/VibeVoice-1.5B)
- 📄 [Technical Report](https://arxiv.org/pdf/2508.19205)

---

### ⚠️ Responsible Use

VibeVoice is intended for **research and educational purposes only**.
Do not use to impersonate real people.  Always disclose AI-generated audio.
"""

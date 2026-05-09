# 🎙️ VibeVoicer — AI Storytelling Assistant

> Transform any text into expressive multi-speaker audio using **Microsoft Edge TTS** voices, powered by a **Groq LLM** script writer that automatically converts plain text into dialogue or podcast scripts.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Edge TTS](https://img.shields.io/badge/TTS-Microsoft_Edge-blueviolet)](https://github.com/rany2/edge-tts)
[![Groq](https://img.shields.io/badge/LLM-Groq_(free)-orange)](https://console.groq.com)
[![Gradio](https://img.shields.io/badge/UI-Gradio_6-green)](https://gradio.app)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 🎙️ **Real Voice Generation** | Microsoft Edge TTS — 13 Neural voices (US, UK, Australian English) |
| 🤖 **AI Script Writer** | Groq LLM (Llama 3.3 70B) rewrites plain text into dialogue/podcast scripts |
| 👥 **True Multi-Speaker** | Two independently chosen voices speak as different characters |
| 📖 **Three Modes** | Narration (1 voice), Dialogue (2 voices), Podcast (2 hosts) |
| ✏️ **Editable Scripts** | Review and edit the AI-generated script before voicing |
| 💾 **Audio Export** | Download generated audio as WAV (MP3 with ffmpeg installed) |
| 📜 **Generation History** | Browse and replay all past generations |
| 🌐 **Arabic + English** | Basic Arabic support (experimental) |

---

## 🗂️ Project Structure

```
vibevoicer/
│
├── main.py                    # Entry point — run this
├── requirements.txt           # Python dependencies
├── .env.example               # Copy to .env and fill values
├── Dockerfile                 # Docker image
├── docker-compose.yml         # Docker Compose
├── setup.py                   # Optional editable install
│
├── frontend/
│   ├── __init__.py
│   └── app.py                 # Gradio UI (Generate / History / About tabs)
│
├── backend/
│   ├── __init__.py
│   ├── tts_service.py         # Orchestrates TTS calls, audio saving, history
│   └── script_transformer.py  # LLM-powered text → dialogue script converter
│
├── models/
│   ├── __init__.py
│   └── model_loader.py        # Edge TTS backend wrapper
│
├── utils/
│   ├── __init__.py
│   ├── logger.py              # Loguru-based centralised logging
│   ├── env.py                 # Typed config from .env
│   ├── audio.py               # WAV/MP3 helpers, chunking, merging
│   ├── text_parser.py         # Dialogue tag parsing, language detection
│   └── history.py             # JSON-lines history store
│
├── scripts/
│   └── install.py             # One-shot setup script
│
└── outputs/                   # Generated audio files (auto-created)
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/vibevoicer.git
cd vibevoicer
```

### 2. Create a virtual environment & install dependencies

```powershell
# Windows
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

```bash
# macOS / Linux
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure your `.env` file

```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux
```

Then edit `.env` and fill in the required values:

```ini
# Required for AI script transformation (free):
GROQ_API_KEY=gsk_your_key_here

# Optional — only needed for private HuggingFace models:
HUGGINGFACE_TOKEN=hf_your_token_here

# App settings (defaults are fine):
DEVICE=auto
APP_PORT=7860
```

> **Get a free Groq API key** at [console.groq.com](https://console.groq.com) → Sign up → API Keys → Create.  
> Groq keys start with `gsk_`. The free tier allows ~14,400 requests/day.

### 4. Launch the app

```powershell
python main.py
```

Open **http://localhost:7860** in your browser.

---

## 🎛️ How to Use

### Step-by-step workflow

```
📝 Step 1 — Paste any raw text into the input box
              (article, essay, story, notes — anything)
     ↓
⚙️  Select your Mode (right panel):
    • Narration  → single voice reads your text as-is
    • Dialogue   → AI rewrites text as a 2-person conversation
    • Podcast    → AI rewrites text as a podcast with 2 hosts
     ↓
🎤  Pick Voice 1 and Voice 2 from the dropdowns
     ↓
✨ Step 2 — Click "Transform with AI"
    The LLM rewrites your text into a tagged script like:
    [Carter]: Once upon a time…
    [Aria]: What happened next?
     ↓
📋  Review the script preview — you can edit it!
     ↓
🎙️ Step 3 — Click "Generate Audio"
    Edge TTS voices each speaker with a different Neural voice
     ↓
⬇️  Listen in the browser or download the audio file
```

### Narration Mode (no LLM needed)

Just paste text and click **Generate Audio** directly — no transform step required.

```
The old lighthouse keeper lit his lamp as the storm clouds gathered.
For forty years he had guided ships safely past the treacherous reef.
```

### Dialogue / Podcast Mode (AI required)

Paste any plain text → click **✨ Transform with AI** → the LLM generates a script like:

```
[Alice]: Did you know the lighthouse keeper had been there for 40 years?
[Bob]: That's incredible. What kept him going all that time?
[Alice]: Dedication, I think — and the knowledge that lives depended on him.
```

You can also write your own tagged script manually and skip the Transform step.

---

## 🎤 Available Voices

| Voice | Accent | Gender |
|-------|--------|--------|
| Carter (US Male) | 🇺🇸 American | Male |
| Aria (US Female) | 🇺🇸 American | Female |
| Guy (US Male) | 🇺🇸 American | Male |
| Jenny (US Female) | 🇺🇸 American | Female |
| Davis (US Male) | 🇺🇸 American | Male |
| Emma (US Female) | 🇺🇸 American | Female |
| Brian (US Male) | 🇺🇸 American | Male |
| Abbi (UK Female) | 🇬🇧 British | Female |
| Ryan (UK Male) | 🇬🇧 British | Male |
| Sonia (UK Female) | 🇬🇧 British | Female |
| Thomas (UK Male) | 🇬🇧 British | Male |
| Natasha (AU Female) | 🇦🇺 Australian | Female |
| William (AU Male) | 🇦🇺 Australian | Male |

> Edge TTS uses Microsoft's cloud infrastructure (same engine as Windows Narrator and Edge browser Read Aloud). An internet connection is required. No API key needed for TTS.

---

## ⚙️ Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required for AI transform)* | Free key from [console.groq.com](https://console.groq.com) |
| `LLM_BACKEND` | `groq` | `groq` \| `ollama` \| `openai` |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Model name for chosen backend |
| `HUGGINGFACE_TOKEN` | *(empty)* | Only needed for private HF models |
| `DEVICE` | `auto` | `auto` \| `cuda` \| `cpu` |
| `OUTPUT_DIR` | `outputs` | Directory for saved audio files |
| `APP_HOST` | `0.0.0.0` | Gradio server bind address |
| `APP_PORT` | `7860` | Gradio server port |
| `APP_SHARE` | `false` | Set `true` for a public Gradio link |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🤖 LLM Backends

### Groq (Recommended — Free & Fast)
```ini
LLM_BACKEND=groq
GROQ_API_KEY=gsk_your_key_here
LLM_MODEL=llama-3.3-70b-versatile
```
Get a free key at [console.groq.com](https://console.groq.com). Response time: ~1 second.

### Ollama (Local — No API Key)
```ini
LLM_BACKEND=ollama
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=llama3.2
```
Requires [Ollama](https://ollama.com) installed and running locally.

### OpenAI
```ini
LLM_BACKEND=openai
OPENAI_API_KEY=sk_your_key_here
LLM_MODEL=gpt-4o-mini
```

---

## 🔧 CLI Options

```bash
python main.py --help

Options:
  --host HOST      Bind address (default: 0.0.0.0)
  --port PORT      Port to listen on (default: 7860)
  --share          Create a public Gradio share link
  --model MODEL    realtime | multispeaker (mapped to Edge TTS backend)
  --device DEVICE  auto | cuda | cpu (default: auto)
```

---

## 🐳 Docker

```bash
# Build and run
docker compose up --build
```

The app will be available at **http://localhost:7860**.

---

## 📝 Manual Dialogue Tag Format

If you prefer to write scripts manually (skipping the AI transform), use these formats:

```
[Narrator]: Once upon a time in a land far away…
[Alice]: Do you think the dragon is still there?
[Bob]: I certainly hope not.
```

```
Narrator: The marketplace was alive with colour.
Merchant: Fresh dates! Best in all of Madinah!
```

Speaker names are case-insensitive. Speakers are mapped to Voice 1 and Voice 2 in order of first appearance.

---

## 🕌 Seerah / Islamic Storytelling

For structured Islamic narration, use character tags and Dialogue mode:

```
[Narrator]: In the blessed city of Makkah, before the light of prophethood…
[Abu Bakr]: I have never met a man more honest in all my travels.
[Narrator]: And so his reputation spread, reaching even those who had never spoken with him.
```

---

## 🗺️ Roadmap

- [ ] Real-time streaming audio output
- [ ] Background music / ambient audio mixing
- [ ] Voice cloning from uploaded audio sample
- [ ] REST API mode (FastAPI backend)
- [ ] Batch processing of `.txt` files
- [ ] More language support (Arabic Neural voices)
- [ ] Auto-detect language and switch voice accordingly

---

## ⚠️ Responsible Use

This project uses Microsoft Edge TTS voices for speech synthesis.

- Do **not** use to impersonate real people
- Always disclose that content was **AI-generated**
- Do **not** use for commercial applications without review
- See [Microsoft's responsible AI guidelines](https://github.com/microsoft/VibeVoice#-risks-and-limitations)

---

## 📚 References

- [edge-tts Python package](https://github.com/rany2/edge-tts)
- [Groq Cloud](https://console.groq.com)
- [microsoft/VibeVoice on GitHub](https://github.com/microsoft/VibeVoice)
- [Gradio Documentation](https://www.gradio.app/docs)

---

## 📄 License

This project is licensed under the **MIT License**.  
Microsoft Edge TTS is a free service provided by Microsoft.

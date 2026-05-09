FROM python:3.11-slim

# ── System dependencies ──────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ──────────────────────────────────────────────────
# Copy only requirements first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Install VibeVoice ────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    "vibevoice[streamingtts] @ git+https://github.com/microsoft/VibeVoice.git"

# ── Copy project source ──────────────────────────────────────────────────
COPY . .

# ── Create output directory ──────────────────────────────────────────────
RUN mkdir -p outputs

# ── Expose Gradio port ───────────────────────────────────────────────────
EXPOSE 7860

# ── Default environment ──────────────────────────────────────────────────
ENV VIBEVOICE_MODEL=realtime \
    DEVICE=auto \
    OUTPUT_DIR=outputs \
    APP_HOST=0.0.0.0 \
    APP_PORT=7860 \
    APP_SHARE=false \
    LOG_LEVEL=INFO

# ── Launch ───────────────────────────────────────────────────────────────
CMD ["python", "main.py"]

"""
models/__init__.py
──────────────────
Model package — exposes a single ``load_tts_model`` factory so the rest
of the app doesn't need to know which model class is being used.
"""
from models.model_loader import load_tts_model, BaseTTSModel

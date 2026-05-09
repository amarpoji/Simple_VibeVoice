"""
main.py
────────
Application entry point.

Run with:
    python main.py

Or with custom host / port:
    python main.py --host 0.0.0.0 --port 7860 --share
"""

from __future__ import annotations

import argparse
import sys

from utils.env import cfg, load_env
from utils.logger import get_logger

# Load .env before anything else
load_env()

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VibeVoicer — AI Storytelling Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", default=cfg.APP_HOST,
        help="Bind address (default: %(default)s)"
    )
    parser.add_argument(
        "--port", type=int, default=cfg.APP_PORT,
        help="Port to listen on (default: %(default)s)"
    )
    parser.add_argument(
        "--share", action="store_true", default=cfg.APP_SHARE,
        help="Create a public Gradio share link"
    )
    parser.add_argument(
        "--model", default=cfg.VIBEVOICE_MODEL,
        choices=["realtime", "multispeaker"],
        help="Which VibeVoice model to use (default: %(default)s)"
    )
    parser.add_argument(
        "--device", default=cfg.DEVICE,
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: %(default)s)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Override cfg with CLI args so that frontend/app.py picks them up
    cfg.APP_HOST = args.host
    cfg.APP_PORT = args.port
    cfg.APP_SHARE = args.share
    cfg.VIBEVOICE_MODEL = args.model
    cfg.DEVICE = args.device
    cfg.ensure_dirs()

    logger.info("=" * 60)
    logger.info("VibeVoicer — AI Storytelling Assistant")
    logger.info(f"  Model  : {cfg.VIBEVOICE_MODEL}")
    logger.info(f"  Device : {cfg.DEVICE}")
    logger.info(f"  Output : {cfg.OUTPUT_DIR}")
    logger.info(f"  UI     : http://{cfg.APP_HOST}:{cfg.APP_PORT}")
    logger.info("=" * 60)

    # Import UI (builds the Gradio Blocks lazily)
    from frontend.app import build_ui

    demo, launch_kwargs = build_ui()

    demo.launch(
        server_name=cfg.APP_HOST,
        server_port=cfg.APP_PORT,
        share=cfg.APP_SHARE,
        show_error=True,
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()

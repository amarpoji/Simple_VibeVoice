#!/usr/bin/env python3
"""
scripts/install.py
───────────────────
One-shot setup script for VibeVoicer.

What it does
------------
1. Checks Python version (≥ 3.10 required)
2. Creates a virtual environment (.venv) if one doesn't exist
3. Installs dependencies from requirements.txt
4. Installs VibeVoice from GitHub (streaming TTS variant)
5. Copies .env.example → .env if .env doesn't exist
6. Creates the outputs/ directory

Run it with:
    python scripts/install.py

To force GPU PyTorch:
    python scripts/install.py --cuda 12.4
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], **kwargs) -> int:
    """Print and run a shell command. Return exit code."""
    print(f"\n▶ {' '.join(cmd)}")
    return subprocess.call(cmd, **kwargs)


def check_python() -> None:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        print(f"❌ Python 3.10+ required, you have {major}.{minor}")
        sys.exit(1)
    print(f"✅ Python {major}.{minor}")


def create_venv() -> Path:
    venv_dir = ROOT / ".venv"
    if venv_dir.exists():
        print(f"✅ Virtual environment already exists: {venv_dir}")
    else:
        print("Creating virtual environment …")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
        print(f"✅ Created: {venv_dir}")
    return venv_dir


def get_pip(venv: Path) -> Path:
    if platform.system() == "Windows":
        return venv / "Scripts" / "pip.exe"
    return venv / "bin" / "pip"


def install_requirements(pip: Path) -> None:
    req_file = ROOT / "requirements.txt"
    run([str(pip), "install", "--upgrade", "pip"])
    run([str(pip), "install", "-r", str(req_file)])


def install_vibevoice(pip: Path) -> None:
    print("\nInstalling VibeVoice (streaming TTS) from GitHub …")
    run([
        str(pip), "install",
        "vibevoice[streamingtts] @ git+https://github.com/microsoft/VibeVoice.git",
    ])


def install_torch_cuda(pip: Path, cuda_version: str) -> None:
    """Install the CUDA-enabled PyTorch build."""
    # Example: cuda_version="12.4" → index-url for cu124
    cu_tag = "cu" + cuda_version.replace(".", "")
    index_url = f"https://download.pytorch.org/whl/{cu_tag}"
    print(f"\nInstalling PyTorch with CUDA {cuda_version} …")
    run([
        str(pip), "install",
        "torch", "torchvision", "torchaudio",
        "--index-url", index_url,
    ])


def setup_env() -> None:
    env_example = ROOT / ".env.example"
    env_file = ROOT / ".env"
    if env_file.exists():
        print(f"✅ .env already exists — skipping copy")
    else:
        import shutil
        shutil.copy(env_example, env_file)
        print(f"✅ Created .env from .env.example — please review and edit it!")


def main() -> None:
    parser = argparse.ArgumentParser(description="VibeVoicer install script")
    parser.add_argument(
        "--cuda", metavar="VERSION",
        help="CUDA version for GPU PyTorch (e.g. 12.4, 11.8)"
    )
    args = parser.parse_args()

    print("=" * 55)
    print("   VibeVoicer — Installation Script")
    print("=" * 55)

    check_python()
    venv = create_venv()
    pip = get_pip(venv)

    if args.cuda:
        install_torch_cuda(pip, args.cuda)

    install_requirements(pip)
    install_vibevoice(pip)
    setup_env()

    # Create outputs directory
    (ROOT / "outputs").mkdir(exist_ok=True)
    print("\n✅ outputs/ directory ready")

    print("\n" + "=" * 55)
    print("✅ Installation complete!")
    print()
    print("Next steps:")
    if platform.system() == "Windows":
        activate = ".venv\\Scripts\\activate"
    else:
        activate = "source .venv/bin/activate"
    print(f"  1. Activate venv : {activate}")
    print("  2. Edit .env     : set HUGGINGFACE_TOKEN if needed")
    print("  3. Run app       : python main.py")
    print("=" * 55)


if __name__ == "__main__":
    main()

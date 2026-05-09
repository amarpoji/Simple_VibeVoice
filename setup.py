"""
setup.py  (optional — alternative to pip install -e .)

This file exists so users who prefer the classic setup.py workflow
can install the project in development mode with:

    python setup.py develop

Prefer using pip with pyproject.toml or requirements.txt instead.
"""

from setuptools import setup, find_packages

setup(
    name="vibevoicer",
    version="0.1.0",
    description="AI Voice Storytelling Assistant powered by Microsoft VibeVoice",
    packages=find_packages(exclude=["tests*", "outputs*"]),
    python_requires=">=3.10",
    install_requires=[
        "gradio>=4.44.0",
        "transformers>=4.46.0",
        "huggingface_hub>=0.23.0",
        "accelerate>=0.33.0",
        "safetensors>=0.4.3",
        "soundfile>=0.12.1",
        "pydub>=0.25.1",
        "numpy>=1.24.0",
        "torch>=2.1.0",
        "python-dotenv>=1.0.0",
        "loguru>=0.7.2",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "vibevoicer=main:main",
        ],
    },
)

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import torch

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "experiments" / "assets"
SCENES_DIR = ASSETS_DIR / "scenes"


@dataclass
class PipelineConfig:
    """Configuration for the Guofeng Scroll 3D preprocessing pipeline."""

    # Inpainting
    use_lama: bool = True

    # Guofeng depth post-processing
    normal_strength: float = 4.6

    # Runtime
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    fp16: bool = True
    models_dir: Path = MODELS_DIR
    da3_model: str = field(default_factory=lambda: os.environ.get("DA3_MODEL", "da3-small"))
    marigold_steps: int = field(default_factory=lambda: int(os.environ.get("MARIGOLD_STEPS", "3")))
    marigold_ensemble: int = field(default_factory=lambda: int(os.environ.get("MARIGOLD_ENSEMBLE", "2")))
    marigold_resolution: int = field(default_factory=lambda: int(os.environ.get("MARIGOLD_RESOLUTION", "768")))
    marigold_attention_slicing: bool = field(
        default_factory=lambda: os.environ.get("MARIGOLD_ATTENTION_SLICING", "0") == "1"
    )
    marigold_channels_last: bool = field(
        default_factory=lambda: os.environ.get("MARIGOLD_CHANNELS_LAST", "1") == "1"
    )
    marigold_batch_decode: bool = field(
        default_factory=lambda: os.environ.get("MARIGOLD_BATCH_DECODE", "1") == "1"
    )
    sdxl_offload_mode: str = field(default_factory=lambda: os.environ.get("SDXL_OFFLOAD_MODE", "disk").lower())
    sdxl_offload_dir: str = field(default_factory=lambda: os.environ.get("SDXL_OFFLOAD_DIR", ""))

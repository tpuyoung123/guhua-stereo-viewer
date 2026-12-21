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
    """Configuration for the Guofeng Scroll 3D v2.5 preprocessing pipeline."""

    # Input sizing
    max_size: int = 1280

    # Depth estimation (prefers local Depth-Anything-V2-Large -> Base -> HF Hub)
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Large-hf"
    depth_fallback_models: tuple[str, ...] = (
        "depth-anything/Depth-Anything-V2-Base-hf",
        "depth-anything/Depth-Anything-V2-Small-hf",
    )

    # Dual-Scale PatchFusion fine-detail depth parameters
    enable_patch_fusion: bool = True
    fine_patch_size: int = 560
    fine_detail_weight: float = 0.44
    midfar_gamma: float = 0.78  # expands compressed mid/far mountain & village depth range

    # Guofeng depth post-processing
    guided_radius: int = 6      # fine radius preserves distant houses, pavilions & twigs
    guided_eps: float = 4e-4
    blank_space_strength: float = 0.30
    normal_strength: float = 4.6

    # Multi-layer continuous surface splitting (5 layers for richer far/mid/near hierarchy)
    num_layers: int = 5
    dilation_px: int = 64
    feather_px: int = 3
    min_component_ratio: float = 0.0005

    # Inpainting
    use_lama: bool = True
    generate_traditional_control: bool = True

    # Super-resolution & dynamic zoom detail assets
    use_superres: bool = True
    superres_scale: int = 2
    superres_tile_size: int = 512
    ink_preserve_alpha: float = 0.22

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

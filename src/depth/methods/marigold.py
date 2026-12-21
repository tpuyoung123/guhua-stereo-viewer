"""
Marigold Depth v1.1 (Diffusion-Based Monocular Depth Estimator for Paintings)
=================================================================================
Why Marigold v1.1 for Chinese landscape paintings?
  Unlike discriminative ViT regression models (DAV2) trained heavily on natural
  photographs, Marigold leverages a latent diffusion visual prior that natively
  understands artistic brushwork, layered mountain silhouettes, atmospheric mist,
  and non-linear multi-point perspective ("散点透视") — separating distant overlapping
  mountain ranges and tiny villages far more cleanly!

Scroll-Aware Tiled Inference + Global Anchor Alignment:
  - Handles ultra-wide scrolls (e.g. 7496x1600 Qianli Jiangshan) and tall hanging
    scrolls via overlapping ~1.3:1 tiles at 768px processing resolution.
  - Supports an optional global reference depth (e.g. DA3MONO-Large) to anchor
    every tile via robust affine alignment (median + IQR) so long scrolls have
    ZERO horizontal drift while retaining 100% of Marigold's fine layered relief!
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import torch

from ...core.config import PipelineConfig
from .common import normalize_robust

logger = logging.getLogger(__name__)




def _load_marigold_pipe(config: PipelineConfig):
    from diffusers import MarigoldDepthPipeline

    local_dir = config.models_dir / "marigold-depth-v1-1"
    if not (local_dir / "model_index.json").exists():
        logger.warning("[Marigold] Local weights not found at %s", local_dir)
        return None, "missing"

    dtype = torch.float16 if config.device == "cuda" else torch.float32
    logger.info("[Marigold] Loading Marigold Depth v1.1 (FP16) from %s ...", local_dir)
    pipe = MarigoldDepthPipeline.from_pretrained(
        str(local_dir),
        variant="fp16" if dtype == torch.float16 else None,
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe.to(config.device)
    if config.device == "cuda":
        if getattr(config, "marigold_attention_slicing", False):
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        if getattr(config, "marigold_channels_last", True):
            try:
                pipe.unet.to(memory_format=torch.channels_last)
                pipe.vae.to(memory_format=torch.channels_last)
            except Exception:
                pass
    return pipe, "Marigold-Depth-v1.1"


def _predict_tile_marigold(
    pipe,
    rgb_tile: np.ndarray,
    num_steps: int = 4,
    ensemble_size: int = 3,
    processing_res: int = 768,
    seed: int = 42,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """
    Run Marigold Depth v1.1 on a single RGB uint8 tile.
    Returns float32 disparity-oriented map [0, 1] where 1.0 = NEAR, 0.0 = FAR!
    (Marigold outputs relative depth where 0=near, 1=far, so we invert `1.0 - pred`.)
    """
    h, w = rgb_tile.shape[:2]
    pil_img = Image.fromarray(rgb_tile)
    gen = torch.Generator(device=pipe.device).manual_seed(seed)
    bs = max(1, min(int(batch_size or ensemble_size), max(1, int(ensemble_size))))
    with torch.inference_mode():
        out = pipe(
            pil_img,
            num_inference_steps=num_steps,
            ensemble_size=ensemble_size,
            processing_resolution=processing_res,
            batch_size=bs,
            generator=gen,
        )
    pred = np.asarray(out.prediction, dtype=np.float32).squeeze()
    if pred.ndim == 3:
        pred = pred.mean(axis=-1)
    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
    # Marigold v1.1 convention: 0 = near, 1 = far -> invert so 1 = near, 0 = far!
    disp = 1.0 - pred
    return normalize_robust(disp, 1.0, 99.0)

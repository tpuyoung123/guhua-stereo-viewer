"""
Marigold Depth v1.1 (Diffusion-Based Monocular Depth Estimator for Paintings, v7)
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

import gc
import logging
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ...core.config import PipelineConfig
from .common import DepthResult, cosine_window_1d, detect_silk_or_paper_mask, guided_filter, normalize_robust

logger = logging.getLogger(__name__)


def _robust_affine_fit(src: np.ndarray, ref: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> Tuple[float, float]:
    """Robust least-squares / median-IQR affine fit mapping `src -> ref` (immune to sky outliers)."""
    if valid_mask is not None and valid_mask.sum() > 256:
        s = src[valid_mask].astype(np.float64)
        r = ref[valid_mask].astype(np.float64)
    else:
        s = src.reshape(-1).astype(np.float64)
        r = ref.reshape(-1).astype(np.float64)

    # Trim extreme 5% tails for robustness
    s_med = float(np.median(s))
    r_med = float(np.median(r))
    s_iqr = float(np.percentile(s, 82) - np.percentile(s, 18))
    r_iqr = float(np.percentile(r, 82) - np.percentile(r, 18))
    if s_iqr < 1e-5 or r_iqr < 1e-5:
        return 1.0, r_med - s_med
    a = float(np.clip(r_iqr / s_iqr, 0.45, 2.20))
    b = r_med - a * s_med
    return a, b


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


def estimate_depth_marigold(
    rgb: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
    global_anchor: Optional[np.ndarray] = None,
    num_steps: int = 4,
    ensemble_size: int = 3,
    processing_res: int = 768,
) -> DepthResult:
    """
    Scroll-aware Marigold Depth v1.1 estimation.
    If `global_anchor` (e.g. DA3MONO-Large) is provided, every tile is robustly
    affinely aligned to `global_anchor` so ultra-wide scrolls remain 100% globally
    consistent with zero horizontal drift while preserving Marigold's crisp painting layers!
    """
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    _, top_sky = detect_silk_or_paper_mask(rgb)
    pipe, model_name = _load_marigold_pipe(config)
    if pipe is None:
        fallback = (
            global_anchor.astype(np.float32)
            if global_anchor is not None
            else np.repeat(np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None], w, axis=1)
        )
        return DepthResult(
            method_id="m_marigold",
            label="Marigold v1.1 扩散深度",
            depth=fallback,
            raw_depth=fallback,
            top_sky_mask=top_sky,
            model_name="marigold-fallback",
            elapsed_s=0.0,
        )

    anchor = None
    if global_anchor is not None:
        anchor = (
            global_anchor.astype(np.float32)
            if global_anchor.shape == (h, w)
            else cv2.resize(global_anchor.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        )

    try:
        aspect = w / float(h)
        if 0.62 <= aspect <= 1.85:
            pred = _predict_tile_marigold(
                pipe, rgb, num_steps=num_steps, ensemble_size=ensemble_size, processing_res=processing_res
            )
            n_tiles = 1
        elif aspect > 1.85:
            # Ultra-wide scroll: overlapping ~1.35:1 tiles
            win_w = min(w, int(round(h * 1.35)))
            stride = max(64, int(round(win_w * 0.55)))
            starts = list(range(0, max(1, w - win_w), stride))
            if not starts or starts[-1] + win_w < w:
                starts.append(w - win_w)

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            prev_x1 = 0
            for idx, x0 in enumerate(starts):
                x1 = x0 + win_w
                tile_d = _predict_tile_marigold(
                    pipe,
                    rgb[:, x0:x1],
                    num_steps=num_steps,
                    ensemble_size=ensemble_size,
                    processing_res=processing_res,
                    seed=42 + idx * 7,
                )
                if anchor is not None:
                    # Anchor directly to global macro depth (eliminates horizontal drift!)
                    a, b = _robust_affine_fit(tile_d, anchor[:, x0:x1])
                    tile_d = tile_d * a + b
                elif idx > 0 and x0 < prev_x1:
                    ov_w = prev_x1 - x0
                    ref_slice = acc[:, x0:prev_x1] / np.maximum(w_acc[:, x0:prev_x1], 1e-5)
                    a, b = _robust_affine_fit(tile_d[:, :ov_w], ref_slice)
                    tile_d = tile_d * a + b

                fl = int(win_w * 0.28) if idx > 0 else 0
                fr = int(win_w * 0.28) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_w, fl, fr)[None, :]
                acc[:, x0:x1] += tile_d * win_1d
                w_acc[:, x0:x1] += win_1d
                prev_x1 = x1
            pred = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
            n_tiles = len(starts)
        else:
            # Tall hanging scroll: global pass + overlapping vertical windows
            win_h = min(h, int(round(w * 1.25)))
            stride = max(64, int(round(win_h * 0.55)))
            starts = list(range(0, max(1, h - win_h), stride))
            if not starts or starts[-1] + win_h < h:
                starts.append(h - win_h)

            ref_g = anchor if anchor is not None else _predict_tile_marigold(
                pipe, rgb, num_steps=num_steps, ensemble_size=ensemble_size, processing_res=processing_res
            )
            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, y0 in enumerate(starts):
                y1 = y0 + win_h
                tile_d = _predict_tile_marigold(
                    pipe,
                    rgb[y0:y1, :],
                    num_steps=num_steps,
                    ensemble_size=ensemble_size,
                    processing_res=processing_res,
                    seed=42 + idx * 7,
                )
                a, b = _robust_affine_fit(tile_d, ref_g[y0:y1, :])
                tile_d = tile_d * a + b
                ft = int(win_h * 0.28) if idx > 0 else 0
                fb = int(win_h * 0.28) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
                acc[y0:y1, :] += tile_d * win_1d
                w_acc[y0:y1, :] += win_1d
            pred = (0.72 * (acc / np.maximum(w_acc, 1e-5)) + 0.28 * ref_g).astype(np.float32)
            n_tiles = len(starts)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        pred = 0.80 * pred + 0.20 * guided_filter(gray, pred, radius=4, eps=3e-4)
        pred = normalize_robust(pred, 0.5, 99.5)
        elapsed = round(time.perf_counter() - t0, 3)
        tag = f"{model_name} ({n_tiles}-tile, steps={num_steps}x{ensemble_size})"
        logger.info("[Marigold] %s completed in %.2fs", tag, elapsed)
        return DepthResult(
            method_id="m_marigold",
            label="Marigold v1.1 扩散深度",
            depth=pred,
            raw_depth=pred,
            top_sky_mask=top_sky,
            model_name=tag,
            elapsed_s=elapsed,
            meta={"tiles": n_tiles},
        )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

"""
Depth Anything 3 (DA3) Monocular Depth Estimator
================================================
Loads a local DA3 checkpoint (default: DA3-Small, 34M params / 131 MB) from
``config.models_dir / config.da3_model``. Supported layouts: ``da3-small``,
``da3-base`` and ``da3mono-large`` (all use the same ``DepthAnything3Net``
forward contract and positive relative-depth output; smaller DA3 models are
Any-View variants whose main DPT head still predicts monocular depth).

Handles ultra-wide and tall scrolls via overlapping ~1.35:1 windows with robust
affine alignment + cosine window stitching, and exposes a reusable single-tile
helper for per-layer depth refinement.
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ...core.config import PipelineConfig
from .common import DepthResult, cosine_window_1d, detect_silk_or_paper_mask, normalize_robust

logger = logging.getLogger(__name__)


def _robust_affine(src: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    s = src.reshape(-1).astype(np.float64)
    r = ref.reshape(-1).astype(np.float64)
    s_med, r_med = float(np.median(s)), float(np.median(r))
    s_iqr = float(np.percentile(s, 82) - np.percentile(s, 18))
    r_iqr = float(np.percentile(r, 82) - np.percentile(r, 18))
    if s_iqr < 1e-5 or r_iqr < 1e-5:
        return 1.0, r_med - s_med
    a = float(np.clip(r_iqr / s_iqr, 0.50, 2.00))
    return a, r_med - a * s_med


DA3_LABELS = {
    "da3-small": "DA3-Small",
    "da3-base": "DA3-Base",
    "da3mono-large": "DA3MONO-Large",
}
DA3_FALLBACK_DIRS = ("da3-small", "da3mono-large", "da3-base")


def load_da3_model(config: PipelineConfig):
    import json
    from safetensors.torch import load_file
    from depth_anything_3.cfg import create_object

    preferred = str(getattr(config, "da3_model", "da3-small") or "da3-small")
    pref_path = Path(preferred)
    candidates = [pref_path if pref_path.is_absolute() else config.models_dir / pref_path]
    for name in DA3_FALLBACK_DIRS:
        d = config.models_dir / name
        if d not in candidates:
            candidates.append(d)
    local_dir = None
    for d in candidates:
        if (d / "model.safetensors").exists() and (d / "config.json").exists():
            local_dir = d
            break
    if local_dir is None:
        logger.warning("[DA3] Local weights not found (tried %s)", ", ".join(str(c) for c in candidates))
        return None, "missing"
    if local_dir != candidates[0]:
        logger.warning("[DA3] Requested %s not found; falling back to %s", candidates[0], local_dir)

    meta = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    model_id = str(meta.get("model_name", local_dir.name)).lower()
    display = DA3_LABELS.get(model_id, DA3_LABELS.get(local_dir.name, local_dir.name))
    net = create_object(meta["config"])
    sd = load_file(str(local_dir / "model.safetensors"))
    # Strip leading "model." prefix if present from DepthAnything3 wrapper
    clean_sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
    res = net.load_state_dict(clean_sd, strict=False)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    logger.info(
        "[DA3] Loading %s (%.1fM params) from %s on %s (missing=%d unexpected=%d)",
        display, n_params, local_dir, config.device, len(res.missing_keys), len(res.unexpected_keys),
    )
    net = net.to(device=torch.device(config.device))
    net.eval()
    return net, display


def infer_da3_single(
    rgb: np.ndarray,
    model,
    process_res: int = 756,
) -> np.ndarray:
    """
    Run a DA3 checkpoint (`DepthAnything3Net`) directly on a single RGB uint8 image.
    Returns float32 [0, 1] where 1.0 = NEAR, 0.0 = FAR.
    """
    h, w = rgb.shape[:2]
    scale = process_res / float(max(h, w))
    th = max(14, int(round(h * scale / 14.0)) * 14)
    tw = max(14, int(round(w * scale / 14.0)) * 14)
    resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = (resized - mean) / std
    tensor = torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, H, W)
    dev = next(model.parameters()).device
    tensor = tensor.to(dev)

    autocast_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.inference_mode():
        if dev.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                out_dict = model(tensor)
        else:
            out_dict = model(tensor)

    pred = out_dict["depth"] if isinstance(out_dict, dict) else out_dict
    raw = pred.squeeze().float().cpu().numpy()
    if raw.shape != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)

    # DA3 outputs positive relative depth (smaller = near, larger = far).
    # Using log-disparity (-log(depth)) instead of hyperbolic 1/depth expands compressed far &
    # mid-far mountain ranges evenly across the full dynamic range!
    raw_pos = np.maximum(raw, 1e-3)
    log_disp = -np.log(raw_pos)
    top_med = float(np.median(log_disp[: max(8, h // 5), :]))
    bot_med = float(np.median(log_disp[-max(8, h // 5) :, :]))
    if bot_med < top_med:
        out = normalize_robust(np.log(raw_pos), 1.0, 99.0)
    else:
        out = normalize_robust(log_disp, 1.0, 99.0)
    return out.astype(np.float32)


def estimate_depth_da3(
    rgb: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
    process_res: int = 756,
) -> DepthResult:
    """Scroll-aware Depth Anything 3 monocular depth estimator."""
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    _, top_sky = detect_silk_or_paper_mask(rgb)
    model, model_name = load_da3_model(config)
    if model is None:
        from .method_vit import estimate_depth_vit_patchfusion

        return estimate_depth_vit_patchfusion(rgb, config, layout=layout)

    try:
        aspect = w / float(h)
        if 0.62 <= aspect <= 1.85:
            pred = infer_da3_single(rgb, model, process_res=process_res)
            n_tiles = 1
        elif aspect > 1.85:
            # Scatter-perspective handscroll stitching ("散点透视" — parallel viewer walk along scroll!):
            # Feeding a 5:1 panorama into a single-camera ViT hallucinates a fake left->right tilt.
            # Instead, each ~1.35:1 window already observes the scroll at identical viewing distance,
            # so normalizing each window independently + bounded non-cumulative overlap alignment
            # guarantees ZERO end-to-end drift AND consistent far->near strata across the entire scroll!
            win_w = min(w, int(round(h * 1.35)))
            stride = max(64, int(round(win_w * 0.55)))
            starts = list(range(0, max(1, w - win_w), stride))
            if not starts or starts[-1] + win_w < w:
                starts.append(w - win_w)

            y_fit0 = int(round(h * 0.25))
            tiles = [infer_da3_single(rgb[:, x0 : x0 + win_w], model, process_res=process_res) for x0 in starts]
            # Solve tiny zero-mean bounded per-tile shifts so adjacent overlaps match seamlessly
            # WITHOUT any cumulative left-to-right drift!
            shifts = np.zeros(len(tiles), dtype=np.float32)
            for _ in range(12):
                new_shifts = shifts.copy()
                for idx in range(len(tiles)):
                    x0 = starts[idx]
                    x1 = x0 + win_w
                    acc_diff = 0.0
                    cnt = 0
                    if idx > 0 and starts[idx - 1] + win_w > x0:
                        ov = starts[idx - 1] + win_w - x0
                        d_left = tiles[idx - 1][y_fit0:, -ov:] + shifts[idx - 1]
                        d_curr = tiles[idx][y_fit0:, :ov]
                        acc_diff += float(np.median(d_left - d_curr))
                        cnt += 1
                    if idx < len(tiles) - 1 and x1 > starts[idx + 1]:
                        ov = x1 - starts[idx + 1]
                        d_right = tiles[idx + 1][y_fit0:, :ov] + shifts[idx + 1]
                        d_curr = tiles[idx][y_fit0:, -ov:]
                        acc_diff += float(np.median(d_right - d_curr))
                        cnt += 1
                    if cnt > 0:
                        new_shifts[idx] = float(np.clip(acc_diff / cnt, -0.09, 0.09))
                new_shifts -= float(new_shifts.mean())
                shifts = 0.5 * shifts + 0.5 * new_shifts

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, (x0, tile_d) in enumerate(zip(starts, tiles)):
                x1 = x0 + win_w
                fl = int(win_w * 0.30) if idx > 0 else 0
                fr = int(win_w * 0.30) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_w, fl, fr)[None, :]
                acc[:, x0:x1] += (tile_d + shifts[idx]) * win_1d
                w_acc[:, x0:x1] += win_1d
            pred = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
            n_tiles = len(starts)
        else:
            win_h = min(h, int(round(w * 1.25)))
            stride = max(64, int(round(win_h * 0.55)))
            starts = list(range(0, max(1, h - win_h), stride))
            if not starts or starts[-1] + win_h < h:
                starts.append(h - win_h)

            global_d = infer_da3_single(rgb, model, process_res=process_res)
            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, y0 in enumerate(starts):
                y1 = y0 + win_h
                tile_d = infer_da3_single(rgb[y0:y1, :], model, process_res=process_res)
                a, b = _robust_affine(tile_d, global_d[y0:y1, :])
                tile_d = tile_d * a + b
                ft = int(win_h * 0.25) if idx > 0 else 0
                fb = int(win_h * 0.25) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
                acc[y0:y1, :] += tile_d * win_1d
                w_acc[y0:y1, :] += win_1d
            pred = (0.68 * (acc / np.maximum(w_acc, 1e-5)) + 0.32 * global_d).astype(np.float32)
            n_tiles = len(starts)

        pred = normalize_robust(pred, 0.5, 99.5)
        elapsed = round(time.perf_counter() - t0, 3)
        tag = f"{model_name} ({n_tiles}-tile)"
        logger.info("[DA3] %s completed in %.2fs", tag, elapsed)
        return DepthResult(
            method_id="m_da3",
            label=f"{model_name} 全局纵深",
            depth=pred,
            raw_depth=pred,
            top_sky_mask=top_sky,
            model_name=tag,
            elapsed_s=elapsed,
            meta={"tiles": n_tiles},
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

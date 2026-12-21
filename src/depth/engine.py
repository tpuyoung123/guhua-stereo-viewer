"""
v8 Stage 1 — Painting-Grade Composite Depth Engine (`pipeline/v8/depth_engine.py`)
===================================================================================
Builds a piecewise-smooth, 1px silhouette-snapped depth map D(x, y) in [0, 1]
(1.0 = near, 0.0 = far) tailored specifically to Chinese landscape scrolls:

  1. Uncorrupted Marigold v1.1 Global Layout:
     - Runs Marigold WITHOUT anchoring to DA3's sky/water wall bias.
     - Wide scrolls use scatter-perspective zero-mean bounded overlap alignment (zero drift).
     - Tall scrolls use global Marigold + vertically tiled affine-aligned detail.
  2. CLPD SegFormer-B5 14-Class Painting Semantics + Outer Mounting-Frame Detection.
  3. Sky/Water-Masked Multi-Scale DA3 (default DA3-Small, configurable) Terrain Detail:
     - Fits DA3 affine alignment STRICTLY on solid terrain (mountain/rock/tree/arch/grass)
       with positive correlation verification — completely immune to aged-silk sky inversion
       and open-lake wall hallucinations.
     - Injects high-res native 1008px DA3 terrain micro-ridges ONLY on solid terrain.
  4. Chinese Painting Structural & Atmospheric Priors:
     - True sky + enclosed upper collector seals/calligraphy lock (0.015).
     - Atmospheric contrast-aware distant mist/far-mountain recession inside top-connected clouds
       (preserves continuous faint ochre peaks fading into mist!).
     - Smooth 2D monotonic shoreline-anchored water basin surface (zero horizon cliff,
       zero staircase cuts across open rivers/lakes).
     - Ground-contact & occlusion-verified tree/willow canopy anchoring + dark-ink branch matting
       (zero false pop-out on distant mountain peaks, razor-sharp willow/pine separation over water).
     - Coherent bridge / pavilion / village / boat prominence.
  5. GPU-Accelerated Joint-Color Bilateral + Edge-Snapping Refinement at native ref resolution
     (~5-6 Mpx): keeps continuous surfaces velvety smooth while snapping real depth jumps onto
     exact 1-pixel ink/pigment silhouettes.
"""

from __future__ import annotations

import gc
import logging
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..core.config import PipelineConfig
from .methods.semantic import (
    ID_BG,
    ID_BOAT,
    ID_BRIDGE,
    ID_BUILDING,
    ID_CLOUDS,
    ID_GRASS,
    ID_MOUNTAIN,
    ID_PERSON,
    ID_RIVER,
    ID_ROCK,
    ID_SKY,
    ID_TREES,
    ID_WATERFALL,
    predict_clpd_semantics,
)
from .methods.common import (
    cosine_window_1d,
    detect_silk_or_paper_mask,
    guided_filter,
    normalize_robust,
)
from .methods.da3 import load_da3_model
from .methods.marigold import _load_marigold_pipe, _predict_tile_marigold

logger = logging.getLogger(__name__)

SOLID_TERRAIN_IDS = (
    ID_MOUNTAIN,
    ID_TREES,
    ID_BUILDING,
    ID_BOAT,
    ID_PERSON,
    ID_BRIDGE,
    ID_WATERFALL,
    ID_ROCK,
    ID_GRASS,
)
# Architectural structures keep 100% Marigold depth + arch-prominence prior (DA3 macro can bias thin roofs/railings)
DA3_ARCH_GUARD_IDS = (ID_BUILDING, ID_BRIDGE, ID_BOAT, ID_PERSON)


def detect_layout(w: int, h: int) -> str:
    aspect = w / float(h)
    if aspect >= 2.05:
        return "wide-scroll"
    if aspect <= 0.64:
        return "tall-scroll"
    return "standard"


def compute_work_size(full_w: int, full_h: int, layout: str) -> Tuple[int, int]:
    if layout == "wide-scroll":
        wh = min(full_h, 960)
        ww = int(round(full_w * wh / float(full_h)))
    elif layout == "tall-scroll":
        ww = min(full_w, 1088)
        wh = int(round(full_h * ww / float(full_w)))
    else:
        s = min(1.0, 1280.0 / float(max(full_w, full_h)))
        ww, wh = int(round(full_w * s)), int(round(full_h * s))
    return max(64, (ww // 8) * 8), max(64, (wh // 8) * 8)


def compute_ref_size(full_w: int, full_h: int, max_pixels: float = 5.6e6) -> Tuple[int, int]:
    s = min(1.0, (max_pixels / float(full_w * full_h)) ** 0.5)
    rw = max(64, (int(round(full_w * s)) // 8) * 8)
    rh = max(64, (int(round(full_h * s)) // 8) * 8)
    return rw, rh


def detect_mounting_border_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Detect blank outer paper/silk mounting frame (e.g., white border around album leaves
    like Shen Zhou) via edge-seeded flood fill on uniform bright/low-chroma border strips.
    Returns bool mask (H, W).
    """
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Sample thin outer 4px rim color
    rim_px = np.concatenate(
        [lab[:4, :, :].reshape(-1, 3), lab[-4:, :, :].reshape(-1, 3), lab[:, :4, :].reshape(-1, 3), lab[:, -4:, :].reshape(-1, 3)],
        axis=0,
    )
    rim_med = np.median(rim_px, axis=0)
    # Check if the outer rim is noticeably uniform (typical paper/silk mounting border)
    rim_diff = np.linalg.norm(rim_px - rim_med[None, :], axis=1)
    rim_uniform_frac = float((rim_diff < 10.0).mean())
    rim_l_std = float(rim_px[:, 0].std())
    if rim_uniform_frac < 0.78 or rim_l_std > 9.0:
        return np.zeros((h, w), dtype=bool)

    # Confirm bright paper/cream frame (L > 185 in OpenCV Lab 0..255)
    if float(rim_med[0]) < 185.0:
        return np.zeros((h, w), dtype=bool)

    dist_lab = np.linalg.norm(lab - rim_med[None, None, :], axis=2)
    # Local gradient check so we stop immediately at the painted inner border edge
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    cand = (dist_lab < 14.0) & (grad < 22.0)

    # Restrict strictly to outer 2.8% band around edges so sky silk is never touched
    mx = max(6, int(round(w * 0.028)))
    my = max(6, int(round(h * 0.028)))
    band = np.zeros((h, w), dtype=bool)
    band[:my, :] = True
    band[-my:, :] = True
    band[:, :mx] = True
    band[:, -mx:] = True
    cand &= band

    num_cc, cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    edge_ids = (
        set(np.unique(cc[0, :]).tolist())
        | set(np.unique(cc[-1, :]).tolist())
        | set(np.unique(cc[:, 0]).tolist())
        | set(np.unique(cc[:, -1]).tolist())
    ) - {0}
    if not edge_ids:
        return np.zeros((h, w), dtype=bool)
    mask = np.isin(cc, list(edge_ids))
    # Dilate 2px to cover anti-aliased inner border edge
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # Also check CLPD `ID_BG` thin outer mounting strip touching image borders (e.g. album paper border)
    return mask


def refine_border_mask_with_clpd(border_mask: np.ndarray, sem: np.ndarray) -> np.ndarray:
    """Catch clean outer mounting frames that CLPD explicitly labels `ID_BG` along the outer 2.5% rim."""
    h, w = sem.shape[:2]
    mx = max(5, int(round(w * 0.025)))
    my = max(5, int(round(h * 0.025)))
    rim = np.zeros((h, w), dtype=bool)
    rim[:my, :] = True
    rim[-my:, :] = True
    rim[:, :mx] = True
    rim[:, -mx:] = True
    cand = (sem == ID_BG) & rim
    if float(cand.mean()) < 0.008:
        return border_mask
    _, cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    edge_ids = (
        set(np.unique(cc[0, :]).tolist())
        | set(np.unique(cc[-1, :]).tolist())
        | set(np.unique(cc[:, 0]).tolist())
        | set(np.unique(cc[:, -1]).tolist())
    ) - {0}
    if not edge_ids:
        return border_mask
    extra = cv2.dilate(np.isin(cc, list(edge_ids)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return border_mask | extra


# ---------------------------------------------------------------------------
# Stage 1A: Clean Uncorrupted Marigold v1.1 Global Depth
# ---------------------------------------------------------------------------

def estimate_clean_marigold(
    rgb: np.ndarray,
    cfg: PipelineConfig,
    layout: str,
    num_steps: Optional[int] = None,
    ensemble_size: Optional[int] = None,
    processing_res: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Run Marigold Depth v1.1 cleanly WITHOUT anchoring to DA3's corrupted sky/water wall.
    Returns (depth_f32 [0..1, 1=near], elapsed_s).
    """
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    num_steps = int(getattr(cfg, "marigold_steps", 4) if num_steps is None else num_steps)
    ensemble_size = int(getattr(cfg, "marigold_ensemble", 4) if ensemble_size is None else ensemble_size)
    processing_res = int(getattr(cfg, "marigold_resolution", 768) if processing_res is None else processing_res)
    batch_size = ensemble_size if getattr(cfg, "marigold_batch_decode", True) else 1
    pipe, _ = _load_marigold_pipe(cfg)
    if pipe is None:
        fallback = np.repeat(np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None], w, axis=1)
        return fallback, 0.0

    try:
        aspect = w / float(h)
        if 0.62 <= aspect <= 1.85:
            pred = _predict_tile_marigold(
                pipe, rgb, num_steps=num_steps, ensemble_size=ensemble_size,
                processing_res=processing_res, seed=42, batch_size=batch_size,
            )
        elif aspect > 1.85:
            # Scatter-perspective zero-mean bounded overlap alignment (ZERO left->right drift!)
            win_w = min(w, int(round(h * 1.38)))
            stride = max(64, int(round(win_w * 0.50)))
            starts = list(range(0, max(1, w - win_w), stride))
            if not starts or starts[-1] + win_w < w:
                starts.append(w - win_w)

            tiles = [
                _predict_tile_marigold(
                    pipe,
                    rgb[:, x0 : x0 + win_w],
                    num_steps=num_steps,
                    ensemble_size=ensemble_size,
                    processing_res=processing_res,
                    seed=42 + idx * 11,
                    batch_size=batch_size,
                )
                for idx, x0 in enumerate(starts)
            ]

            y_fit0 = int(round(h * 0.22))
            shifts = np.zeros(len(tiles), dtype=np.float32)
            scales = np.ones(len(tiles), dtype=np.float32)
            for _ in range(16):
                new_shifts = shifts.copy()
                new_scales = scales.copy()
                for idx in range(len(tiles)):
                    x0 = starts[idx]
                    x1 = x0 + win_w
                    acc_s = 0.0
                    acc_b = 0.0
                    cnt = 0
                    if idx > 0 and starts[idx - 1] + win_w > x0:
                        ov = starts[idx - 1] + win_w - x0
                        ref = tiles[idx - 1][y_fit0:, -ov:] * scales[idx - 1] + shifts[idx - 1]
                        cur = tiles[idx][y_fit0:, :ov]
                        iqr_r = float(np.percentile(ref, 85) - np.percentile(ref, 15))
                        iqr_c = float(np.percentile(cur, 85) - np.percentile(cur, 15))
                        sc = float(np.clip(iqr_r / max(iqr_c, 1e-4), 0.80, 1.25))
                        acc_s += sc
                        acc_b += float(np.median(ref - sc * cur))
                        cnt += 1
                    if idx < len(tiles) - 1 and x1 > starts[idx + 1]:
                        ov = x1 - starts[idx + 1]
                        ref = tiles[idx + 1][y_fit0:, :ov] * scales[idx + 1] + shifts[idx + 1]
                        cur = tiles[idx][y_fit0:, -ov:]
                        iqr_r = float(np.percentile(ref, 85) - np.percentile(ref, 15))
                        iqr_c = float(np.percentile(cur, 85) - np.percentile(cur, 15))
                        sc = float(np.clip(iqr_r / max(iqr_c, 1e-4), 0.80, 1.25))
                        acc_s += sc
                        acc_b += float(np.median(ref - sc * cur))
                        cnt += 1
                    if cnt > 0:
                        new_scales[idx] = float(np.clip(acc_s / cnt, 0.82, 1.22))
                        new_shifts[idx] = float(np.clip(acc_b / cnt, -0.10, 0.10))
                new_scales /= max(float(np.mean(new_scales)), 1e-4)
                new_shifts -= float(np.mean(new_shifts))
                scales = 0.5 * scales + 0.5 * new_scales
                shifts = 0.5 * shifts + 0.5 * new_shifts

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, (x0, td) in enumerate(zip(starts, tiles)):
                x1 = x0 + win_w
                fl = int(win_w * 0.32) if idx > 0 else 0
                fr = int(win_w * 0.32) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_w, fl, fr)[None, :]
                acc[:, x0:x1] += (td * scales[idx] + shifts[idx]) * win_1d
                w_acc[:, x0:x1] += win_1d
            pred = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
        else:
            # Tall hanging scroll: full-painting Marigold anchor + overlapping vertical tiles
            ref_g = _predict_tile_marigold(
                pipe, rgb, num_steps=num_steps, ensemble_size=ensemble_size,
                processing_res=processing_res, seed=42, batch_size=batch_size,
            )
            win_h = min(h, int(round(w * 1.18)))
            stride = max(64, int(round(win_h * 0.50)))
            starts = list(range(0, max(1, h - win_h), stride))
            if not starts or starts[-1] + win_h < h:
                starts.append(h - win_h)

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, y0 in enumerate(starts):
                y1 = y0 + win_h
                tile_ens = max(1, ensemble_size - 1) if ensemble_size >= 2 else 1
                td = _predict_tile_marigold(
                    pipe,
                    rgb[y0:y1, :],
                    num_steps=num_steps,
                    ensemble_size=tile_ens,
                    processing_res=processing_res,
                    seed=60 + idx * 11,
                    batch_size=tile_ens if getattr(cfg, "marigold_batch_decode", True) else 1,
                )
                ref_s = ref_g[y0:y1, :]
                a, b, ok = _robust_positive_affine(td, ref_s, np.ones_like(td, dtype=bool), min_corr=0.20)
                aligned = (td * a + b) if ok else ref_s
                ft = int(win_h * 0.30) if idx > 0 else 0
                fb = int(win_h * 0.30) if idx < len(starts) - 1 else 0
                win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
                acc[y0:y1, :] += aligned * win_1d
                w_acc[y0:y1, :] += win_1d
            tiled = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
            # Keep global vertical monotonic layout from ref_g + sharp local structure from tiled!
            sigma_v = max(48.0, win_h / 5.5)
            low_fix = cv2.GaussianBlur(ref_g - tiled, (0, 0), sigma_v)
            pred = np.clip(tiled + 0.85 * low_fix, 0.0, 1.0).astype(np.float32)

        pred = normalize_robust(pred, 0.5, 99.5)
        return pred.astype(np.float32), round(time.perf_counter() - t0, 2)
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 1C: Sky/Water-Masked Multi-Scale DA3 Terrain Detail
# ---------------------------------------------------------------------------

def _da3_raw_logdisp(rgb: np.ndarray, model, process_res: int = 756) -> np.ndarray:
    """Raw -log(depth) from DA3 (higher = closer, unnormalized)."""
    h, w = rgb.shape[:2]
    scale = process_res / float(max(h, w))
    th = max(14, int(round(h * scale / 14.0)) * 14)
    tw = max(14, int(round(w * scale / 14.0)) * 14)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    x = cv2.resize(rgb, (tw, th), interpolation=interp).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    dev = next(model.parameters()).device
    ten = torch.from_numpy(x).permute(2, 0, 1)[None, None].to(dev)
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.inference_mode():
        if dev.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=dtype):
                out = model(ten)
        else:
            out = model(ten)
    pred = (out["depth"] if isinstance(out, dict) else out).squeeze().float().cpu().numpy()
    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
    return (-np.log(np.maximum(pred, 1e-3))).astype(np.float32)


def _robust_positive_affine(
    src: np.ndarray,
    ref: np.ndarray,
    valid: np.ndarray,
    min_corr: float = 0.28,
) -> Tuple[float, float, bool]:
    """
    IRLS trimmed positive affine fit `a * src + b ≈ ref` strictly on `valid` pixels.
    Returns (a, b, ok). Rejects inverted or uncorrelated tiles (e.g. silk/sky-dominated crops).
    """
    s = src[valid].astype(np.float64)
    r = ref[valid].astype(np.float64)
    if s.size < 400:
        return 0.0, float(np.median(ref)), False
    s_std = float(s.std())
    r_std = float(r.std())
    if s_std < 1e-4 or r_std < 1e-4:
        return 0.0, float(np.median(r)), False

    # Subsample deterministically for fast IRLS
    if s.size > 50000:
        step = max(1, s.size // 50000)
        s = s[::step]
        r = r[::step]

    corr = float(np.corrcoef(s, r)[0, 1])
    if not np.isfinite(corr) or corr < min_corr:
        return 0.0, float(np.median(r)), False

    keep = np.ones(s.size, dtype=bool)
    a, b = r_std / s_std, float(np.median(r) - (r_std / s_std) * np.median(s))
    for _ in range(4):
        if keep.sum() < 100:
            break
        A = np.stack([s[keep], np.ones(int(keep.sum()), dtype=np.float64)], axis=1)
        a_fit, b_fit = np.linalg.lstsq(A, r[keep], rcond=None)[0]
        if a_fit <= 0:
            return 0.0, float(np.median(r)), False
        a, b = float(a_fit), float(b_fit)
        res = np.abs(a * s + b - r)
        keep = res <= float(np.quantile(res, 0.78))

    # Guard scale within sane bounds of IQR ratio so local detail never explodes
    s_iqr = max(1e-4, float(np.percentile(s, 82) - np.percentile(s, 18)))
    r_iqr = max(1e-4, float(np.percentile(r, 82) - np.percentile(r, 18)))
    ratio = r_iqr / s_iqr
    a = float(np.clip(a, 0.40 * ratio, 1.65 * ratio))
    b = float(np.median(r) - a * np.median(s))
    return a, b, True


def estimate_masked_da3_multiscale(
    work_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    d_mari_work: np.ndarray,
    terrain_mask_work: np.ndarray,
    cfg: PipelineConfig,
    layout: str,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Runs DA3 (default DA3-Small, configurable) at BOTH macro (work_rgb) and native-res detail (ref_rgb) scales,
    aligning EVERY tile strictly on solid non-sky, non-water terrain pixels with positive
    correlation checks!
    Returns:
      - d_da3_macro_work: float32 (work_h, work_w) aligned macro DA3 (safe fallback to Marigold)
      - d_da3_hf_ref    : float32 (ref_h, ref_w) zero-mean high-freq native terrain detail
      - meta            : timing & accepted-tile stats
    """
    t0 = time.perf_counter()
    wh, ww = work_rgb.shape[:2]
    rh, rw = ref_rgb.shape[:2]
    model, da3_model_name = load_da3_model(cfg)
    if model is None:
        return d_mari_work.copy(), np.zeros((rh, rw), np.float32), {
            "elapsed_s": 0.0, "macro_tiles": 0, "fine_tiles": 0, "model": "missing",
        }

    try:
        # ---- Pass 1: Macro Terrain DA3 (aligned to Marigold ONLY on solid_terrain!) ----
        aspect = ww / float(wh)
        if 0.62 <= aspect <= 1.85:
            raw = _da3_raw_logdisp(work_rgb, model, process_res=756)
            a, b, ok = _robust_positive_affine(raw, d_mari_work, terrain_mask_work, min_corr=0.25)
            d_macro = np.clip(a * raw + b, 0.0, 1.0).astype(np.float32) if ok else d_mari_work.copy()
            macro_ok = int(ok)
            macro_tot = 1
        elif aspect > 1.85:
            win_w = min(ww, int(round(wh * 1.38)))
            stride = max(64, int(round(win_w * 0.50)))
            starts = list(range(0, max(1, ww - win_w), stride))
            if not starts or starts[-1] + win_w < ww:
                starts.append(ww - win_w)

            acc = np.zeros((wh, ww), dtype=np.float64)
            wacc = np.zeros((wh, ww), dtype=np.float64)
            macro_ok = 0
            for idx, x0 in enumerate(starts):
                x1 = x0 + win_w
                raw = _da3_raw_logdisp(work_rgb[:, x0:x1], model, process_res=756)
                ref_t = d_mari_work[:, x0:x1]
                val_t = terrain_mask_work[:, x0:x1]
                a, b, ok = _robust_positive_affine(raw, ref_t, val_t, min_corr=0.28)
                aligned = np.clip(a * raw + b, 0.0, 1.0) if ok else ref_t
                macro_ok += int(ok)
                fl = int(win_w * 0.30) if idx > 0 else 0
                fr = int(win_w * 0.30) if idx < len(starts) - 1 else 0
                win = cosine_window_1d(win_w, fl, fr)[None, :].astype(np.float64) + 1e-6
                acc[:, x0:x1] += aligned * win
                wacc[:, x0:x1] += win
            d_macro = (acc / np.maximum(wacc, 1e-9)).astype(np.float32)
            macro_tot = len(starts)
        else:
            # Tall scroll
            win_h = min(wh, int(round(ww * 1.18)))
            stride = max(64, int(round(win_h * 0.50)))
            starts = list(range(0, max(1, wh - win_h), stride))
            if not starts or starts[-1] + win_h < wh:
                starts.append(wh - win_h)

            acc = np.zeros((wh, ww), dtype=np.float64)
            wacc = np.zeros((wh, ww), dtype=np.float64)
            macro_ok = 0
            for idx, y0 in enumerate(starts):
                y1 = y0 + win_h
                raw = _da3_raw_logdisp(work_rgb[y0:y1, :], model, process_res=756)
                ref_t = d_mari_work[y0:y1, :]
                val_t = terrain_mask_work[y0:y1, :]
                a, b, ok = _robust_positive_affine(raw, ref_t, val_t, min_corr=0.25)
                aligned = np.clip(a * raw + b, 0.0, 1.0) if ok else ref_t
                macro_ok += int(ok)
                ft = int(win_h * 0.30) if idx > 0 else 0
                fb = int(win_h * 0.30) if idx < len(starts) - 1 else 0
                win = cosine_window_1d(win_h, ft, fb)[:, None].astype(np.float64) + 1e-6
                acc[y0:y1, :] += aligned * win
                wacc[y0:y1, :] += win
            d_macro = (acc / np.maximum(wacc, 1e-9)).astype(np.float32)
            macro_tot = len(starts)

        # ---- Pass 2: High-Res Native 1008px Terrain Micro-Detail on ref_rgb ----
        d_ref_anchor = cv2.resize(
            (0.55 * d_mari_work + 0.45 * d_macro).astype(np.float32), (rw, rh), interpolation=cv2.INTER_CUBIC
        )
        terrain_ref = cv2.resize(terrain_mask_work.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

        tile = 1008
        overlap = 0.32
        tile_w, tile_h = min(tile, rw), min(tile, rh)
        stride_x = max(64, int(tile_w * (1.0 - overlap)))
        stride_y = max(64, int(tile_h * (1.0 - overlap)))
        xs = list(range(0, max(1, rw - tile_w + 1), stride_x))
        ys = list(range(0, max(1, rh - tile_h + 1), stride_y))
        if xs[-1] + tile_w < rw:
            xs.append(rw - tile_w)
        if ys[-1] + tile_h < rh:
            ys.append(rh - tile_h)

        acc = np.zeros((rh, rw), dtype=np.float64)
        wacc = np.zeros((rh, rw), dtype=np.float64)
        fx = int(tile_w * overlap * 0.88)
        fy = int(tile_h * overlap * 0.88)
        fine_ok = 0
        fine_tot = 0

        for y0 in ys:
            for x0 in xs:
                val_t = terrain_ref[y0 : y0 + tile_h, x0 : x0 + tile_w]
                ref_t = d_ref_anchor[y0 : y0 + tile_h, x0 : x0 + tile_w]
                wy = cosine_window_1d(tile_h, fy if y0 > 0 else 0, fy if y0 + tile_h < rh else 0)
                wx = cosine_window_1d(tile_w, fx if x0 > 0 else 0, fx if x0 + tile_w < rw else 0)
                win = (wy[:, None] * wx[None, :]).astype(np.float64) + 1e-6

                # Skip tiles that are almost pure sky or open water (prevents top-crop peak inversion!)
                if float(val_t.mean()) < 0.20:
                    acc[y0 : y0 + tile_h, x0 : x0 + tile_w] += ref_t * win
                    wacc[y0 : y0 + tile_h, x0 : x0 + tile_w] += win
                    continue

                fine_tot += 1
                raw = _da3_raw_logdisp(ref_rgb[y0 : y0 + tile_h, x0 : x0 + tile_w], model, process_res=896)
                a, b, ok = _robust_positive_affine(raw, ref_t, val_t, min_corr=0.32)
                if ok:
                    aligned = np.clip(a * raw + b, 0.0, 1.0)
                    fine_ok += 1
                else:
                    aligned = ref_t
                acc[y0 : y0 + tile_h, x0 : x0 + tile_w] += aligned * win
                wacc[y0 : y0 + tile_h, x0 : x0 + tile_w] += win

        d_fine = (acc / np.maximum(wacc, 1e-9)).astype(np.float32)
        # Extract strictly mid/high-frequency detail (peaks, ridges, tree silhouettes, rocks)
        # so global macro depth ordering NEVER drifts or inverts!
        sigma_hf = max(48.0, min(tile_w, tile_h) / 9.0)
        d_hf_ref = d_fine - cv2.GaussianBlur(d_fine, (0, 0), sigma_hf)
        # Clamp extreme single-pixel spikes while keeping crisp ridge contrast
        d_hf_ref = np.clip(d_hf_ref, -0.14, 0.14).astype(np.float32)

        return d_macro, d_hf_ref, {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "model": da3_model_name,
            "macro_tiles": f"{macro_ok}/{macro_tot}",
            "fine_tiles": f"{fine_ok}/{fine_tot}",
        }
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 1D: Painting-Domain Structural & Atmospheric Priors (v8)
# ---------------------------------------------------------------------------

def _build_sky_and_seal_mask(
    rgb: np.ndarray,
    sem: np.ndarray,
    border_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates:
      - `sky_hard`: empty sky silk + enclosed upper collector seals & poems -> depth = 0.015
      - `top_cloud`: top-connected CLPD clouds/haze (may contain faint distant painted hills!)
      - `valley_cloud`: interior valley mist clouds
    """
    h, w = sem.shape[:2]
    _, top_sky_silk = detect_silk_or_paper_mask(rgb)
    # CRITICAL: Protect BOTH solid terrain AND CLPD `ID_RIVER` from silk-color sky flood-fill!
    # (Otherwise pale unpainted river paper in album/handscroll paintings gets flooded as sky!)
    non_sky_sem = np.isin(sem, SOLID_TERRAIN_IDS + (ID_RIVER,)) | border_mask
    top_sky_silk = (top_sky_silk > 0) & (~non_sky_sem)

    sky_raw = ((sem == ID_SKY) | top_sky_silk) & (~border_mask)
    cloud_raw = (sem == ID_CLOUDS) & (~border_mask)
    sc = (sky_raw | cloud_raw).astype(np.uint8)
    _, cc = cv2.connectedComponents(sc, connectivity=8)
    top_ids = set(np.unique(cc[0, :]).tolist()) - {0}
    # Also include components touching the border directly below a top mounting frame
    if border_mask.any():
        # Find topmost non-border row
        non_b_rows = np.flatnonzero((~border_mask).any(axis=1))
        if non_b_rows.size > 0:
            y_first = int(non_b_rows[0])
            top_ids |= set(np.unique(cc[y_first : min(h, y_first + 4), :]).tolist()) - {0}

    # CRITICAL GEOMETRIC RULE: Any `top_cloud` pocket that sits UNDERNEATH painted mountains/river/grass
    # in the same column is horizon/valley mist (NOT open upper sky!) -> move to `valley_cloud`!
    # Must run AFTER sky_hard seals/calligraphy are detected (and exclude sky_hard!) so a top seal
    # never casts a vertical shadow into the sky below it!
    top_sc = np.isin(cc, list(top_ids)) if top_ids else np.zeros((h, w), dtype=bool)
    top_cloud = cloud_raw & top_sc
    valley_cloud = cloud_raw & (~top_sc)

    # Detect enclosed collector seals / calligraphy inscriptions floating inside the upper sky!
    sky_hard = sky_raw.copy()
    sky_region = sky_hard | top_cloud | border_mask
    non_sky_u8 = (~sky_region).astype(np.uint8)
    num_cc, ncc, stats, _ = cv2.connectedComponentsWithStats(non_sky_u8, connectivity=8)
    max_seal_area = int(0.022 * h * w)
    upper_y_limit = int(0.42 * h)
    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area > max_seal_area or (y0 + bh) > upper_y_limit:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        comp = ncc[y0 : y0 + bh, x0 : x0 + bw] == cid
        # Check outer 3px ring around component
        px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
        px1, py1 = min(w, x0 + bw + 4), min(h, y0 + bh + 4)
        sub_c = (ncc[py0:py1, px0:px1] == cid).astype(np.uint8)
        ring = (cv2.dilate(sub_c, np.ones((7, 7), np.uint8)) > 0) & (sub_c == 0)
        if ring.sum() == 0:
            continue
        sky_touch = float(sky_region[py0:py1, px0:px1][ring].mean())
        # Seals / calligraphy float completely inside sky/top-clouds (never attached to mountains!)
        if sky_touch >= 0.88:
            sky_hard[y0 : y0 + bh, x0 : x0 + bw] |= comp

    # On wide horizontal scrolls (w/h >= 1.2), separate genuine horizon/lake mist pockets lying
    # UNDERNEATH distant mountain ranges (excluding locked sky_hard seals/poems!).
    # On vertical hanging scrolls (e.g. Zaochun Tu), S-shaped cliffs overhang open sky, so keep top_cloud intact!
    if w / float(h) >= 1.2:
        real_paint = np.isin(sem, [ID_MOUNTAIN, ID_RIVER, ID_GRASS, ID_ROCK]) & (~sky_hard) & (~border_mask)
        paint_above = np.maximum.accumulate(real_paint, axis=0)
        under_paint = top_cloud & paint_above
        top_cloud = top_cloud & (~under_paint)
        valley_cloud = valley_cloud | under_paint

    return sky_hard, top_cloud, valley_cloud


def _fit_smooth_monotonic_water_plane(
    d_base: np.ndarray,
    d_mari: np.ndarray,
    sem: np.ndarray,
    border_mask: np.ndarray,
    sky_hard: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fits a physically coherent, smooth, vertically monotonic 2D water basin surface `W(y, x)`
    anchored to Marigold's uncorrupted depth & shoreline terrain contact depths.
    Eliminates sharp horizon cliffs and arbitrary water steps!
    """
    h, w = d_base.shape[:2]
    water_bin = (sem == ID_RIVER) & (~border_mask)
    if float(water_bin.mean()) < 0.004:
        return d_base, np.zeros((h, w), dtype=np.float32)

    ys_w = np.flatnonzero(water_bin.any(axis=1))
    y_top, y_bot = int(ys_w[0]), int(ys_w[-1])
    span = max(1, y_bot - y_top)

    # Shoreline anchors from Marigold + fused depth (using p30 so tall overhanging cliffs don't pull water near)
    dil = cv2.dilate(water_bin.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    shore = dil & (~water_bin) & (~sky_hard) & (~border_mask) & (sem != ID_CLOUDS) & (sem != ID_TREES)

    # Compute smooth column-wise (or global) far/near water bounds using uncorrupted Marigold
    y_norm = np.clip((np.arange(h, dtype=np.float32) - y_top) / float(span), 0.0, 1.0)
    yy_grid = np.broadcast_to(y_norm[:, None], (h, w))

    # Fit smooth polynomial depth(y) on Marigold's water pixels + shoreline anchors
    wy = yy_grid[water_bin].astype(np.float64)
    wd = d_mari[water_bin].astype(np.float64)
    if shore.sum() > 40:
        sy = yy_grid[shore].astype(np.float64)
        # Use conservative blend with Marigold at shore
        sd = (0.65 * d_mari[shore] + 0.35 * d_base[shore]).astype(np.float64)
        all_y = np.concatenate([wy, sy])
        all_d = np.concatenate([wd, sd])
        all_w = np.concatenate([np.ones_like(wy), np.full_like(sy, 0.55)])
    else:
        all_y, all_d, all_w = wy, wd, np.ones_like(wy)

    # Fit smooth monotonic power ramp: d(t) = d0 + (d1 - d0) * t^gamma
    top_band = all_y <= 0.22
    bot_band = all_y >= 0.78
    d_far = float(np.percentile(all_d[top_band], 28)) if top_band.sum() > 20 else float(np.percentile(all_d, 10))
    d_near = float(np.percentile(all_d[bot_band], 68)) if bot_band.sum() > 20 else float(np.percentile(all_d, 88))
    d_far = float(np.clip(d_far, 0.11, 0.30))
    d_near = float(np.clip(max(d_near, d_far + 0.22), 0.42, 0.86))

    # Add gentle horizontal variation (wide scroll rivers may vary slightly left-to-right)
    base_curve = d_far + (d_near - d_far) * (y_norm ** 1.18)
    plane_1d = np.broadcast_to(base_curve[:, None], (h, w)).astype(np.float32)

    # Smooth low-frequency residual from Marigold inside water (captures bays/peninsulas gently)
    res_map = np.where(water_bin, d_mari - plane_1d, 0.0).astype(np.float32)
    wt_map = water_bin.astype(np.float32)
    sigma_res = max(32.0, min(h, w) * 0.10)
    smooth_res = cv2.GaussianBlur(res_map, (0, 0), sigma_res) / np.maximum(
        cv2.GaussianBlur(wt_map, (0, 0), sigma_res), 1e-3
    )
    smooth_res = np.clip(smooth_res, -0.07, 0.07)
    water_surface = np.clip(plane_1d + 0.55 * smooth_res, 0.08, 0.90).astype(np.float32)

    # Enforce strict vertical monotonicity along every column inside water so water NEVER ripples backwards!
    for y in range(max(1, y_top), min(h, y_bot + 1)):
        water_surface[y] = np.maximum(water_surface[y], water_surface[y - 1] - 0.0002)

    return water_surface, water_bin.astype(np.float32)


def apply_v8_painting_priors(
    d_mari: np.ndarray,
    d_da3_macro: np.ndarray,
    rgb: np.ndarray,
    sem: np.ndarray,
    border_mask: np.ndarray,
    layout: str = "standard",
) -> Tuple[np.ndarray, Dict]:
    """
    Combines clean Marigold + terrain-masked DA3 with Chinese painting structural priors:
      - Sky + floating seals/calligraphy lock
      - Contrast-aware continuous distant mist / far mountain recession
      - Smooth monotonic shoreline-anchored water surface
      - Ground-contact & occlusion-verified tree anchoring (zero false spots on far peaks!)
      - Coherent pavilion / bridge / boat / village prominence
      - Mounting border neutralization
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    sky_hard, top_cloud, valley_cloud = _build_sky_and_seal_mask(rgb, sem, border_mask)
    solid_terrain = np.isin(sem, SOLID_TERRAIN_IDS) & (~border_mask) & (~sky_hard)
    arch_guard = np.isin(sem, DA3_ARCH_GUARD_IDS) & (~border_mask) & (~sky_hard)

    # 1. Domain-Selective Backbone Fusion:
    #    - Inside solid terrain: Marigold + Masked DA3 (crisp mountain ridges)
    #    - Architectural structures: 100% Marigold (small DA3 checkpoints bias roofs/bridges)
    #    - On sky / clouds / open water: 100% Marigold (zero DA3 aged-silk wall bias!)
    terrain_w = cv2.GaussianBlur((solid_terrain & (~arch_guard)).astype(np.float32), (0, 0), 3.0)
    da3_w = 0.56 if layout == "tall-scroll" else 0.48
    d = d_mari * (1.0 - da3_w * terrain_w) + d_da3_macro * (da3_w * terrain_w)

    # Rescale non-sky/non-border painted region cleanly across [0.10, 0.98]
    painted = (~sky_hard) & (~top_cloud) & (~border_mask)
    if painted.sum() > 512:
        p_lo, p_hi = np.percentile(d[painted], [1.5, 99.0])
        d_norm = np.clip((d - float(p_lo)) / max(float(p_hi - p_lo), 1e-4), 0.0, 1.0)
        # Tall hanging scrolls (Gao-Yuan "高远" monumental peaks): gently expand mid-far recession
        # if Marigold pushed the huge main mountain too close (median > 0.50)
        if layout == "tall-scroll" and float(np.median(d_norm[painted])) > 0.50:
            d_norm = np.power(d_norm, 1.38)
        d = 0.10 + 0.88 * d_norm

    # 2. Clean Sky + Smooth Atmospheric Distant-Mist Recession inside top_cloud!
    #    - On tall-scroll (monumental peak against empty sky silk, e.g. Zaochun / Xishan): lock top_cloud
    #      cleanly to sky (0.015) so silk aging stains & calligraphy ink NEVER create blue smudges!
    #    - On wide-scroll/standard: replace locked seals/sky_hard with silk color BEFORE blurring so
    #      seals never bleed, and retain gentle continuous far-hill recession near the horizon!
    if top_cloud.sum() > 64:
        is_portrait_scroll = layout == "tall-scroll" or (w / float(h) < 1.05)
        if is_portrait_scroll:
            tc_soft = guided_filter(gray, cv2.GaussianBlur(top_cloud.astype(np.float32), (0, 0), 2.0), radius=5, eps=1.2e-3)
            tc_soft = np.clip(tc_soft, 0.0, 1.0)
            d = d * (1.0 - 0.96 * tc_soft) + 0.015 * (0.96 * tc_soft)
        else:
            silk_ref_mask = sky_hard if sky_hard.sum() > 200 else (top_cloud & (np.arange(h)[:, None] < int(0.18 * h)))
            col_lab = np.zeros((w, 3), dtype=np.float32)
            global_silk = (
                np.median(lab[silk_ref_mask], axis=0)
                if silk_ref_mask.sum() > 30
                else np.median(lab[: max(8, h // 10)], axis=(0, 1))
            )
            for c in range(3):
                num = (lab[:, :, c] * silk_ref_mask).sum(axis=0)
                den = silk_ref_mask.sum(axis=0)
                col_v = np.where(den > 4, num / np.maximum(den, 1), global_silk[c]).astype(np.float32)
                col_lab[:, c] = cv2.GaussianBlur(col_v[None, :], (0, 0), max(20.0, w * 0.035))[0]

            # Replace locked sky/seals with clean column silk before smoothing so seals never bleed!
            lab_clean = np.where(sky_hard[..., None], col_lab[None, :, :], lab).astype(np.float32)
            lab_s = cv2.GaussianBlur(lab_clean, (0, 0), 9.0)
            delta_e = np.linalg.norm(lab_s - col_lab[None, :, :], axis=2)

            below_painted = np.isin(sem, [ID_MOUNTAIN, ID_RIVER, ID_ROCK, ID_GRASS]).astype(np.uint8)
            dist_to_paint = cv2.distanceTransform(1 - below_painted, cv2.DIST_L2, 5)
            horizon_band = np.exp(-((dist_to_paint / max(22.0, h * 0.085)) ** 2)).astype(np.float32)

            paint_presence = np.clip((delta_e - 9.0) / 16.0, 0.0, 1.0) * horizon_band
            paint_presence = cv2.GaussianBlur(paint_presence, (0, 0), 6.0)
            far_hill_d = 0.015 + paint_presence * 0.12

            tc_soft = guided_filter(gray, cv2.GaussianBlur(top_cloud.astype(np.float32), (0, 0), 2.5), radius=5, eps=1.2e-3)
            tc_soft = np.clip(tc_soft, 0.0, 1.0)
            d = d * (1.0 - tc_soft) + far_hill_d * tc_soft

    # 3. True Sky & Floating Collector Seals/Calligraphy Lock (0.015)
    if sky_hard.sum() > 64:
        sky_soft = guided_filter(gray, cv2.GaussianBlur(sky_hard.astype(np.float32), (0, 0), 1.4), radius=4, eps=1.0e-3)
        sky_soft = np.clip(sky_soft, 0.0, 1.0)
        d = d * (1.0 - 0.96 * sky_soft) + 0.015 * (0.96 * sky_soft)

    # 4. Interior Valley Mist Recession (separates distant towering peaks behind mist chasms, e.g. Xishan)
    if valley_cloud.sum() > 64:
        vc_soft = guided_filter(gray, cv2.GaussianBlur(valley_cloud.astype(np.float32), (0, 0), 3.0), radius=7, eps=3e-3)
        vc_soft = np.clip(vc_soft, 0.0, 1.0)
        vc_target = np.minimum(d, 0.22)
        d = d * (1.0 - 0.52 * vc_soft) + vc_target * (0.52 * vc_soft)

    # 5. Smooth Monotonic Shoreline-Anchored Water Basin Surface (ID_RIVER)
    water_surface, water_bin = _fit_smooth_monotonic_water_plane(d, d_mari, sem, border_mask, sky_hard)
    if float(water_bin.mean()) > 0.004:
        w_soft = guided_filter(gray, cv2.GaussianBlur(water_bin, (0, 0), 2.0), radius=5, eps=1.5e-3)
        w_soft = np.clip(w_soft, 0.0, 1.0)
        # Protect bridges/boats/trees/buildings sitting ON/OVER water from being pulled down by water!
        over_water = np.isin(sem, [ID_BRIDGE, ID_BOAT, ID_TREES, ID_BUILDING, ID_PERSON]).astype(np.float32)
        over_water = cv2.dilate(over_water, np.ones((5, 5), np.uint8))
        w_soft = w_soft * (1.0 - over_water)
        d = d * (1.0 - 0.80 * w_soft) + water_surface * (0.80 * w_soft)

    # 6. Occlusion-Verified Ground-Contact Tree Anchoring (ZERO false pop-out on far peaks!)
    tree_mask = (sem == ID_TREES) & (~border_mask) & (~sky_hard)
    trees_anchored = 0
    if float(tree_mask.mean()) > 0.0015:
        closed = cv2.morphologyEx(tree_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num_cc, cc, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        min_px = max(36, int(0.00025 * h * w))
        d_tree = d.copy()
        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
            bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            inst = (cc[y0 : y0 + bh, x0 : x0 + bw] == cid) & tree_mask[y0 : y0 + bh, x0 : x0 + bw]
            if inst.sum() < min_px:
                continue

            # Root zone = bottom 20% + thin ground strip directly beneath tree base
            root_h = max(3, int(round(bh * 0.20)))
            rmask = np.zeros_like(inst, dtype=bool)
            rmask[bh - root_h :, :] = inst[bh - root_h :, :]
            if rmask.sum() < 8:
                rmask = inst
            patch_d = d[y0 : y0 + bh, x0 : x0 + bw]
            root_d = float(np.percentile(patch_d[rmask], 70))

            yb1 = min(h, y0 + bh + max(4, int(0.015 * h)))
            if yb1 > y0 + bh:
                below_sem = sem[y0 + bh : yb1, x0 : x0 + bw]
                below_d = d[y0 + bh : yb1, x0 : x0 + bw]
                ground_below = np.isin(below_sem, [ID_ROCK, ID_GRASS, ID_MOUNTAIN, ID_RIVER, ID_BUILDING])
                if ground_below.sum() > 8:
                    root_d = max(root_d, float(np.percentile(below_d[ground_below], 65)))

            # Check what sits directly behind/around the UPPER canopy of this tree!
            px0, py0 = max(0, x0 - 12), max(0, y0 - 12)
            px1, py1 = min(w, x0 + bw + 12), min(h, y0 + bh + 6)
            sub_inst = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
            sub_inst[y0 - py0 : y0 - py0 + bh, x0 - px0 : x0 - px0 + bw] = inst.astype(np.uint8)
            ring = (cv2.dilate(sub_inst, np.ones((19, 19), np.uint8)) > 0) & (sub_inst == 0)
            ring_sem = sem[py0:py1, px0:px1][ring]
            ring_d = d[py0:py1, px0:px1][ring]
            open_bg_frac = float(np.isin(ring_sem, [ID_SKY, ID_CLOUDS, ID_RIVER]).mean()) if ring.sum() > 12 else 0.0
            mtn_ring_frac = float((ring_sem == ID_MOUNTAIN).mean()) if ring.sum() > 12 else 0.0
            bg_behind_frac = float(
                (np.isin(ring_sem, [ID_SKY, ID_CLOUDS, ID_RIVER]) | (ring_d < root_d - 0.11)).mean()
            ) if ring.sum() > 12 else 0.0

            # CRITICAL GUARD 1: On tall hanging scrolls (e.g. Xishan), ignore small CLPD tree spots
            # sitting high up on the distant monumental cliff face (y < 48% and surrounded by mountain!)
            if layout == "tall-scroll" and (y0 + bh) < int(0.50 * h) and mtn_ring_frac > 0.55:
                continue
            # CRITICAL GUARD 2: If this "tree" is just foliage texture embedded inside a mountain slope
            # (not standing in front of sky/mist/river or clearly farther background), DO NOT pop it!
            if open_bg_frac < 0.08 and bg_behind_frac < 0.22 and (root_d - float(np.median(patch_d[inst]))) < 0.075:
                continue

            # Gentle natural canopy anchoring with subtle intra-canopy relief
            inst_med = float(np.median(patch_d[inst]))
            relief = np.clip(patch_d[inst] - inst_med, -0.04, 0.05)
            margin = 0.032 if bg_behind_frac > 0.25 else 0.018
            target = np.clip(root_d + margin + 0.40 * relief, 0.06, 0.98)
            lifted = np.maximum(patch_d[inst], target)
            patch_out = d_tree[y0 : y0 + bh, x0 : x0 + bw]
            patch_out[inst] = 0.20 * patch_d[inst] + 0.80 * lifted
            trees_anchored += 1
        d = d_tree

    # 7. Coherent Architecture / Bridge / Boat / Figure Prominence
    arch_mask = np.isin(sem, [ID_BUILDING, ID_BRIDGE, ID_BOAT, ID_PERSON]) & (~border_mask) & (~sky_hard)
    arch_count = 0
    if float(arch_mask.mean()) > 0.0004:
        closed = cv2.morphologyEx(arch_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num_cc, cc, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        min_px = max(24, int(0.00012 * h * w))
        d_arch = d.copy()
        for cid in range(1, num_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < min_px:
                continue
            x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
            bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
            inst = (cc[y0 : y0 + bh, x0 : x0 + bw] == cid) & arch_mask[y0 : y0 + bh, x0 : x0 + bw]
            if inst.sum() < min_px:
                continue
            patch_d = d[y0 : y0 + bh, x0 : x0 + bw]
            base_h = max(3, int(round(bh * 0.28)))
            bmask = np.zeros_like(inst, dtype=bool)
            bmask[bh - base_h :, :] = inst[bh - base_h :, :]
            base_d = float(np.percentile(patch_d[bmask], 72)) if bmask.sum() >= 6 else float(np.median(patch_d[inst]))

            # If structure touches/crosses water (bridge, boat, waterside pavilion), step cleanly in front!
            px0, py0 = max(0, x0 - 8), max(0, y0 - 8)
            px1, py1 = min(w, x0 + bw + 8), min(h, y0 + bh + 8)
            near_water = (sem[py0:py1, px0:px1] == ID_RIVER).mean() > 0.12
            step = 0.055 if near_water else 0.035

            inst_med = float(np.median(patch_d[inst]))
            relief = np.clip(patch_d[inst] - inst_med, -0.025, 0.03)
            target = np.clip(max(base_d, inst_med) + step + 0.45 * relief, 0.12, 0.98)
            patch_out = d_arch[y0 : y0 + bh, x0 : x0 + bw]
            patch_out[inst] = 0.18 * patch_d[inst] + 0.82 * target
            arch_count += 1
        d = d_arch

    # 8. Neutralize outer mounting border (e.g. Shen Zhou white paper border -> seamless edge depth, zero bright glow!)
    if border_mask.any():
        # Nearest-neighbor fill from valid non-border painting pixels, then smooth heavily
        _, idx = cv2.distanceTransformWithLabels(
            border_mask.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        valid_coords = np.argwhere(~border_mask)
        if valid_coords.size > 0:
            # Simpler & exact: Telea inpaint on float depth
            d_u8 = np.clip(d * 255.0, 0, 255).astype(np.uint8)
            d_fill = cv2.inpaint(d_u8, border_mask.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
            d_fill = cv2.GaussianBlur(d_fill, (0, 0), 5.0)
            # Top mounting strip aligns with sky (0.015), sides/bottom smoothly continue painting edge
            d = np.where(border_mask, d_fill, d)

    d = np.clip(d, 0.0, 1.0).astype(np.float32)
    return d, {
        "sky_hard_frac": round(float(sky_hard.mean()), 4),
        "top_cloud_frac": round(float(top_cloud.mean()), 4),
        "water_frac": round(float(water_bin.mean()), 4),
        "border_frac": round(float(border_mask.mean()), 4),
        "trees_anchored": trees_anchored,
        "arch_count": arch_count,
    }


# ---------------------------------------------------------------------------
# Stage 1E: CUDA Joint-Color Bilateral Edge-Snapping Refinement at Native Ref Res
# ---------------------------------------------------------------------------

def refine_depth_edge_snap_cuda(
    depth_ref: np.ndarray,
    rgb_ref: np.ndarray,
    sky_mask_ref: np.ndarray,
    radius: int = 6,
    sigma_space: float = 4.5,
    sigma_color: float = 11.0,
    sigma_depth: float = 0.22,
    device: str = "cuda",
) -> np.ndarray:
    """
    Fast tiled CUDA Joint-Color/Depth Bilateral Filter at native ref resolution (~5-6 Mpx).
    - Inside continuous surfaces (water, gradual mist, smooth mountain slopes): smooths cleanly.
    - Across real painting silhouettes (high Lab color jump + depth jump): snaps the depth
      discontinuity sharply to the exact 1-pixel ink/pigment boundary!
    """
    h, w = depth_ref.shape[:2]
    lab = cv2.cvtColor(rgb_ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    # Build spatial Gaussian offsets (strided by 1 for radius<=6 -> (2r+1)^2 = 169 taps, super crisp)
    # Process in vertical/horizontal tiles to stay well under 400 MB VRAM!
    tile_s = 768
    pad = radius
    out = np.zeros((h, w), dtype=np.float32)

    dy_list = list(range(-radius, radius + 1))
    dx_list = list(range(-radius, radius + 1))
    inv_2ss = 1.0 / (2.0 * sigma_space * sigma_space)
    inv_2sc = 1.0 / (2.0 * sigma_color * sigma_color)
    inv_2sd = 1.0 / (2.0 * sigma_depth * sigma_depth)

    with torch.inference_mode():
        for y0 in range(0, h, tile_s):
            y1 = min(h, y0 + tile_s)
            py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
            for x0 in range(0, w, tile_s):
                x1 = min(w, x0 + tile_s)
                px0, px1 = max(0, x0 - pad), min(w, x1 + pad)

                d_pad = np.pad(
                    depth_ref[py0:py1, px0:px1],
                    ((pad - (y0 - py0), pad - (py1 - y1)), (pad - (x0 - px0), pad - (px1 - x1))),
                    mode="edge",
                )
                l_pad = np.pad(
                    lab[py0:py1, px0:px1],
                    ((pad - (y0 - py0), pad - (py1 - y1)), (pad - (x0 - px0), pad - (px1 - x1)), (0, 0)),
                    mode="edge",
                )
                th, tw = y1 - y0, x1 - x0
                dt = torch.from_numpy(d_pad).to(dev)
                lt = torch.from_numpy(l_pad).to(dev)

                d_c = dt[pad : pad + th, pad : pad + tw]
                l_c = lt[pad : pad + th, pad : pad + tw]

                num = torch.zeros_like(d_c)
                den = torch.zeros_like(d_c)

                for dy in dy_list:
                    r_y = pad + dy
                    for dx in dx_list:
                        r2 = dx * dx + dy * dy
                        if r2 > radius * radius:
                            continue
                        w_sp = float(np.exp(-r2 * inv_2ss))
                        r_x = pad + dx
                        d_n = dt[r_y : r_y + th, r_x : r_x + tw]
                        l_n = lt[r_y : r_y + th, r_x : r_x + tw]
                        dl = l_n - l_c
                        c2 = dl[..., 0] * dl[..., 0] + 1.35 * (dl[..., 1] * dl[..., 1] + dl[..., 2] * dl[..., 2])
                        dd = d_n - d_c
                        wt = w_sp * torch.exp(-c2 * inv_2sc - (dd * dd) * inv_2sd)
                        num.add_(wt * d_n)
                        den.add_(wt)

                out[y0:y1, x0:x1] = (num / torch.clamp(den, min=1e-6)).cpu().numpy()

    # Keep hard sky clean at 0.015
    if sky_mask_ref.any():
        sky_f = cv2.GaussianBlur(sky_mask_ref.astype(np.float32), (0, 0), 1.0)
        out = np.where(sky_f > 0.65, np.minimum(out, 0.025), out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def refine_fine_ink_branches(
    depth_ref: np.ndarray,
    rgb_ref: np.ndarray,
    sem_ref: np.ndarray,
) -> np.ndarray:
    """
    1-pixel dark-ink matting refinement for delicate overhanging willow/pine branches
    and bridge/pavilion outlines against bright paper/river backgrounds.
    Prevents a thick boxy depth halo around wispy twigs!
    """
    h, w = depth_ref.shape[:2]
    tree_or_bridge = np.isin(sem_ref, [ID_TREES, ID_BRIDGE])
    if float(tree_or_bridge.mean()) < 0.001:
        return depth_ref

    gray = cv2.cvtColor(rgb_ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Detect thin canopy/branch regions adjacent to bright river/sky/clouds
    bg_open = np.isin(sem_ref, [ID_RIVER, ID_SKY, ID_CLOUDS]).astype(np.uint8)
    near_open = cv2.dilate(bg_open, np.ones((25, 25), np.uint8)) > 0
    overhang = tree_or_bridge & near_open
    if overhang.sum() < 200:
        return depth_ref

    # Estimate local bright background luminance & background depth smoothly from open pixels
    bg_f = bg_open.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(bg_f, (0, 0), 14.0), 1e-3)
    bg_luma = cv2.GaussianBlur(gray * bg_f, (0, 0), 14.0) / den
    bg_depth = cv2.GaussianBlur(depth_ref * bg_f, (0, 0), 14.0) / den

    # Inside overhang: dark ink strokes (gray < bg_luma - 0.045) keep foreground branch depth;
    # bright paper/water gaps peeking BETWEEN willow leaves drop back cleanly to bg_depth!
    ink_alpha = np.clip((bg_luma - gray - 0.025) / 0.085, 0.0, 1.0)
    # Dilate ink strokes by 1px so ultra-fine 1px branches stay solid
    ink_alpha = cv2.dilate(ink_alpha, np.ones((3, 3), np.uint8))
    # Only apply where foreground depth is meaningfully closer than open background behind it
    is_in_front = overhang & (depth_ref > bg_depth + 0.09)
    out = depth_ref.copy()
    out[is_in_front] = bg_depth[is_in_front] + (depth_ref[is_in_front] - bg_depth[is_in_front]) * ink_alpha[is_in_front]
    return out.astype(np.float32)


def build_tree_ink_support(
    rgb: np.ndarray,
    sem: np.ndarray,
    close_r: int = 6,
    fringe_r: int = 10,
    ink_delta: float = 0.045,
) -> np.ndarray:
    """CLPD tree mask plus nearby dark ink fringe (needles/twigs missed by the semantic parser)."""
    raw = sem == ID_TREES
    if not raw.any():
        return np.zeros(raw.shape, dtype=bool)
    if fringe_r > 0:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fringe_r) + 1, 2 * int(fringe_r) + 1))
        local_bg = cv2.GaussianBlur(cv2.dilate(gray, kf), (0, 0), max(2.0, fringe_r * 0.5))
        dark = (local_bg - gray) > float(ink_delta)
    else:
        dark = None
    if close_r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(close_r) + 1, 2 * int(close_r) + 1))
        closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    else:
        closed = raw
    support = raw.copy()
    if dark is not None:
        near = cv2.distanceTransform((~closed).astype(np.uint8), cv2.DIST_L2, 5) <= float(fringe_r)
        support |= near & dark
    return support


def stabilize_foliage_depth(
    depth_ref: np.ndarray,
    rgb_ref: np.ndarray,
    sem_ref: np.ndarray,
    label_map: np.ndarray | None = None,
    close_r: int = 6,
    fringe_r: int = 10,
    ink_delta: float = 0.045,
    smooth_sigma: float = 9.0,
    layer_radius: int = 20,
) -> Tuple[np.ndarray, Dict]:
    """Flatten per-needle depth jitter inside tree canopies while keeping a gentle canopy gradient.
    When label_map is provided, the flattened support also covers enclosed tree holes and same-layer
    pixels near the tree footprint so locked tree layers have no sharp internal depth cliffs."""
    raw = sem_ref == ID_TREES
    if not raw.any():
        return depth_ref.copy(), {"tree_px": 0, "comps": 0, "before_lap": 0.0, "after_lap": 0.0}
    h, w = raw.shape
    if close_r > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(close_r) + 1, 2 * int(close_r) + 1))
        closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    else:
        closed = raw
    # Fill enclosed gaps inside the closed tree silhouette.
    n_inv, cc_inv, _, _ = cv2.connectedComponentsWithStats((~closed).astype(np.uint8), connectivity=4)
    border_ids = set(np.unique(np.concatenate([cc_inv[0, :], cc_inv[-1, :], cc_inv[:, 0], cc_inv[:, -1]])).tolist())
    holes = np.zeros((h, w), dtype=bool)
    for hid in range(1, n_inv):
        if hid not in border_ids:
            holes |= cc_inv == hid
    envelope = closed | holes
    dark = None
    if fringe_r > 0:
        gray = cv2.cvtColor(rgb_ref, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fringe_r) + 1, 2 * int(fringe_r) + 1))
        local_bg = cv2.GaussianBlur(cv2.dilate(gray, kf), (0, 0), max(2.0, fringe_r * 0.5))
        dark = (local_bg - gray) > float(ink_delta)
    dist_env = cv2.distanceTransform((~envelope).astype(np.uint8), cv2.DIST_L2, 5)
    fringe = ((dist_env <= float(fringe_r)) & dark) if (dark is not None and fringe_r > 0) else np.zeros_like(raw)
    # Assign every pixel to its nearest CLPD tree component so separate trees never share a depth target.
    _, cc, _, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)
    _, lbl = cv2.distanceTransformWithLabels((~closed).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(closed)
    comp_of_closed = cc[ys, xs]
    idx = np.clip(lbl - 1, 0, len(ys) - 1)
    comp_map = np.where(closed, cc, comp_of_closed[idx])
    if label_map is not None and label_map.shape == raw.shape:
        support = np.zeros((h, w), dtype=bool)
        for cid in np.unique(cc[closed]):
            if int(cid) <= 0:
                continue
            comp_region = comp_map == cid
            tm = raw & comp_region
            vals = label_map[tm] if tm.any() else label_map[closed & comp_region]
            if vals.size == 0:
                continue
            target = int(np.bincount(vals.astype(np.int32)).argmax())
            near_zone = (dist_env <= float(layer_radius)) & comp_region & (label_map == target)
            support |= comp_region & (envelope | fringe | near_zone) & (label_map == target)
    else:
        support = envelope | fringe
    if int(support.sum()) < 128:
        return depth_ref.copy(), {"tree_px": int(support.sum()), "comps": 0, "before_lap": 0.0, "after_lap": 0.0}

    out = depth_ref.astype(np.float32).copy()
    inner = cv2.erode(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lap_before = np.abs(cv2.Laplacian(out, cv2.CV_32F, ksize=1))
    total_px = 0
    comps = 0
    pad = int(np.ceil(3.0 * float(smooth_sigma)))
    for cid in np.unique(comp_map[support]):
        if int(cid) <= 0:
            continue
        m = support & (comp_map == cid)
        if int(m.sum()) < 64:
            continue
        my, mx = np.nonzero(m)
        y0, y1 = max(0, int(my.min()) - pad), min(h, int(my.max()) + pad + 1)
        x0, x1 = max(0, int(mx.min()) - pad), min(w, int(mx.max()) + pad + 1)
        sub_m = m[y0:y1, x0:x1].astype(np.float32)
        sub_d = out[y0:y1, x0:x1]
        num = cv2.GaussianBlur(sub_d * sub_m, (0, 0), float(smooth_sigma))
        den = cv2.GaussianBlur(sub_m, (0, 0), float(smooth_sigma))
        smooth = num / np.maximum(den, 1e-5)
        tree_core = raw & (comp_map == cid)
        if int(tree_core.sum()) < 32:
            tree_core = closed & (comp_map == cid)
        med = float(np.median(out[tree_core]))
        delta = np.clip(smooth - med, -0.06, 0.06)
        flat = med + 0.35 * delta
        sub_d[sub_m > 0.5] = flat[sub_m > 0.5]
        total_px += int(m.sum())
        comps += 1
    lap_after = np.abs(cv2.Laplacian(out, cv2.CV_32F, ksize=1))
    measure = inner if int(inner.sum()) >= 64 else support
    info = {
        "tree_px": int(total_px),
        "comps": int(comps),
        "smooth_sigma": float(smooth_sigma),
        "layer_radius": int(layer_radius),
        "label_aware": bool(label_map is not None and label_map.shape == raw.shape),
        "before_lap": round(float(lap_before[measure].mean()), 5),
        "after_lap": round(float(lap_after[measure].mean()), 5),
    }
    return np.clip(out, 0.0, 1.0).astype(np.float32), info


def stabilize_foreground_depth(
    depth_ref: np.ndarray,
    labels_ref: np.ndarray,
    sem_ref: np.ndarray,
    sigma: float = 6.0,
) -> Tuple[np.ndarray, Dict]:
    """Smooth the entire near layer depth field so fringe pixels (cloud/background classes at object
    borders) never form depth cliffs against foreground rocks/plants."""
    near_label = int(labels_ref.max())
    mask = labels_ref == near_label
    out = depth_ref.astype(np.float32).copy()
    if int(mask.sum()) < 256:
        return out, {"mask_px": int(mask.sum()), "sigma": float(sigma)}
    near_med = float(np.median(out[mask]))
    low_outlier = mask & (out < near_med - 0.22)
    if low_outlier.any():
        # Enclosed background pockets merged into the near layer must inherit foreground depth,
        # otherwise their far depth creates mesh tears / parallax spikes in the frontend.
        out[low_outlier] = near_med
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(out * m, (0, 0), float(sigma))
    den = cv2.GaussianBlur(m, (0, 0), float(sigma))
    smooth = num / np.maximum(den, 1e-5)
    out[mask] = smooth[mask]
    return np.clip(out, 0.0, 1.0).astype(np.float32), {
        "mask_px": int(mask.sum()),
        "sigma": float(sigma),
        "outlier_px": int(low_outlier.sum()),
    }


# ---------------------------------------------------------------------------
# Full Stage 1 Entry Point
# ---------------------------------------------------------------------------

def run_depth_engine(
    full_rgb: np.ndarray,
    cfg: PipelineConfig,
    cache_dir=None,
    reuse_cached_models: bool = True,
) -> Dict:
    """
    Executes the complete v8 painting-grade depth engine on `full_rgb`.
    Returns dict with `depth_ref`, `depth_work`, `sem_work`, `border_mask_work`,
    `sky_hard_work`, `ref_rgb`, `work_rgb`, `layout`, `timings`, `meta`.
    """
    from pathlib import Path

    t_total = time.perf_counter()
    fh, fw = full_rgb.shape[:2]
    layout = detect_layout(fw, fh)
    ww, wh = compute_work_size(fw, fh, layout)
    rw, rh = compute_ref_size(fw, fh)

    work_rgb = cv2.resize(full_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
    ref_rgb = cv2.resize(full_rgb, (rw, rh), interpolation=cv2.INTER_AREA)

    cdir = Path(cache_dir) if cache_dir is not None else None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)

    timings: Dict[str, float] = {}

    # 1. Clean Marigold Global Depth
    mari_p = cdir / "v8_marigold.npy" if cdir else None
    if reuse_cached_models and mari_p and mari_p.exists():
        d_mari = np.load(mari_p)
        if d_mari.shape != (wh, ww):
            d_mari = cv2.resize(d_mari, (ww, wh), interpolation=cv2.INTER_CUBIC)
        timings["marigold_s"] = 0.0
    else:
        d_mari, timings["marigold_s"] = estimate_clean_marigold(work_rgb, cfg, layout=layout)
        if mari_p:
            np.save(mari_p, d_mari)

    # 2. CLPD SegFormer-B5 Semantics
    sem_p = cdir / "sem.npy" if cdir else None
    if reuse_cached_models and sem_p and sem_p.exists():
        sem = np.load(sem_p)
        if sem.shape != (wh, ww):
            sem = cv2.resize(sem, (ww, wh), interpolation=cv2.INTER_NEAREST)
        timings["clpd_s"] = 0.0
    else:
        sem, clpd_meta = predict_clpd_semantics(work_rgb, cfg)
        timings["clpd_s"] = clpd_meta["elapsed_s"]
        if sem_p:
            np.save(sem_p, sem)

    # 3. Outer mounting border + solid terrain mask
    border_mask = detect_mounting_border_mask(work_rgb)
    border_mask = refine_border_mask_with_clpd(border_mask, sem)
    sky_hard_pre, top_cloud_pre, _ = _build_sky_and_seal_mask(work_rgb, sem, border_mask)
    if layout == "tall-scroll" or (ww / float(wh) < 1.05):
        sky_hard_pre = sky_hard_pre | top_cloud_pre
    solid_terrain = np.isin(sem, SOLID_TERRAIN_IDS) & (~border_mask) & (~sky_hard_pre)

    # 4. Sky/Water-Masked Multi-Scale DA3 (default DA3-Small)
    da3_m_p = cdir / "v8_da3_macro.npy" if cdir else None
    da3_h_p = cdir / "v8_da3_hf_ref.npy" if cdir else None
    if reuse_cached_models and da3_m_p and da3_h_p and da3_m_p.exists() and da3_h_p.exists():
        d_da3_macro = np.load(da3_m_p)
        d_da3_hf_ref = np.load(da3_h_p)
        if d_da3_macro.shape != (wh, ww):
            d_da3_macro = cv2.resize(d_da3_macro, (ww, wh), interpolation=cv2.INTER_CUBIC)
        if d_da3_hf_ref.shape != (rh, rw):
            d_da3_hf_ref = cv2.resize(d_da3_hf_ref, (rw, rh), interpolation=cv2.INTER_CUBIC)
        da3_meta = {"cached": True}
        timings["da3_multiscale_s"] = 0.0
    else:
        d_da3_macro, d_da3_hf_ref, da3_meta = estimate_masked_da3_multiscale(
            work_rgb, ref_rgb, d_mari, solid_terrain, cfg, layout=layout
        )
        timings["da3_multiscale_s"] = da3_meta["elapsed_s"]
        if da3_m_p and da3_h_p:
            np.save(da3_m_p, d_da3_macro)
            np.save(da3_h_p, d_da3_hf_ref)

    # 5. Painting-Domain Structural & Atmospheric Priors
    t_pr = time.perf_counter()
    d_struct_work, prior_meta = apply_v8_painting_priors(
        d_mari, d_da3_macro, work_rgb, sem, border_mask, layout=layout
    )
    timings["priors_s"] = round(time.perf_counter() - t_pr, 3)

    # 6. Inject High-Res Native DA3 Terrain Detail + Fine Ink Branch Matting + GPU Joint Bilateral Edge-Snapping!
    t_ref = time.perf_counter()
    d_ref = cv2.resize(d_struct_work, (rw, rh), interpolation=cv2.INTER_CUBIC)
    sem_ref = cv2.resize(sem, (rw, rh), interpolation=cv2.INTER_NEAREST)
    border_ref = cv2.resize(border_mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    sky_ref = cv2.resize(sky_hard_pre.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

    arch_ref = np.isin(sem_ref, DA3_ARCH_GUARD_IDS) & (~border_ref) & (~sky_ref)
    terrain_ref_w = cv2.GaussianBlur(
        (np.isin(sem_ref, SOLID_TERRAIN_IDS) & (~arch_ref) & (~border_ref) & (~sky_ref)).astype(np.float32), (0, 0), 4.0
    )
    # Inject crisp native-res ridge & boulder micro-relief ONLY on solid terrain
    d_ref = np.clip(d_ref + 0.50 * d_da3_hf_ref * terrain_ref_w, 0.0, 1.0).astype(np.float32)

    # 1px dark-ink matting on delicate overhanging willow/pine branches over water/sky
    d_ref = refine_fine_ink_branches(d_ref, ref_rgb, sem_ref)

    # GPU Joint-Color Bilateral Edge Snapping (2 passes: medium radius 6 + crisp radius 3)
    d_ref = refine_depth_edge_snap_cuda(
        d_ref, ref_rgb, sky_ref, radius=6, sigma_space=4.5, sigma_color=10.5, sigma_depth=0.22, device=cfg.device
    )
    d_ref = refine_depth_edge_snap_cuda(
        d_ref, ref_rgb, sky_ref, radius=3, sigma_space=2.2, sigma_color=7.5, sigma_depth=0.14, device=cfg.device
    )
    # Final robust stretch on non-sky terrain so dynamic range stays full [0.015 .. 0.99]
    non_sky_ref = (~sky_ref) & (~border_ref)
    if non_sky_ref.sum() > 1000:
        p_hi = float(np.percentile(d_ref[non_sky_ref], 99.6))
        if p_hi > 0.3:
            d_ref = np.clip(d_ref / max(p_hi, 0.75) * 0.985, 0.0, 1.0).astype(np.float32)
            d_ref = np.where(sky_ref, np.minimum(d_ref, 0.018), d_ref).astype(np.float32)

    timings["edge_snap_s"] = round(time.perf_counter() - t_ref, 3)
    timings["stage1_total_s"] = round(time.perf_counter() - t_total, 2)

    d_work_final = cv2.resize(d_ref, (ww, wh), interpolation=cv2.INTER_AREA)
    if cdir is not None:
        np.save(cdir / "v8_depth_ref.npy", d_ref)
        np.save(cdir / "v8_depth_work.npy", d_work_final)

    return {
        "depth_ref": d_ref,
        "depth_work": d_work_final,
        "depth_marigold_work": d_mari,
        "sem_work": sem,
        "sem_ref": sem_ref,
        "border_mask_work": border_mask,
        "sky_hard_work": sky_hard_pre,
        "sky_hard_ref": sky_ref,
        "work_rgb": work_rgb,
        "ref_rgb": ref_rgb,
        "layout": layout,
        "timings": timings,
        "meta": {"da3": da3_meta, "priors": prior_meta, "work": [ww, wh], "ref": [rw, rh]},
    }

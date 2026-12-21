from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy import ndimage



@dataclass
class DepthResult:
    """Standardized output contract returned by every decoupled depth estimation function."""

    method_id: str          # "m1_vit" | "m2_depthpro" | "m3_semantic" | "fused"
    label: str              # Human-readable method name
    depth: np.ndarray       # float32 [0..1], 1=nearest foreground, 0=farthest background
    raw_depth: np.ndarray   # float32 [0..1] prior to Guofeng post-optimization
    top_sky_mask: np.ndarray  # uint8 (0/1) top-connected silk sky mask
    model_name: str
    elapsed_s: float
    meta: Dict = field(default_factory=dict)


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    ksize = 2 * radius + 1
    return cv2.boxFilter(img, ddepth=-1, ksize=(ksize, ksize), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 5e-4) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter."""
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    mean_I = _box_filter(guide, radius)
    mean_p = _box_filter(src, radius)
    corr_I = _box_filter(guide * guide, radius)
    corr_Ip = _box_filter(guide * src, radius)
    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return (_box_filter(a, radius) * guide + _box_filter(b, radius)).astype(np.float32)


def cosine_window_1d(length: int, fade_left: int, fade_right: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if fade_left > 0:
        t = np.linspace(0.0, np.pi, fade_left, dtype=np.float32)
        w[:fade_left] = 0.5 * (1.0 - np.cos(t))
    if fade_right > 0:
        t = np.linspace(0.0, np.pi, fade_right, dtype=np.float32)
        w[-fade_right:] = 0.5 * (1.0 + np.cos(t))
    return np.maximum(w, 1e-3)


def cosine_window_2d(h: int, w: int, fl: int, fr: int, ft: int, fb: int) -> np.ndarray:
    return (cosine_window_1d(h, ft, fb)[:, None] * cosine_window_1d(w, fl, fr)[None, :]).astype(np.float32)




def normalize_robust(d: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    arr = d.astype(np.float32)
    p_lo, p_hi = np.percentile(arr, [lo_pct, hi_pct])
    return np.clip((arr - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)


def detect_silk_or_paper_mask(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adaptive silk/xuan-paper blank-space detector with hole-filled top sky locking.
    Works on aged golden-brown Song silk AND pale Xuan paper.
    """
    h, w, _ = rgb.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_smooth = _box_filter(np.hypot(gx, gy), max(4, min(h, w) // 160))

    top_h = max(16, int(h * 0.10))
    top_lab = lab[:top_h]
    top_grad = grad_smooth[:top_h]
    grad_thresh = np.percentile(top_grad, 60)
    sky_candidates = (top_grad <= grad_thresh) & (top_lab[..., 1] < 146.0)
    ref_lab = np.median(top_lab[sky_candidates], axis=0) if np.sum(sky_candidates) > 64 else np.median(top_lab.reshape(-1, 3), axis=0)

    dL = (lab[..., 0] - ref_lab[0]) * 0.72
    da = (lab[..., 1] - ref_lab[1]) * 1.45
    db = (lab[..., 2] - ref_lab[2]) * 1.15
    color_dist = np.sqrt(dL * dL + da * da + db * db)

    color_sim = np.clip((28.0 - color_dist) / 18.0, 0.0, 1.0)
    smooth_sim = np.clip((0.105 - grad_smooth) / 0.070, 0.0, 1.0)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    elev_w = np.clip(1.15 - 0.65 * y_norm, 0.35, 1.0)
    blank_mask = np.clip(
        cv2.GaussianBlur((color_sim * smooth_sim * elev_w).astype(np.float32), (0, 0), sigmaX=4.0),
        0.0,
        1.0,
    )

    not_mineral = (lab[..., 2] > ref_lab[2] - 16.0) & (lab[..., 0] > ref_lab[0] - 28.0)
    upper_sky = ((color_sim > 0.22) & (smooth_sim > 0.16) & not_mineral & (y_norm < 0.58)).astype(np.uint8)
    top_strip = (not_mineral & (y_norm < 0.06)).astype(np.uint8)
    upper_sky = np.clip(upper_sky | top_strip, 0, 1)
    upper_sky = cv2.morphologyEx(upper_sky, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    upper_sky = ndimage.binary_fill_holes(upper_sky).astype(np.uint8)

    _, comp_map = cv2.connectedComponents(upper_sky, connectivity=8)
    top_labels = set(np.unique(comp_map[0, :]).tolist()) - {0}
    top_sky_mask = np.isin(comp_map, list(top_labels)).astype(np.uint8)
    top_sky_mask = ndimage.binary_fill_holes(top_sky_mask).astype(np.uint8)
    return blank_mask.astype(np.float32), top_sky_mask




def detect_water_mask(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    mean_g = _box_filter(gray, 7)
    std_g = np.sqrt(np.maximum(_box_filter(gray * gray, 7) - mean_g * mean_g, 0.0))
    smooth = np.clip((0.052 - std_g) / 0.036, 0.0, 1.0)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    water_band = np.clip((y_norm - 0.36) / 0.18, 0.0, 1.0)
    silk_mask, _ = detect_silk_or_paper_mask(rgb)
    cool_muted = np.clip((132.0 - lab[..., 1]) / 16.0, 0.0, 1.0) * np.clip((145.0 - lab[..., 2]) / 24.0, 0.0, 1.0)
    tone = np.maximum(silk_mask * 0.9, cool_muted * 0.85)

    dx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    flat_d = np.clip((0.055 - np.hypot(dx, dy)) / 0.04, 0.0, 1.0)

    water = smooth * water_band * tone * flat_d
    binary = (water > 0.30).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    binary = cv2.morphologyEx(cv2.morphologyEx(binary, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    out = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), sigmaX=5.0) * np.clip(water * 1.5, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def compute_normal_map(depth: np.ndarray, strength: float = 4.6) -> np.ndarray:
    d_smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), sigmaX=0.9)
    dx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3) * strength
    nx, ny, nz = -dx, dy, np.ones_like(d_smooth, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return np.clip(
        np.stack([(nx / norm * 0.5 + 0.5) * 255.0, (ny / norm * 0.5 + 0.5) * 255.0, (nz / norm * 0.5 + 0.5) * 255.0], axis=-1),
        0,
        255,
    ).astype(np.uint8)


def render_ink_depth(depth: np.ndarray) -> np.ndarray:
    paper = np.array([236.0, 228.0, 211.0], dtype=np.float32)
    ink = np.array([26.0, 31.0, 36.0], dtype=np.float32)
    d_curve = np.power(np.clip(depth, 0.0, 1.0), 0.92)[..., None]
    return np.clip(paper * (1.0 - d_curve) + ink * d_curve, 0, 255).astype(np.uint8)


def render_colormap_depth(depth: np.ndarray) -> np.ndarray:
    u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)

from __future__ import annotations

import gc
import logging
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from ..core.config import PipelineConfig

logger = logging.getLogger(__name__)


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    ksize = 2 * radius + 1
    return cv2.boxFilter(img, ddepth=-1, ksize=(ksize, ksize), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 5e-4) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter to snap depth/alpha boundaries onto fine ink strokes."""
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

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return (mean_a * guide + mean_b).astype(np.float32)


def detect_silk_or_paper_mask(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adaptive silk/xuan-paper blank-space detector (自适应古绢/宣纸留白与云雾识别).
    Returns:
      - blank_mask: soft probability [0..1] for all silk/paper sky, mist & calm void areas
      - top_sky_mask: binary uint8 (0/1) mask of smooth sky silk strictly connected to top border
                      (locks ancient folded sky silk cleanly to Layer 0 so zero scraps float!)
    """
    h, w, _ = rgb.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_smooth = _box_filter(grad, max(4, min(h, w) // 160))

    # Sample smooth pixels in top 10% sky band to learn the painting's exact silk/paper Lab tone
    top_h = max(16, int(h * 0.10))
    top_lab = lab[:top_h]
    top_grad = grad_smooth[:top_h]
    grad_thresh = np.percentile(top_grad, 60)
    seal_reject = top_lab[..., 1] < 146.0
    sky_candidates = (top_grad <= grad_thresh) & seal_reject
    if np.sum(sky_candidates) > 64:
        ref_lab = np.median(top_lab[sky_candidates], axis=0)
    else:
        ref_lab = np.median(top_lab.reshape(-1, 3), axis=0)

    dL = (lab[..., 0] - ref_lab[0]) * 0.72
    da = (lab[..., 1] - ref_lab[1]) * 1.45
    db = (lab[..., 2] - ref_lab[2]) * 1.15
    color_dist = np.sqrt(dL * dL + da * da + db * db)

    color_sim = np.clip((28.0 - color_dist) / 18.0, 0.0, 1.0)
    smooth_sim = np.clip((0.105 - grad_smooth) / 0.070, 0.0, 1.0)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    elev_w = np.clip(1.15 - 0.65 * y_norm, 0.35, 1.0)

    blank_mask = np.clip(cv2.GaussianBlur((color_sim * smooth_sim * elev_w).astype(np.float32), (0, 0), sigmaX=4.0), 0.0, 1.0)

    # Top-connected sky silk mask: ONLY components touching y == 0 in upper 58% of painting,
    # with interior holes (ancient silk stains, vertical folds, collector red seals) filled cleanly!
    # Also reject strong blue-green mineral pigments or dark ink peaks so sky hugs ridge crests accurately.
    not_mineral = (lab[..., 2] > ref_lab[2] - 16.0) & (lab[..., 0] > ref_lab[0] - 28.0)
    upper_sky = ((color_sim > 0.22) & (smooth_sim > 0.16) & not_mineral & (y_norm < 0.58)).astype(np.uint8)
    # Include top 6% border stains/creases connected to sky
    top_strip = (not_mineral & (y_norm < 0.06)).astype(np.uint8)
    upper_sky = np.clip(upper_sky | top_strip, 0, 1)
    # Close thin silk creases & fill collector seals/stains completely inside the sky
    upper_sky = cv2.morphologyEx(upper_sky, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    upper_sky = ndimage.binary_fill_holes(upper_sky).astype(np.uint8)

    _, comp_map = cv2.connectedComponents(upper_sky, connectivity=8)
    top_labels = set(np.unique(comp_map[0, :]).tolist()) - {0}
    top_sky_mask = np.isin(comp_map, list(top_labels)).astype(np.uint8)
    # Final fill_holes guarantees ZERO floating dots or stains inside sky
    top_sky_mask = ndimage.binary_fill_holes(top_sky_mask).astype(np.uint8)
    return blank_mask.astype(np.float32), top_sky_mask


def detect_water_mask(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Detect calm water basins (江面/烟波) for subtle GLSL ripple reflections."""
    h, w = depth.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    mean_g = _box_filter(gray, 7)
    mean_g2 = _box_filter(gray * gray, 7)
    std_g = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))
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
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    out = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), sigmaX=5.0) * np.clip(water * 1.5, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def optimize_guofeng_depth(
    rgb: np.ndarray,
    raw_depth: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chinese landscape painting depth optimization (v2.5):
      1. Preserve fine-scale PatchFusion detail (tiny villages, bridges, pavilions, pines)
      2. Lock top-connected silk sky strictly to flat far background (zero floating scraps)
      3. Three-distances ("三远法") gentle vertical macro prior
      4. Non-linear mid/far dynamic range stretching (expands compressed distant scenery!)
      5. Fine-radius ink-contour guided filter (preserves tiny roofs instead of smearing them)
    Returns (depth_opt_float32, blank_mask_float32, top_sky_mask_uint8).
    """
    h, w = raw_depth.shape
    d = raw_depth.astype(np.float32)
    p_lo, p_hi = np.percentile(d, [1.2, 98.8])
    d = np.clip((d - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)

    # Light bilateral denoise (small sigmaSpace=5 so tiny distant roofs & bridges stay crisp!)
    d = cv2.bilateralFilter(d, d=5, sigmaColor=0.06, sigmaSpace=5)

    blank_mask, top_sky_mask = detect_silk_or_paper_mask(rgb)

    # Three-distances macro prior (gentle enough to preserve local village/bridge/peak relief)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_prior = np.power(y_norm, 1.15)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    # Fine architectural/ink contrast cue (helps distant houses & bridges pop subtly from slopes)
    local_detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), sigmaX=4.0))
    local_detail = np.clip(local_detail / (np.percentile(local_detail, 98) + 1e-6), 0.0, 1.0)
    structure_cue = np.clip((1.0 - gray) * 0.55 + sat * 0.30 + local_detail * 0.15, 0.0, 1.0)
    structure_cue = cv2.GaussianBlur(structure_cue, (0, 0), sigmaX=3.0)

    macro_weight = 0.28 if layout == "tall-scroll" else 0.18
    macro_prior = np.clip(0.76 * y_prior + 0.24 * structure_cue, 0.0, 1.0)
    # Only apply macro prior & mid/far stretch on painted regions (keep sky smoothly anchored!)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide = (0.68 * gray + 0.32 * np.clip(np.abs(lab[..., 2] - 128.0) / 64.0, 0.0, 1.0)).astype(np.float32)

    # Edge-aligned smooth sky probability that hugs mountain crests without jagged cliffs
    top_sky_guided = guided_filter(guide, top_sky_mask.astype(np.float32), radius=10, eps=2e-3)
    top_sky_soft = np.clip(cv2.GaussianBlur(top_sky_guided, (0, 0), sigmaX=4.0), 0.0, 1.0)

    non_sky = 1.0 - top_sky_soft
    d = (1.0 - macro_weight * non_sky) * d + (macro_weight * non_sky) * macro_prior

    # Smoothly anchor silk mist valleys and sky without any hard binary cliffs
    sky_target = np.clip(0.01 + 0.26 * np.power(y_norm, 1.9), 0.01, 0.28)
    pull_strength = np.where(y_norm < 0.50, 0.55, 0.20).astype(np.float32)
    pull = np.clip(blank_mask * pull_strength, 0.0, 0.72)
    d = d * (1.0 - pull) + np.minimum(d, sky_target) * pull

    # Smooth attenuation of top-connected sky silk toward 0.01 (no hard cliff!)
    d = d * (1.0 - 0.92 * top_sky_soft) + 0.01 * (0.92 * top_sky_soft)

    # Non-linear mid/far dynamic range stretch applied smoothly AFTER sky anchoring
    gamma = float(np.clip(config.midfar_gamma, 0.65, 1.0))
    d = np.where(d > 0.03, np.power(np.clip(d, 0.0, 1.0), gamma), d).astype(np.float32)

    # Fine-radius ink + pigment guided filter (r=5..6 preserves tiny distant houses, pavilions & twigs!)
    r_fine = max(4, config.guided_radius)
    d = 0.72 * guided_filter(guide, d, radius=r_fine, eps=config.guided_eps) + 0.28 * d

    # Final normalization
    p_lo2, p_hi2 = np.percentile(d, [0.5, 99.5])
    d = np.clip((d - float(p_lo2)) / max(float(p_hi2 - p_lo2), 1e-6), 0.0, 1.0).astype(np.float32)
    # Clean binary top_sky_mask strictly where sky probability is high (for Layer 0 lock)
    top_sky_clean = (top_sky_soft > 0.65).astype(np.uint8)
    return d, blank_mask, top_sky_clean


def compute_normal_map(depth: np.ndarray, strength: float = 4.6) -> np.ndarray:
    """Compute tangent-space RGB normal map (uint8) from depth [0, 1]."""
    d_smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), sigmaX=0.9)
    dx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3) * strength

    nx = -dx
    ny = dy
    nz = np.ones_like(d_smooth, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal_rgb = np.stack(
        [(nx / norm * 0.5 + 0.5) * 255.0, (ny / norm * 0.5 + 0.5) * 255.0, (nz / norm * 0.5 + 0.5) * 255.0],
        axis=-1,
    )
    return np.clip(normal_rgb, 0, 255).astype(np.uint8)


def render_ink_depth(depth: np.ndarray) -> np.ndarray:
    paper = np.array([236.0, 228.0, 211.0], dtype=np.float32)
    ink = np.array([26.0, 31.0, 36.0], dtype=np.float32)
    d_curve = np.power(np.clip(depth, 0.0, 1.0), 0.92)[..., None]
    return np.clip(paper * (1.0 - d_curve) + ink * d_curve, 0, 255).astype(np.uint8)


def render_colormap_depth(depth: np.ndarray) -> np.ndarray:
    u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def _cosine_window_1d(length: int, fade_left: int, fade_right: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if fade_left > 0:
        t = np.linspace(0.0, np.pi, fade_left, dtype=np.float32)
        w[:fade_left] = 0.5 * (1.0 - np.cos(t))
    if fade_right > 0:
        t = np.linspace(0.0, np.pi, fade_right, dtype=np.float32)
        w[-fade_right:] = 0.5 * (1.0 + np.cos(t))
    return np.maximum(w, 1e-3)


def _cosine_window_2d(h: int, w: int, fl: int, fr: int, ft: int, fb: int) -> np.ndarray:
    wx = _cosine_window_1d(w, fl, fr)[None, :]
    wy = _cosine_window_1d(h, ft, fb)[:, None]
    return (wy * wx).astype(np.float32)


def _align_affine(src: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    s = src.reshape(-1).astype(np.float64)
    r = ref.reshape(-1).astype(np.float64)
    s_mean, r_mean = s.mean(), r.mean()
    s_std, r_std = s.std(), r.std()
    if s_std < 1e-6 or r_std < 1e-6:
        return 1.0, float(r_mean - s_mean)
    a = np.clip(r_std / s_std, 0.55, 1.85)
    b = r_mean - a * s_mean
    return float(a), float(b)


class DepthEstimator:
    """
    Depth Anything V2 Large/Base estimator with Dual-Scale PatchFusion:
      - Macro Scale: sliding ~1.3:1 windows aligned via least-squares affine fit (global spatial order)
      - Fine Scale: dense overlapping 560x560 native-resolution sub-patches (3x higher ViT token density
                    for tiny distant houses, villages, bridges, pavilions, and mountain ridges!)
      - Laplacian High-Frequency Detail Transfer onto macro depth weighted by local painted texture energy
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.active_model_name = "heuristic-fallback"

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        local_large = self.config.models_dir / "depth-anything-v2-large"
        local_base = self.config.models_dir / "depth-anything-v2-base"
        candidates = []
        if (local_large / "model.safetensors").exists() and (local_large / "model.safetensors").stat().st_size > 1_000_000_000:
            candidates.append((str(local_large), "Depth-Anything-V2-Large"))
        if (local_base / "model.safetensors").exists():
            candidates.append((str(local_base), "Depth-Anything-V2-Base"))
        candidates.append((self.config.depth_model_id, self.config.depth_model_id))
        for fb in self.config.depth_fallback_models:
            candidates.append((fb, fb))

        for model_id, display_name in candidates:
            try:
                logger.info("Loading depth model: %s on %s", display_name, self.config.device)
                processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForDepthEstimation.from_pretrained(model_id)
                model.to(self.config.device)
                model.eval()
                self.processor = processor
                self.model = model
                self.active_model_name = display_name
                return
            except Exception as exc:
                logger.warning("Failed to load %s: %s", model_id, exc)

    def _predict_single(self, rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        with torch.no_grad():
            if self.config.device == "cuda" and self.config.fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            pred = outputs.predicted_depth
            out = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy()
        p_lo, p_hi = np.percentile(out, [1.0, 99.0])
        return np.clip((out - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)

    def _predict_macro(self, rgb: np.ndarray) -> Tuple[np.ndarray, int]:
        h, w, _ = rgb.shape
        aspect = w / float(h)
        if 0.62 <= aspect <= 1.85:
            return self._predict_single(rgb), 1

        if aspect > 1.85:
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
                tile_d = self._predict_single(rgb[:, x0:x1])
                if idx > 0 and x0 < prev_x1:
                    ov_w = prev_x1 - x0
                    ref_slice = acc[:, x0:prev_x1] / np.maximum(w_acc[:, x0:prev_x1], 1e-5)
                    a, b = _align_affine(tile_d[:, :ov_w], ref_slice)
                    tile_d = tile_d * a + b

                fl = int(win_w * 0.25) if idx > 0 else 0
                fr = int(win_w * 0.25) if idx < len(starts) - 1 else 0
                win_1d = _cosine_window_1d(win_w, fl, fr)[None, :]
                acc[:, x0:x1] += tile_d * win_1d
                w_acc[:, x0:x1] += win_1d
                prev_x1 = x1
            return (acc / np.maximum(w_acc, 1e-5)).astype(np.float32), len(starts)

        # Tall vertical scroll
        win_h = min(h, int(round(w * 1.25)))
        stride = max(64, int(round(win_h * 0.55)))
        starts = list(range(0, max(1, h - win_h), stride))
        if not starts or starts[-1] + win_h < h:
            starts.append(h - win_h)

        global_d = self._predict_single(rgb)
        acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        for idx, y0 in enumerate(starts):
            y1 = y0 + win_h
            tile_d = self._predict_single(rgb[y0:y1, :])
            a, b = _align_affine(tile_d, global_d[y0:y1, :])
            tile_d = tile_d * a + b
            ft = int(win_h * 0.25) if idx > 0 else 0
            fb = int(win_h * 0.25) if idx < len(starts) - 1 else 0
            win_1d = _cosine_window_1d(win_h, ft, fb)[:, None]
            acc[y0:y1, :] += tile_d * win_1d
            w_acc[y0:y1, :] += win_1d
        fused = 0.65 * (acc / np.maximum(w_acc, 1e-5)) + 0.35 * global_d
        return fused.astype(np.float32), len(starts)

    def _predict_fine_highpass(self, rgb: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Dense overlapping 560x560 native-scale sub-patch inference extracting high-frequency
        micro-depth details (tiny distant villages, pavilions, bridges, pines, cliff crevices).
        """
        h, w, _ = rgb.shape
        ps = min(self.config.fine_patch_size, max(320, min(h, w) - 16))
        if h <= ps + 48 and w <= ps + 48:
            return np.zeros((h, w), dtype=np.float32), 0

        stride = max(128, int(round(ps * 0.58)))
        xs = list(range(0, max(1, w - ps), stride))
        if not xs or xs[-1] + ps < w:
            xs.append(max(0, w - ps))
        ys = list(range(0, max(1, h - ps), stride))
        if not ys or ys[-1] + ps < h:
            ys.append(max(0, h - ps))

        # Local painted texture energy gate: inject fine detail where structures exist,
        # never amplify noise inside flat blank sky silk!
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        tex_energy = _box_filter(np.hypot(gx, gy), 9)
        tex_gate = np.clip((tex_energy - 0.025) / 0.08, 0.0, 1.0).astype(np.float32)

        acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        sigma_lp = max(18.0, ps * 0.14)
        count = 0

        for yi, y0 in enumerate(ys):
            y1 = min(h, y0 + ps)
            ph = y1 - y0
            for xi, x0 in enumerate(xs):
                x1 = min(w, x0 + ps)
                pw = x1 - x0
                # Skip completely flat empty sky tiles to save time & avoid noise
                if float(tex_gate[y0:y1, x0:x1].mean()) < 0.04:
                    continue

                patch_d = self._predict_single(rgb[y0:y1, x0:x1])
                low_freq = cv2.GaussianBlur(patch_d, (0, 0), sigmaX=sigma_lp)
                high_pass = patch_d - low_freq

                fl = int(pw * 0.25) if xi > 0 else 0
                fr = int(pw * 0.25) if xi < len(xs) - 1 else 0
                ft = int(ph * 0.25) if yi > 0 else 0
                fb = int(ph * 0.25) if yi < len(ys) - 1 else 0
                win2d = _cosine_window_2d(ph, pw, fl, fr, ft, fb)

                acc[y0:y1, x0:x1] += high_pass * win2d
                w_acc[y0:y1, x0:x1] += win2d
                count += 1

        fine_hp = np.where(w_acc > 1e-4, acc / np.maximum(w_acc, 1e-4), 0.0)
        # Gate by painted structure energy so flat sky remains silky smooth
        fine_hp = (fine_hp * tex_gate).astype(np.float32)
        return fine_hp, count

    def predict(self, rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        """Dual-scale PatchFusion depth estimation (Macro + Fine High-Frequency Transfer)."""
        h, w, _ = rgb.shape
        self._load()
        if self.model is None or self.processor is None:
            y_grad = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None]
            return np.repeat(y_grad, w, axis=1), self.active_model_name

        macro_d, n_macro = self._predict_macro(rgb)
        if not self.config.enable_patch_fusion:
            return macro_d, f"{self.active_model_name} ({n_macro}-tile)"

        fine_hp, n_fine = self._predict_fine_highpass(rgb)
        # Normalize macro to [0, 1] before injecting calibrated high-frequency micro-relief
        p_lo, p_hi = np.percentile(macro_d, [1.0, 99.0])
        macro_norm = np.clip((macro_d - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0)
        fused = macro_norm + float(self.config.fine_detail_weight) * fine_hp

        tag = f"{self.active_model_name} (PatchFusion {n_macro}+{n_fine})"
        return fused.astype(np.float32), tag

    def release(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

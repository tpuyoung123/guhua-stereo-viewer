"""
CLPD Fine-Tuned SegFormer-B5 Semantic Parser & Geometric Depth Priors
=====================================================================
Uses a SegFormer-B5 model fine-tuned on the Palace Museum CLPD dataset
(2,206 Song/Yuan/Ming/Qing landscape paintings, 14 semantic classes + background):

  0: background   1: river      2: mountain   3: trees      4: clouds
  5: building     6: animals    7: birds      8: boat       9: person
 10: sky         11: bridge    12: waterfall 13: rock      14: grass

Provides 3 decoupled, independently toggleable stackable depth modifiers:
  1. `apply_clpd_sky_water`       — Solves blank-silk Sky vs Water vs Cloud ambiguity via
                                    sky lock + horizon-line perspective water plane + shoreline anchoring.
  2. `apply_clpd_tree_root_anchor`— Solves Mountain vs Tree front/back ordering via connected
                                    instance root-to-canopy depth anchoring.
  3. `apply_clpd_arch_prominence` — Separates distant buildings / bridges / boats / figures
                                    with coherent instance depth & micro-prominence boost.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ...core.config import MODELS_DIR, PipelineConfig
from .common import cosine_window_2d, guided_filter, normalize_robust

logger = logging.getLogger(__name__)

CLPD_CLASSES = [
    "background",
    "river",
    "mountain",
    "trees",
    "clouds",
    "building",
    "animals",
    "birds",
    "boat",
    "person",
    "sky",
    "bridge",
    "waterfall",
    "rock",
    "grass",
]

# Official CLPD RGB visualization palette (from clp2k/autosave_label.txt)
CLPD_PALETTE = np.array(
    [
        [24, 24, 28],     # 0 background
        [56, 138, 198],   # 1 river (cerulean blue for crisp web visualization)
        [67, 159, 36],    # 2 mountain
        [204, 43, 41],    # 3 trees
        [170, 145, 210],  # 4 clouds
        [235, 168, 52],   # 5 building (warm gold)
        [219, 120, 195],  # 6 animals
        [127, 127, 127],  # 7 birds
        [222, 212, 48],   # 8 boat
        [72, 190, 207],   # 9 person
        [196, 218, 244],  # 10 sky
        [255, 62, 62],    # 11 bridge
        [248, 187, 118],  # 12 waterfall
        [146, 196, 118],  # 13 rock
        [214, 166, 124],  # 14 grass
    ],
    dtype=np.uint8,
)

ID_BG = 0
ID_RIVER = 1
ID_MOUNTAIN = 2
ID_TREES = 3
ID_CLOUDS = 4
ID_BUILDING = 5
ID_BOAT = 8
ID_PERSON = 9
ID_SKY = 10
ID_BRIDGE = 11
ID_WATERFALL = 12
ID_ROCK = 13
ID_GRASS = 14


def default_clpd_model_dir() -> Path:
    return MODELS_DIR / "clpd-segformer-b5"


def is_clpd_model_ready(model_dir: Optional[Path] = None) -> bool:
    d = Path(model_dir) if model_dir else default_clpd_model_dir()
    return d.exists() and (d / "config.json").exists() and (
        (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()
    )


def render_clpd_semantic_map(sem_map: np.ndarray, rgb: Optional[np.ndarray] = None, alpha: float = 0.58) -> np.ndarray:
    """Colorize CLPD 15-class semantic label map (optionally blended over original painting)."""
    clipped = np.clip(sem_map.astype(np.int32), 0, len(CLPD_PALETTE) - 1)
    vis = CLPD_PALETTE[clipped]
    if rgb is not None:
        if rgb.shape[:2] != vis.shape[:2]:
            rgb_r = cv2.resize(rgb, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            rgb_r = rgb
        vis = np.clip(alpha * vis.astype(np.float32) + (1.0 - alpha) * rgb_r.astype(np.float32), 0, 255).astype(
            np.uint8
        )
    return vis


def _heuristic_clpd_fallback(rgb: np.ndarray) -> np.ndarray:
    """
    Lightweight fallback semantic map used ONLY if fine-tuned SegFormer-B5 weights
    have not been trained yet (ensures API never crashes).
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 3.0)

    sem = np.full((h, w), ID_MOUNTAIN, dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Top flat bright region -> sky
    flat = (grad < 0.035) & (gray > np.percentile(gray, 55))
    sem[(flat) & (y_norm < 0.45)] = ID_SKY
    # Lower flat bright region -> river
    sem[(flat) & (y_norm >= 0.45) & (sat < 0.25)] = ID_RIVER
    # Dark high-texture clusters in lower 70% -> trees
    sem[(gray < np.percentile(gray, 24)) & (grad > np.percentile(grad, 62)) & (y_norm > 0.25)] = ID_TREES
    return sem


def predict_clpd_semantics(
    rgb: np.ndarray,
    config: Optional[PipelineConfig] = None,
    model_dir: Optional[Path] = None,
    tile_size: int = 512,
    overlap: float = 0.28,
) -> Tuple[np.ndarray, Dict]:
    """
    Run tiled sliding-window inference with our fine-tuned SegFormer-B5 CLPD model
    (handles ultra-wide/tall scrolls seamlessly via cosine-blended logit stitching!).
    Returns (sem_map uint8 [H, W] with IDs 0..14, metadata dict).
    """
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]
    if model_dir:
        ckpt_dir = Path(model_dir)
    elif config is not None:
        ckpt_dir = Path(config.models_dir) / "clpd-segformer-b5"
    else:
        ckpt_dir = default_clpd_model_dir()
    if not is_clpd_model_ready(ckpt_dir):
        logger.warning("CLPD SegFormer-B5 weights not found at %s; using heuristic fallback", ckpt_dir)
        sem = _heuristic_clpd_fallback(rgb)
        return sem, {"backend": "heuristic-fallback", "elapsed_s": round(time.perf_counter() - t0, 3)}

    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    device = (config.device if config else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device == "cuda"
    processor = AutoImageProcessor.from_pretrained(str(ckpt_dir))
    model = SegformerForSemanticSegmentation.from_pretrained(str(ckpt_dir)).to(device).eval()
    num_labels = int(model.config.num_labels)

    # Work at smart resolution (~max 1280 on short side) so sliding windows cover fine trees & buildings
    scale = 1.0
    min_side = min(h, w)
    if min_side > 768:
        scale = 768.0 / float(min_side)
    elif max(h, w) > 1536:
        scale = 1536.0 / float(max(h, w))

    work_w = max(128, int(round(w * scale)))
    work_h = max(128, int(round(h * scale)))
    work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb

    win_size = min(tile_size, max(work_h, work_w))
    win_h = min(win_size, work_h)
    win_w = min(win_size, work_w)

    def _grid_starts(total: int, win: int) -> list[int]:
        if total <= win:
            return [0]
        step = max(64, int(round(win * (1.0 - overlap))))
        starts = list(range(0, total - win, step))
        if not starts or starts[-1] != total - win:
            starts.append(total - win)
        return starts

    ys = _grid_starts(work_h, win_h)
    xs = _grid_starts(work_w, win_w)

    logits_acc = np.zeros((num_labels, work_h, work_w), dtype=np.float32)
    weight_acc = np.zeros((work_h, work_w), dtype=np.float32)
    fh = max(16, int(round(win_h * overlap * 0.5)))
    fw = max(16, int(round(win_w * overlap * 0.5)))

    with torch.inference_mode():
        # 1. Global context pass (anchors macro sky vs water geometry across whole painting)
        if len(xs) * len(ys) > 1:
            g_inp = processor(images=work_rgb, return_tensors="pt", size={"height": 512, "width": 512})
            g_px = g_inp["pixel_values"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                g_out = model(pixel_values=g_px).logits
            g_up = F.interpolate(g_out.float(), size=(work_h, work_w), mode="bilinear", align_corners=False)[0]
            logits_acc += 0.45 * g_up.cpu().numpy()
            weight_acc += 0.45

        # 2. High-res sliding window passes (captures fine trees, bridges, boats, distant pavilions)
        for yi, y0 in enumerate(ys):
            for xi, x0 in enumerate(xs):
                crop = work_rgb[y0 : y0 + win_h, x0 : x0 + win_w]
                inp = processor(images=crop, return_tensors="pt", size={"height": 512, "width": 512})
                px = inp["pixel_values"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(pixel_values=px).logits
                up = F.interpolate(out.float(), size=(win_h, win_w), mode="bilinear", align_corners=False)[0]
                up_np = up.cpu().numpy()
                cos_win = cosine_window_2d(
                    win_h,
                    win_w,
                    fl=fw if xi > 0 else 0,
                    fr=fw if xi < len(xs) - 1 else 0,
                    ft=fh if yi > 0 else 0,
                    fb=fh if yi < len(ys) - 1 else 0,
                )
                logits_acc[:, y0 : y0 + win_h, x0 : x0 + win_w] += up_np * cos_win[None, :, :]
                weight_acc[y0 : y0 + win_h, x0 : x0 + win_w] += cos_win

    logits_avg = logits_acc / np.maximum(weight_acc[None, :, :], 1e-6)
    sem_small = np.argmax(logits_avg, axis=0).astype(np.uint8)
    sem_full = cv2.resize(sem_small, (w, h), interpolation=cv2.INTER_NEAREST)

    del model, processor
    if device == "cuda":
        torch.cuda.empty_cache()

    # Compute class coverage statistics
    present = {}
    for cid, cname in enumerate(CLPD_CLASSES):
        frac = float((sem_full == cid).mean())
        if frac >= 0.002:
            present[cname] = round(frac, 4)

    return sem_full, {
        "backend": "SegFormer-B5-CLPD",
        "tiles": len(xs) * len(ys),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "class_fractions": present,
    }


# ---------------------------------------------------------------------------
# Stackable Modifier 1: CLPD Sky vs Water vs Cloud Geometric Disambiguation
# ---------------------------------------------------------------------------

def apply_clpd_sky_water(
    depth: np.ndarray,
    rgb: np.ndarray,
    sem_map: np.ndarray,
    sky_strength: float = 0.92,
    water_strength: float = 0.72,
    cloud_strength: float = 0.55,
) -> Tuple[np.ndarray, Dict]:
    """
    Solves traditional Chinese landscape blank-space ambiguity (Sky vs Water vs Cloud):
      - `sky` (ID 10): smoothly pushed to farthest depth plane (~0.015), eliminating false
        foreground float on aged silk folds or top margins.
      - `clouds` (ID 4): softly recessed into mid-far atmospheric depth (capped below adjacent peaks).
      - `river` (ID 1): fits a physically coherent **horizon-line perspective water ramp**
        anchored to the median depths of surrounding shoreline pixels (top of water = far horizon,
        bottom of water = foreground bank) so water sits cleanly in front of distant mountains
        and behind foreground banks/boats!
    """
    h, w = depth.shape[:2]
    d = normalize_robust(depth.astype(np.float32), 0.5, 99.5)
    sem = sem_map if sem_map.shape[:2] == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # 1. Sky + Top-Connected Silk Haze Lock (ID 10 + top-connected ID 4)
    # Locks empty sky silk AND silk mist directly hugging mountain ridges to far plane 0.015,
    # then rescales non-sky painted terrain cleanly across [0.12, 1.0] so even the farthest
    # painted mountain ridges separate sharply from the sky backdrop!
    sky_raw = (sem == ID_SKY).astype(np.uint8)
    cloud_raw = (sem == ID_CLOUDS).astype(np.uint8)
    sky_cloud_u8 = np.clip(sky_raw | cloud_raw, 0, 1)
    _, sc_cc = cv2.connectedComponents(sky_cloud_u8, connectivity=8)
    top_sc_ids = set(np.unique(sc_cc[0, :]).tolist()) - {0}
    top_cloud = (cloud_raw > 0) & np.isin(sc_cc, list(top_sc_ids)) if top_sc_ids else np.zeros((h, w), dtype=bool)
    valley_cloud = (cloud_raw > 0) & (~top_cloud)

    sky_lock_bin = ((sem == ID_SKY) | top_cloud).astype(np.float32)
    sky_frac = float(sky_lock_bin.mean())
    if sky_frac > 0.003:
        non_sky = sky_lock_bin < 0.5
        if non_sky.sum() > 256:
            p_lo, p_hi = np.percentile(d[non_sky], [1.5, 99.0])
            d_terrain = np.clip((d - float(p_lo)) / max(float(p_hi - p_lo), 1e-5), 0.0, 1.0)
            d = 0.12 + 0.88 * d_terrain
        sky_soft = guided_filter(gray, cv2.GaussianBlur(sky_lock_bin, (0, 0), 1.5), radius=5, eps=1.5e-3)
        sky_soft = np.clip(sky_soft, 0.0, 1.0)
        s = float(np.clip(sky_strength, 0.0, 1.0))
        d = d * (1.0 - s * sky_soft) + 0.015 * (s * sky_soft)

    # 2. Interior Valley Cloud / Mist recession (non-sky-connected ID 4)
    cloud_frac = float(valley_cloud.mean())
    if cloud_frac > 0.003:
        cloud_soft = guided_filter(gray, cv2.GaussianBlur(valley_cloud.astype(np.float32), (0, 0), 3.0), radius=8, eps=4e-3)
        cloud_soft = np.clip(cloud_soft, 0.0, 1.0)
        c_s = float(np.clip(cloud_strength, 0.0, 1.0))
        cloud_target = np.minimum(d, 0.24)
        d = d * (1.0 - c_s * cloud_soft) + cloud_target * (c_s * cloud_soft)

    # 3. River / water basin perspective plane + shoreline anchoring (ID 1)
    water_bin = (sem == ID_RIVER)
    water_frac = float(water_bin.mean())
    if water_frac > 0.005:
        ys_w = np.flatnonzero(water_bin.any(axis=1))
        y_top = int(ys_w[0])
        y_bot = int(ys_w[-1])
        span = max(1, y_bot - y_top)

        # Estimate shoreline anchor depths at upper water boundary (far) and lower water boundary (near)
        dil = cv2.dilate(water_bin.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        shore = dil & (~water_bin) & (sem != ID_SKY) & (sem != ID_CLOUDS)
        if shore.sum() > 30:
            yy_grid = np.broadcast_to(np.arange(h)[:, None], (h, w))
            upper_shore = shore & (yy_grid <= y_top + int(0.35 * span))
            lower_shore = shore & (yy_grid >= y_bot - int(0.35 * span))
            d_far = float(np.percentile(d[upper_shore], 35)) if upper_shore.sum() > 10 else 0.16
            d_near = float(np.percentile(d[lower_shore], 65)) if lower_shore.sum() > 10 else 0.62
        else:
            d_far, d_near = 0.16, 0.62

        d_far = float(np.clip(d_far, 0.08, 0.45))
        d_near = float(np.clip(max(d_near, d_far + 0.18), 0.30, 0.85))

        # Perspective foreshortening curve: water recedes faster near horizon, slower near bottom
        y_idx = np.arange(h, dtype=np.float32)[:, None]
        t = np.clip((y_idx - y_top) / float(span), 0.0, 1.0)
        water_plane = np.broadcast_to(d_far + (d_near - d_far) * (t ** 1.25), (h, w)).astype(np.float32)

        # Blend smoothly with original depth along shoreline
        water_soft = guided_filter(gray, cv2.GaussianBlur(water_bin.astype(np.float32), (0, 0), 2.5), radius=8, eps=3e-3)
        water_soft = np.clip(water_soft, 0.0, 1.0)
        ws = float(np.clip(water_strength, 0.0, 1.0))
        d = d * (1.0 - ws * water_soft) + water_plane * (ws * water_soft)

    out = normalize_robust(d, 0.5, 99.5)
    return out, {
        "sky_frac": round(sky_frac, 4),
        "water_frac": round(water_frac, 4),
        "cloud_frac": round(cloud_frac, 4),
    }


# ---------------------------------------------------------------------------
# Stackable Modifier 2: CLPD Tree Root-to-Canopy Depth Anchoring
# ---------------------------------------------------------------------------

def apply_clpd_tree_root_anchor(
    depth: np.ndarray,
    rgb: np.ndarray,
    sem_map: np.ndarray,
    anchor_strength: float = 0.78,
    forward_margin: float = 0.045,
) -> Tuple[np.ndarray, Dict]:
    """
    Solves Mountain-vs-Tree front/back inversion:
    In Chinese landscape paintings, foreground pines/willows often extend their canopies upward
    against distant mist or far mountains, causing monocular depth models to glue tree crowns
    to the distant background!

    Algorithm:
      1. Extract connected tree/grove instances from CLPD `trees` (ID 3).
      2. For each tree instance, find its **root/trunk ground contact zone** (bottom 18% of
         the instance plus ground/rock pixels immediately beneath its base).
      3. Compute `root_depth = percentile(75)` at the root zone — guaranteed to reflect where
         the tree actually stands on the terrain!
      4. Anchor the tree's upper canopy forward toward `max(current_depth, root_depth + margin)`,
         preserving subtle leaf relief while detaching the canopy from distant background peaks.
    """
    h, w = depth.shape[:2]
    d = normalize_robust(depth.astype(np.float32), 0.5, 99.5)
    sem = sem_map if sem_map.shape[:2] == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)

    tree_mask = (sem == ID_TREES).astype(np.uint8)
    tree_frac = float(tree_mask.mean())
    if tree_frac < 0.002:
        return d, {"tree_frac": round(tree_frac, 4), "instances_anchored": 0}

    # Slight morphological close connects broken willow/pine branches belonging to the same tree
    closed = cv2.morphologyEx(tree_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    d_new = d.copy()
    anchored = 0
    min_px = max(32, int(0.0003 * h * w))
    s = float(np.clip(anchor_strength, 0.0, 1.0))

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        inst = (cc_labels[y : y + bh, x : x + bw] == cid) & (tree_mask[y : y + bh, x : x + bw] > 0)
        if inst.sum() < min_px:
            continue

        # Root zone: bottom 20% of the tree bounding box
        root_h = max(3, int(round(bh * 0.22)))
        root_mask = np.zeros_like(inst, dtype=bool)
        root_mask[bh - root_h :, :] = inst[bh - root_h :, :]
        if root_mask.sum() < 8:
            root_mask = inst

        patch_d = d[y : y + bh, x : x + bw]
        root_d = float(np.percentile(patch_d[root_mask], 72))

        # Check immediate terrain right below the root (rock/mountain/grass)
        y_below_end = min(h, y + bh + max(4, int(0.015 * h)))
        if y_below_end > y + bh:
            below_strip = d[y + bh : y_below_end, x : x + bw]
            if below_strip.size > 0:
                root_d = max(root_d, float(np.percentile(below_strip, 65)))

        # Preserve delicate intra-tree relief while preventing canopy collapse to far mountains
        inst_med = float(np.median(patch_d[inst]))
        relief = np.clip(patch_d[inst] - inst_med, -0.05, 0.06)
        target_d = np.clip(root_d + float(forward_margin) + 0.45 * relief, 0.05, 0.99)
        lifted = np.maximum(patch_d[inst], target_d)
        patch_out = d_new[y : y + bh, x : x + bw]
        patch_out[inst] = (1.0 - s) * patch_d[inst] + s * lifted
        anchored += 1

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    d_new = 0.72 * guided_filter(gray, d_new, radius=5, eps=6e-4) + 0.28 * d_new
    return normalize_robust(d_new, 0.5, 99.5), {
        "tree_frac": round(tree_frac, 4),
        "instances_anchored": anchored,
    }


# ---------------------------------------------------------------------------
# Stackable Modifier 3: CLPD Building / Bridge / Boat / Figure Prominence
# ---------------------------------------------------------------------------

def apply_clpd_arch_prominence(
    depth: np.ndarray,
    rgb: np.ndarray,
    sem_map: np.ndarray,
    boost: float = 0.065,
    cohesion: float = 0.78,
) -> Tuple[np.ndarray, Dict]:
    """
    Separates fine architectural & human elements in mid/far distances:
      - `building` (5), `bridge` (11), `boat` (8), `person` (9)
    Unifies intra-structure depth so roofs/walls don't shear apart, and adds a crisp
    micro-prominence step above surrounding background terrain so distant villages,
    pavilions, bridges, and boats stand out clearly in 3D parallax & exploded layers!
    """
    h, w = depth.shape[:2]
    d = normalize_robust(depth.astype(np.float32), 0.5, 99.5)
    sem = sem_map if sem_map.shape[:2] == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)

    arch_mask = np.isin(sem, [ID_BUILDING, ID_BRIDGE, ID_BOAT, ID_PERSON]).astype(np.uint8)
    arch_frac = float(arch_mask.mean())
    if arch_frac < 0.0005:
        return d, {"arch_frac": round(arch_frac, 4), "structures": 0}

    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(arch_mask, connectivity=8)
    d_new = d.copy()
    structures = 0
    coh = float(np.clip(cohesion, 0.0, 1.0))

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 18:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        pad = max(6, min(20, max(bw, bh) // 3))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)

        inst_full = cc_labels[y0:y1, x0:x1] == cid
        dil = cv2.dilate(inst_full.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ring = dil & (~inst_full)

        patch_d = d[y0:y1, x0:x1]
        base_d = float(np.percentile(patch_d[inst_full], 68))
        if ring.sum() > 8:
            ring_d = float(np.percentile(patch_d[ring], 55))
            base_d = max(base_d, ring_d + float(boost))
        else:
            base_d = base_d + float(boost)

        base_d = float(np.clip(base_d, 0.08, 0.99))
        patch_out = d_new[y0:y1, x0:x1]
        patch_out[inst_full] = coh * base_d + (1.0 - coh) * patch_d[inst_full]
        structures += 1

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    d_new = 0.70 * guided_filter(gray, d_new, radius=4, eps=4e-4) + 0.30 * d_new
    return normalize_robust(d_new, 0.5, 99.5), {
        "arch_frac": round(arch_frac, 4),
        "structures": structures,
    }

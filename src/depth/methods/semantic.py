"""
CLPD Fine-Tuned SegFormer-B5 Semantic Parser & Geometric Depth Priors
=====================================================================
Uses a SegFormer-B5 model fine-tuned on the Palace Museum CLPD dataset
(2,206 Song/Yuan/Ming/Qing landscape paintings, 14 semantic classes + background):

  0: background   1: river      2: mountain   3: trees      4: clouds
  5: building     6: animals    7: birds      8: boat       9: person
 10: sky         11: bridge    12: waterfall 13: rock      14: grass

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
from .common import cosine_window_2d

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

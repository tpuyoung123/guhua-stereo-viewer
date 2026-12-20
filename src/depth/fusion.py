"""Layering depth preparation: 0.9 reference depth + 0.1 Ink/Void prior, plus DAV2-Small raw auxiliary depth.

Self-contained module used by src.workflow.runner (and tests/colorblocks.py).
Controlled by environment variables:
  DEPTH_MODE=D|B (default D; B disables prior blending for raw reference depth)
  DEPTH_USE_PRIOR=1|0 (default 1 in D mode)
  DEPTH_USE_AUX=1|0 (default 1 in D mode)
  DEPTH_AUX_MODEL=Depth-Anything-V2-Small-hf (default; Large also supported if present)
  DEPTH_AUX_SIZE=1036
"""
from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

INK_WEIGHT = 0.10
VOID_LEVEL, WATER_LEVEL = 0.03, 0.22
W_LUM, W_SAT, W_TEX, W_VERT = 0.40, 0.10, 0.30, 0.20
FRAMING_GAMMA = {"gaoyuan": 1.0, "shenyuan": 1.3, "pingyuan": 1.8}


def percentile_norm(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0).astype(np.float32)


def _box_filter(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x.astype(np.float32), -1, (2 * int(r) + 1, 2 * int(r) + 1), borderType=cv2.BORDER_REFLECT)


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def ink_prior_v2(bgr: np.ndarray, r_tex: int = 16, framing: str = "gaoyuan"):
    if framing not in FRAMING_GAMMA:
        raise ValueError(f"unknown framing: {framing}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    lum = percentile_norm(1.0 - gray)
    sat_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    sat = percentile_norm(sat_raw)
    spread = float(np.percentile(sat_raw, 95) - np.percentile(sat_raw, 20))
    sat_gate = float(np.clip((spread - 0.08) / 0.15, 0.0, 1.0))
    g1 = cv2.GaussianBlur(gray, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.5)
    dog = _box_filter(np.abs(g1 - g2), r_tex)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = _box_filter(np.sqrt(gx * gx + gy * gy), r_tex)
    tex = 0.5 * percentile_norm(dog) + 0.5 * percentile_norm(grad)
    ramp = np.linspace(0.0, 1.0, h, dtype=np.float32) ** FRAMING_GAMMA[framing]
    vert = np.tile(ramp[:, None], (1, w))
    ws = W_SAT * sat_gate
    total = W_LUM + ws + W_TEX + W_VERT
    prior = (W_LUM * lum + ws * sat + W_TEX * tex + W_VERT * vert) / total
    return percentile_norm(prior, 0.5, 99.5), {"sat_gate": sat_gate}


def void_prior(bgr: np.ndarray, r_flat: int = 24):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    dog = np.abs(cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 2.5))
    energy = percentile_norm(_box_filter(np.sqrt(gx * gx + gy * gy) + 2.0 * dog, r_flat), 1, 95)
    flat = 1.0 - _smoothstep(0.10, 0.40, energy)
    light = percentile_norm(gray, 1, 99)
    gy_e = _box_filter(np.abs(gy), r_flat)
    gx_e = _box_filter(np.abs(gx), r_flat)
    orient = (gy_e - gx_e) / (gy_e + gx_e + 1e-6)
    horiz = _smoothstep(0.15, 0.55, orient)
    water = flat * horiz * _smoothstep(0.40, 0.80, light)
    blank = flat * _smoothstep(0.60, 0.92, light) * (1.0 - horiz)
    mist = flat * _smoothstep(0.35, 0.70, light) * (1.0 - horiz) * (1.0 - blank)
    void = np.maximum(blank, mist).astype(np.float32)
    return void, water.astype(np.float32), {}


def apply_void(prior: np.ndarray, void: np.ndarray, water: np.ndarray, strength: float = 0.85) -> np.ndarray:
    p = prior.astype(np.float32)
    p = p * (1.0 - strength * void) + VOID_LEVEL * strength * void
    w = 0.6 * water
    p = p * (1.0 - w) + WATER_LEVEL * w
    return percentile_norm(p, 0.5, 99.5)


def _resolve_dav2_dir(cfg, model_name: str) -> Path | None:
    env = os.environ.get("DEPTH_AUX_MODEL_DIR")
    cands = []
    if env:
        cands.append(Path(env))
    cands.append(Path(cfg.models_dir) / model_name)
    for base in Path(__file__).resolve().parents:
        cands.append(base / "models" / model_name)
    cands.append(Path.cwd() / "models" / model_name)
    for p in cands:
        if (p / "config.json").exists():
            return p
    return None


_DAV2_CACHE = {}


def compute_dav2_raw(ref_rgb: np.ndarray, cfg, model_name: str | None = None, size: int | None = None):
    """DAV2 raw disparity normalized to [0,1] (larger=near) on the reference RGB image."""
    name = model_name or os.environ.get("DEPTH_AUX_MODEL", "Depth-Anything-V2-Small-hf")
    sz = int(size or os.environ.get("DEPTH_AUX_SIZE", "1036"))
    mdir = _resolve_dav2_dir(cfg, name)
    if mdir is None:
        logger.warning("[depth] DAV2 model %s not found; falling back to Marigold raw", name)
        return None, {"dav2_model": name, "dav2_found": False}
    t0 = time.perf_counter()
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = cfg.device
    key = (str(mdir), str(device))
    if key in _DAV2_CACHE:
        processor, model = _DAV2_CACHE[key]
    else:
        processor = AutoImageProcessor.from_pretrained(str(mdir))
        model = AutoModelForDepthEstimation.from_pretrained(str(mdir)).to(device).eval()
        _DAV2_CACHE[key] = (processor, model)
    h, w = ref_rgb.shape[:2]
    if w >= h:
        tw, th = sz, max(14, round(sz * h / w / 14) * 14)
    else:
        th, tw = sz, max(14, round(sz * w / h / 14) * 14)
    rgb = cv2.resize(ref_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    inputs = processor(images=Image.fromarray(rgb), size={"height": th, "width": tw},
                       keep_aspect_ratio=False, return_tensors="pt")
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model(**inputs)
        pred = torch.nn.functional.interpolate(
            out.predicted_depth.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        )
    disp = pred[0, 0].float().cpu().numpy()
    raw = percentile_norm(disp)
    return raw.astype(np.float32), {"dav2_model": name, "dav2_found": True, "dav2_dir": str(mdir),
                                    "dav2_size": sz, "dav2_s": round(time.perf_counter() - t0, 3)}


def prepare_layering_depth(work_rgb: np.ndarray, depth_work: np.ndarray, ref_rgb: np.ndarray,
                         depth_ref: np.ndarray, cfg, fallback_raw: np.ndarray | None = None):
    """Return (depth_for_stage2_ref, depth_raw_aux_for_stage2, meta)."""
    mode = os.environ.get("DEPTH_MODE", "D").upper()
    use_ink = (mode != "B") and os.environ.get("DEPTH_USE_PRIOR", "1") == "1"
    use_dav2 = (mode != "B") and os.environ.get("DEPTH_USE_AUX", "1") == "1"
    t0 = time.perf_counter()
    meta = {"mode": mode if mode in ("D", "B") else "D", "ink_weight": 0.0, "ink_applied": False,
            "dav2_applied": False}
    if mode == "B" or not use_ink:
        depth_out = depth_ref.astype(np.float32).astype(np.float32)
    else:
        try:
            bgr_w = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)
            pr, _ = ink_prior_v2(bgr_w, r_tex=16, framing="gaoyuan")
            void, water, _ = void_prior(bgr_w, r_flat=24)
            prior = apply_void(pr, void, water, strength=0.85)
            dref_q = percentile_norm(depth_work.astype(np.float32), 0.5, 99.5)
            w_ink = float(os.environ.get("DEPTH_PRIOR_WEIGHT", str(INK_WEIGHT)))
            dc_work = percentile_norm((1.0 - w_ink) * dref_q + w_ink * prior, 0.5, 99.5).astype(np.float32)
            depth_out = cv2.resize(dc_work, (depth_ref.shape[1], depth_ref.shape[0]), interpolation=cv2.INTER_LINEAR)
            meta.update({"ink_weight": w_ink, "ink_applied": True, "ink_prior_px": int(prior.size)})
        except Exception as exc:
            logger.warning("[depth] Ink/Void prior failed (%s); using raw reference depth", exc)
            depth_out = depth_ref.astype(np.float32)
    if use_dav2:
        try:
            raw, dmeta = compute_dav2_raw(ref_rgb, cfg)
            if raw is not None:
                depth_raw = raw
                meta.update(dmeta); meta["dav2_applied"] = True
            else:
                depth_raw = fallback_raw if fallback_raw is not None else depth_work
                meta.update(dmeta); meta["dav2_applied"] = False
        except Exception as exc:
            logger.warning("[depth] DAV2 raw failed (%s); falling back to Marigold raw", exc)
            depth_raw = fallback_raw if fallback_raw is not None else depth_work
            meta["dav2_applied"] = False; meta["dav2_error"] = str(exc)
    else:
        depth_raw = fallback_raw if fallback_raw is not None else depth_work
    meta["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return depth_out.astype(np.float32), depth_raw, meta

"""Frame, zone and asset save helpers shared by src.workflow.runner and src.workflow.scene."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from ..rendering.alpha import bleed_alpha_edges


def _save_rgb(path: Path, rgb: np.ndarray, quality: int = 92) -> None:
    img = Image.fromarray(rgb)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        img.save(path, quality=quality, subsampling=0)
    elif path.suffix.lower() == ".webp":
        img.save(path, quality=quality, method=4)
    else:
        img.save(path)


def _save_rgba(path: Path, rgb: np.ndarray, alpha_f32: np.ndarray) -> None:
    clean_rgb = bleed_alpha_edges(rgb, alpha_f32, radius=4)
    a_u8 = np.clip(alpha_f32 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([clean_rgb, a_u8]), mode="RGBA").save(path, compress_level=3)


def _save_gray(path: Path, gray_f32: np.ndarray) -> None:
    u8 = np.clip(gray_f32 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, compress_level=3)


def _detect_layout(w: int, h: int) -> str:
    aspect = w / float(h)
    if aspect >= 2.05:
        return "wide-scroll"
    if aspect <= 0.64:
        return "tall-scroll"
    return "standard"


def _compute_zones(full_w: int, full_h: int, layout: str) -> List[Dict]:
    if layout == "wide-scroll":
        target_zone_w = max(800, int(round(full_h * 1.45)))
        overlap_ratio = 0.14
        step = max(256, int(round(target_zone_w * (1.0 - overlap_ratio))))
        num_zones = max(2, min(7, int(math.ceil((full_w - target_zone_w) / float(step))) + 1))
        if num_zones == 1:
            xs = [(0, full_w)]
        else:
            zone_w = min(full_w, max(512, int(round(full_w / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))))
            stride = (full_w - zone_w) / float(num_zones - 1)
            xs = []
            for i in range(num_zones):
                x0 = int(round(i * stride))
                x1 = min(full_w, x0 + zone_w)
                if i == num_zones - 1:
                    x1 = full_w
                    x0 = max(0, full_w - zone_w)
                xs.append((x0, x1))
        zones = []
        for i, (x0, x1) in enumerate(xs):
            ov_left = (xs[i - 1][1] - x0) / float(x1 - x0) if i > 0 else 0.0
            ov_right = (x1 - xs[i + 1][0]) / float(x1 - x0) if i < len(xs) - 1 else 0.0
            zones.append({
                "id": f"zone_{i}", "index": i, "x0": x0, "y0": 0, "x1": x1, "y1": full_h,
                "u0": round(x0 / float(full_w), 6), "u1": round(x1 / float(full_w), 6),
                "v0": 0.0, "v1": 1.0,
                "fadeLeft": round(max(0.0, ov_left), 4), "fadeRight": round(max(0.0, ov_right), 4),
                "fadeTop": 0.0, "fadeBottom": 0.0,
            })
        return zones
    if layout == "tall-scroll":
        target_zone_h = max(900, int(round(full_w * 1.15)))
        overlap_ratio = 0.14
        step = max(256, int(round(target_zone_h * (1.0 - overlap_ratio))))
        num_zones = max(2, min(5, int(math.ceil((full_h - target_zone_h) / float(step))) + 1))
        zone_h = min(full_h, max(512, int(round(full_h / (1.0 + (num_zones - 1) * (1.0 - overlap_ratio))))))
        stride = (full_h - zone_h) / float(max(1, num_zones - 1))
        ys = []
        for i in range(num_zones):
            y0 = int(round(i * stride))
            y1 = min(full_h, y0 + zone_h)
            if i == num_zones - 1:
                y1 = full_h
                y0 = max(0, full_h - zone_h)
            ys.append((y0, y1))
        zones = []
        for i, (y0, y1) in enumerate(ys):
            ov_top = (ys[i - 1][1] - y0) / float(y1 - y0) if i > 0 else 0.0
            ov_bot = (y1 - ys[i + 1][0]) / float(y1 - y0) if i < len(ys) - 1 else 0.0
            zones.append({
                "id": f"zone_{i}", "index": i, "x0": 0, "y0": y0, "x1": full_w, "y1": y1,
                "u0": 0.0, "u1": 1.0,
                "v0": round(y0 / float(full_h), 6), "v1": round(y1 / float(full_h), 6),
                "fadeLeft": 0.0, "fadeRight": 0.0,
                "fadeTop": round(max(0.0, ov_top), 4), "fadeBottom": round(max(0.0, ov_bot), 4),
            })
        return zones
    return [{
        "id": "zone_0", "index": 0, "x0": 0, "y0": 0, "x1": full_w, "y1": full_h,
        "u0": 0.0, "u1": 1.0, "v0": 0.0, "v1": 1.0,
        "fadeLeft": 0.0, "fadeRight": 0.0, "fadeTop": 0.0, "fadeBottom": 0.0,
    }]


def _fit_multiple8(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w, _ = rgb.shape
    longest = max(h, w)
    if longest > max_dim:
        s = max_dim / float(longest)
        nw = max(64, (int(round(w * s)) // 8) * 8)
        nh = max(64, (int(round(h * s)) // 8) * 8)
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    nw = max(64, (w // 8) * 8)
    nh = max(64, (h // 8) * 8)
    if nw != w or nh != h:
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return rgb


def _layer_label(idx: int, total: int) -> str:
    if idx == 0:
        return "空绢远天（背景层）"
    if idx == total - 1:
        return f"近景主石松亭（第 {idx + 1}/{total} 前景层）"
    frac = idx / float(max(total - 1, 1))
    if frac < 0.35:
        return f"远山烟波（第 {idx + 1}/{total} 远景层）"
    if frac < 0.68:
        return f"中远重峦聚落（第 {idx + 1}/{total} 中景层）"
    return f"中前峰崖林木（第 {idx + 1}/{total} 中前层）"

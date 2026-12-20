"""公共工具：归一化、盒式滤波、引导滤波、可视化与图像/深度读取。

pipeline 各模块与 experiments/ 共用，避免同名函数在多处重复定义。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

__all__ = [
    "percentile_norm",
    "box_filter",
    "guided_filter",
    "colorize",
    "label",
    "read_image",
    "load_depth16",
]


def percentile_norm(x: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """按分位数截断后归一化到 [0, 1]（float32）。"""
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0).astype(np.float32)


def box_filter(x: np.ndarray, r: int) -> np.ndarray:
    """(2r+1)² 均值滤波（反射边界）。"""
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 16, eps: float = 1e-2) -> np.ndarray:
    """He et al. 引导滤波，自实现版本（均值滤波实现，O(N)）。"""
    i, p = guide.astype(np.float32), src.astype(np.float32)
    mi, mp = box_filter(i, r), box_filter(p, r)
    cov = box_filter(i * p, r) - mi * mp
    var = box_filter(i * i, r) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return box_filter(a, r) * i + box_filter(b, r)


def colorize(norm: np.ndarray) -> np.ndarray:
    """[0, 1] 深度 → inferno 伪彩（亮 / 暖 = 近）。"""
    return cv2.applyColorMap((norm * 255).round().astype(np.uint8), cv2.COLORMAP_INFERNO)


def label(im: np.ndarray, text: str) -> np.ndarray:
    """在图像底部加 48px 黑条并写标题，便于拼对比图。"""
    im = cv2.copyMakeBorder(im, 0, 48, 0, 0, cv2.BORDER_CONSTANT, value=(28, 28, 28))
    cv2.putText(im, text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (238, 238, 238), 2, cv2.LINE_AA)
    return im


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """读取图像；失败时以中文提示退出。"""
    img = cv2.imread(str(path), flags)
    if img is None:
        raise SystemExit(f"图像读取失败：{path}")
    return img


def load_depth16(path: str | Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    """读取 16-bit 深度 PNG（亮 = 近），返回 float32 [0, 1]；必要时缩放到 (h, w)。"""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"深度图读取失败：{path}")
    if raw.dtype != np.uint16:
        raise SystemExit(f"期望 16-bit 深度图，实际 {raw.dtype}：{path}")
    if shape is not None and raw.shape[:2] != tuple(shape):
        raw = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return raw.astype(np.float32) / 65535.0

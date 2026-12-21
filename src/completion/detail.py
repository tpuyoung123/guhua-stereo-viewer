from __future__ import annotations

import cv2
import numpy as np


def generate_xuan_paper_grain(size: int = 512, seed: int = 42) -> np.ndarray:
    """
    Generate a seamless tileable Xuan-paper fiber micro-texture (uint8 grayscale centered ~128)
    for subtle tactile enhancement when zooming into paintings.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)

    # Multi-scale directional fibers (horizontal & vertical woven paper fibers)
    f_horiz = cv2.GaussianBlur(base, (0, 0), sigmaX=6.0, sigmaY=0.8)
    f_vert = cv2.GaussianBlur(base, (0, 0), sigmaX=0.8, sigmaY=5.0)
    f_fine = cv2.GaussianBlur(base, (0, 0), sigmaX=1.2, sigmaY=1.2)

    grain = 0.45 * f_horiz + 0.35 * f_vert + 0.20 * f_fine
    grain = grain / (np.std(grain) + 1e-6)
    return np.clip(128.0 + grain * 24.0, 0, 255).astype(np.uint8)


def extract_high_freq_detail(uhd_rgb: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """
    Extract normalized high-frequency brushstroke detail map (uint8 centered at 128)
    between the UHD texture and the base-resolution paint.
    """
    h, w, _ = uhd_rgb.shape
    base_up = cv2.resize(base_rgb, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    diff = uhd_rgb.astype(np.float32) - base_up
    # Amplify subtle brush texture slightly so 8-bit storage keeps precision
    return np.clip(128.0 + diff * 1.5, 0, 255).astype(np.uint8)

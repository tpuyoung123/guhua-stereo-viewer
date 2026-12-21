"""Alpha edge bleed helper."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def bleed_alpha_edges(rgb: np.ndarray, alpha_f32: np.ndarray, radius: int = 4) -> np.ndarray:
    solid = alpha_f32 > 0.25
    if np.all(solid) or not np.any(solid):
        return rgb
    _, idx = ndimage.distance_transform_edt(~solid, return_indices=True)
    bleed_zone = (~solid) & (
        cv2.dilate(
            solid.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)),
        ) > 0
    )
    out = rgb.copy()
    out[bleed_zone] = rgb[idx[0][bleed_zone], idx[1][bleed_zone]]
    return out

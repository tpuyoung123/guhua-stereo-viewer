from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from ..core.config import PipelineConfig
from ..depth.estimator import guided_filter


@dataclass
class DepthLayerSpec:
    """Single depth layer (ordered 0=farthest background ... N-1=nearest foreground)."""

    index: int
    depth_min: float
    depth_max: float
    depth_mean: float
    visible_mask: np.ndarray
    # Crisp 1-2px anti-aliased silhouette of TRUE visible foreground (used in Exploded View!)
    crisp_visible: np.ndarray
    # Thin 2px contour rim along crisp_visible (subtle museum glass-layer edge highlight)
    silhouette_rim: np.ndarray
    # Full dilated alpha support for normal browsing (zero holes at large rotation angles!)
    render_alpha: np.ndarray
    inpaint_mask: np.ndarray
    synthesized_mask: np.ndarray
    layer_depth: np.ndarray


def compute_global_depth_thresholds(
    depth: np.ndarray,
    num_layers: int,
    top_sky_mask: Optional[np.ndarray] = None,
) -> List[float]:
    """
    Compute globally consistent depth thresholds across all non-sky painted regions,
    allocating extra resolution to mid/far mountains, villages, and pavilions.
    """
    if num_layers <= 1:
        return [0.0, 1.0001]

    if top_sky_mask is not None and np.any(top_sky_mask == 0):
        valid = depth[top_sky_mask == 0].astype(np.float32)
    else:
        valid = depth.reshape(-1).astype(np.float32)

    step = max(1, valid.size // 80000)
    samples = valid[::step].reshape(-1, 1)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(
        samples, num_layers, None, criteria, attempts=5, flags=cv2.KMEANS_PP_CENTERS
    )
    centers = np.sort(centers.reshape(-1))

    quantiles = np.linspace(0.0, 1.0, num_layers + 1)[1:-1]
    q_thresh = np.quantile(samples, quantiles)
    k_thresh = 0.5 * (centers[:-1] + centers[1:])
    raw_thresh = 0.58 * k_thresh + 0.42 * q_thresh

    # Refine thresholds locally toward strongest depth-discontinuity silhouettes
    gx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    hist, bin_edges = np.histogram(valid, bins=128, range=(0.0, 1.0))
    grad_hist, _ = np.histogram(depth, bins=128, range=(0.0, 1.0), weights=grad_mag)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    score = (grad_hist / (grad_hist.max() + 1e-6)) - 0.35 * (hist / (hist.max() + 1e-6))

    refined = [0.0]
    for t in raw_thresh:
        win = np.abs(bin_centers - t) <= 0.04
        if np.any(win):
            best_idx = int(np.argmax(np.where(win, score, -1e9)))
            refined.append(float(bin_centers[best_idx]))
        else:
            refined.append(float(t))
    refined.append(1.0001)

    min_gap = 0.055 if num_layers >= 5 else 0.065
    for i in range(1, len(refined) - 1):
        refined[i] = max(refined[i], refined[i - 1] + min_gap)
        refined[i] = min(refined[i], refined[-1] - min_gap * (len(refined) - 1 - i))
    return refined


def _remove_tiny_islands(label_map: np.ndarray, num_layers: int, min_pixels: int) -> np.ndarray:
    cleaned = label_map.copy()
    for layer_idx in range(num_layers):
        mask = (cleaned == layer_idx).astype(np.uint8)
        num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = np.zeros_like(mask, dtype=bool)
        for cid in range(1, num_labels):
            if stats[cid, cv2.CC_STAT_AREA] < min_pixels:
                small |= (comp_map == cid)
        if np.any(small):
            fallback = layer_idx - 1 if layer_idx > 0 else 1
            cleaned[small] = fallback
    return cleaned


def _extrapolate_layer_depth(
    layer_depth: np.ndarray,
    known_mask: np.ndarray,
    fill_mask: np.ndarray,
    fallback_val: float,
) -> np.ndarray:
    out = layer_depth.copy().astype(np.float32)
    known = known_mask.astype(bool)
    fill = fill_mask.astype(bool)
    if not np.any(fill):
        return out
    if not np.any(known):
        out[fill] = fallback_val
        return out

    _, nearest_indices = ndimage.distance_transform_edt(~known, return_indices=True)
    nearest_vals = layer_depth[nearest_indices[0], nearest_indices[1]]
    out[fill] = nearest_vals[fill]

    smooth = out.copy()
    for sigma in (12.0, 5.0, 2.0):
        blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=sigma)
        smooth = np.where(known, layer_depth, blurred)
    return np.clip(smooth, 0.0, 1.0).astype(np.float32)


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


def _edge_snapped_segmentation_depth(depth: np.ndarray, rgb_guide: Optional[np.ndarray]) -> np.ndarray:
    """
    Create a region-coherent, piecewise-smooth version of depth strictly for CLEAN layer cutting:
    iteratively runs color-guided edge-preserving smoothing so each cohesive mountain peak,
    village, or pine cluster converges to a uniform plateau and cuts fall on real silhouettes
    rather than fuzzy mid-slope bands! (Original fine depth is still kept for 3D vertex relief!)
    """
    if rgb_guide is None:
        return depth
    gray = cv2.cvtColor(rgb_guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_guide, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Emphasize blue-green mineral peaks vs ochre valleys
    chroma_guide = (0.60 * gray + 0.40 * np.clip(np.abs(lab[..., 2] - 128.0) / 56.0, 0.0, 1.0)).astype(np.float32)

    seg_d = depth.astype(np.float32).copy()
    for r, eps in ((12, 1.5e-3), (8, 8e-4), (5, 4e-4)):
        seg_d = guided_filter(chroma_guide, seg_d, radius=r, eps=eps)
    return np.clip(seg_d, 0.0, 1.0).astype(np.float32)


def segment_depth_layers(
    depth: np.ndarray,
    config: PipelineConfig,
    rgb_guide: Optional[np.ndarray] = None,
    fixed_thresholds: Optional[List[float]] = None,
    top_sky_mask: Optional[np.ndarray] = None,
) -> Tuple[List[DepthLayerSpec], List[float], np.ndarray]:
    """
    Split a depth map into N continuous curved layers (0=farthest ... N-1=nearest),
    producing BOTH:
      - Full 64px dilated support (`render_alpha`) for seamless large-angle normal browsing
      - Razor-sharp decoupled `crisp_visible` + `silhouette_rim` for crystal-clear Exploded 3D View!
    """
    h, w = depth.shape
    num_layers = max(2, config.num_layers)
    thresholds = fixed_thresholds or compute_global_depth_thresholds(depth, num_layers, top_sky_mask)

    # Use region-coherent edge-snapped depth for cutting clean mountain silhouettes
    seg_depth = _edge_snapped_segmentation_depth(depth, rgb_guide)

    label_map = np.zeros((h, w), dtype=np.int32)
    for i in range(num_layers):
        lo, hi = thresholds[i], thresholds[i + 1]
        label_map[(seg_depth >= lo) & (seg_depth < hi)] = i
    label_map[seg_depth >= thresholds[-2]] = num_layers - 1

    # Strictly force top-connected silk sky into Layer 0 (eliminates floating top sky scraps!)
    if top_sky_mask is not None:
        label_map[top_sky_mask > 0] = 0

    min_pixels = max(72, int(h * w * config.min_component_ratio))
    label_map = _remove_tiny_islands(label_map, num_layers, min_pixels)

    scale_ref = max(h, w) / 1024.0
    dilate_r = max(22, int(round(config.dilation_px * scale_ref)))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    seam_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    gray_guide = (
        cv2.cvtColor(rgb_guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        if rgb_guide is not None
        else None
    )

    layers: List[DepthLayerSpec] = []
    for i in range(num_layers):
        visible = (label_map == i).astype(np.uint8)
        closer = (label_map > i).astype(np.uint8)

        if i == 0:
            support = np.ones((h, w), dtype=np.uint8)
            inpaint_mask = cv2.dilate(closer, small_kernel, iterations=1)
        else:
            visible_dilated = cv2.dilate(visible, dilate_kernel, iterations=1)
            occluded_band = (visible_dilated & closer).astype(np.uint8)
            support = np.clip(visible | occluded_band, 0, 1).astype(np.uint8)
            inpaint_mask = cv2.dilate(occluded_band, small_kernel, iterations=1) & support
            seam = cv2.dilate(closer, seam_kernel)
            inpaint_mask = np.where((visible == 1) & (seam == 0), 0, inpaint_mask).astype(np.uint8)

        # 1. Full browsing alpha (includes 64px hidden support under closer occluders)
        if i == 0:
            render_alpha = np.ones((h, w), dtype=np.float32)
            crisp_visible = np.ones((h, w), dtype=np.float32)
            silhouette_rim = np.zeros((h, w), dtype=np.float32)
        else:
            supp_f = support.astype(np.float32)
            if gray_guide is not None:
                matted = guided_filter(gray_guide, supp_f, radius=4, eps=6e-4)
                render_alpha = np.clip((matted - 0.14) / 0.72, 0.0, 1.0)
            else:
                render_alpha = cv2.GaussianBlur(supp_f, (0, 0), sigmaX=1.3)
            core = cv2.erode(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            render_alpha = np.clip(np.maximum(render_alpha, core.astype(np.float32)), 0.0, 1.0).astype(np.float32)

            # 2. Razor-sharp decoupled crisp silhouette for Exploded 3D View!
            # Only covers this layer's TRUE visible mountain/tree/pavilion silhouette (no 64px overhang fog!)
            vis_f = visible.astype(np.float32)
            if gray_guide is not None:
                vis_matted = guided_filter(gray_guide, vis_f, radius=3, eps=4e-4)
                # Tight contrast ramp -> crisp 1-2px anti-aliased edge, zero muddy fade!
                crisp_visible = np.clip((vis_matted - 0.25) / 0.50, 0.0, 1.0).astype(np.float32)
            else:
                crisp_visible = np.clip(cv2.GaussianBlur(vis_f, (0, 0), sigmaX=0.9), 0.0, 1.0).astype(np.float32)

            # Subtle 2px contour rim along the crisp silhouette for museum glass-layer separation
            vis_bin = (crisp_visible > 0.45).astype(np.uint8)
            rim = cv2.morphologyEx(vis_bin, cv2.MORPH_GRADIENT, rim_kernel).astype(np.float32)
            silhouette_rim = np.clip(cv2.GaussianBlur(rim, (0, 0), sigmaX=0.8), 0.0, 1.0).astype(np.float32)

        if np.any(visible):
            d_vals = depth[visible == 1]
            d_min, d_max, d_mean = float(d_vals.min()), float(d_vals.max()), float(d_vals.mean())
        else:
            d_min = float(thresholds[i])
            d_max = float(min(1.0, thresholds[i + 1]))
            d_mean = 0.5 * (d_min + d_max)

        # Retain full fine-scale original depth inside visible regions for crisp 3D relief
        known_clean = (visible == 1) & (inpaint_mask == 0)
        layer_depth = _extrapolate_layer_depth(
            depth,
            known_mask=known_clean,
            fill_mask=~known_clean,
            fallback_val=d_mean,
        )
        margin = 0.035
        layer_depth = np.clip(layer_depth, max(0.0, d_min - margin), min(1.0, d_max + margin))

        synthesized_mask = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), sigmaX=1.8)

        layers.append(
            DepthLayerSpec(
                index=i,
                depth_min=d_min,
                depth_max=d_max,
                depth_mean=d_mean,
                visible_mask=visible,
                crisp_visible=crisp_visible,
                silhouette_rim=silhouette_rim,
                render_alpha=render_alpha,
                inpaint_mask=inpaint_mask,
                synthesized_mask=np.clip(synthesized_mask, 0.0, 1.0),
                layer_depth=layer_depth,
            )
        )

    return layers, thresholds, label_map

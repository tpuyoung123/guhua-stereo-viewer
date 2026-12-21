"""
True-Depth Occlusion-Aware LDI Layering (`src/layering/ldi.py`)
===================================================================================
Solves the fundamental 2.5D Chinese painting dilemma:
  * Continuous surfaces (receding lakes, river basins, sloping hills, gradual atmospheric
    mist fading by ink lightness) MUST remain 100% seamless and continuous — ZERO staircase
    cuts, ZERO blurry bands across water!
  * Real occlusion silhouettes (mountain ridge over far peak, peak over sky, willow branches
    over river, bridge/pavilion/boat over water, cliff over mist chasm) MUST tear cleanly
    with 1px razor-sharp opaque edges, zero rubber-sheet stretching, and angle-bounded
    SDXL-inpainted hidden background continuation!

Mathematical Invariant:
  Every sheet `i` stores TRUE CONTINUOUS DEPTH `D_i(x, y)` (NO flat-card quantization, NO
  artificial `layerGap` cliff!).
  - Across a Type-1 CONTINUOUS boundary (|ΔD| < occ_thresh):
      Sheet `i` extends 12px under Sheet `i+1` with EXACT original RGB & EXACT original depth
      `D(x,y)` (ZERO inpainting!), while Sheet `i+1` feathers gently (sigma=1.2px) over it.
      Because both sheets share identical 3D coordinates (x, y, D(x,y)) and identical RGB,
      the boundary is MATHEMATICALLY INVISIBLE at every yaw, pitch, and zoom!
  - Across a Type-2 TRUE OCCLUSION boundary (|ΔD| >= occ_thresh):
      Sheet `i` (far side) extends behind the occluder by an angle-bounded hidden band
      (width proportional to ΔD, 24..64px) with smoothly extrapolated FAR depth and clean
      LaMa + tiled SDXL-Inpainting (context strictly isolated from foreground ink!).
      Sheet `i+1` (near side) extrapolates its own NEAR depth outward by 16px across alpha=0
      (so WebGL mesh triangles NEVER sag or rubber-stretch!) and clips at a razor-sharp
      0.55px anti-aliased silhouette!
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


logger = logging.getLogger(__name__)

@dataclass
class LDISheet:
    index: int
    depth_min: float
    depth_max: float
    depth_mean: float
    visible_mask: np.ndarray        # uint8 (H, W) 0/1: exact owned visible pixels
    cont_overlap_mask: np.ndarray   # uint8 (H, W) 0/1: Type-1 continuous real-pixel overlap
    inpaint_mask: np.ndarray        # uint8 (H, W) 0/1: Type-2 true-occlusion hidden band to inpaint
    context_exclude: np.ndarray     # uint8 (H, W) 0/1: halo strip excluded from inpainting context
    render_alpha: np.ndarray        # float32 (H, W) [0..1]
    crisp_visible: np.ndarray       # float32 (H, W) [0..1] for Exploded View
    silhouette_rim: np.ndarray      # float32 (H, W) [0..1]
    layer_depth: np.ndarray         # float32 (H, W) [0..1] true continuous depth + safe outward ext
    synth_mask_soft: np.ndarray     # float32 (H, W) [0..1] where RGB is synthesized (not original)
    occ_coverage: float             # fraction of pixels needing Type-2 inpainting
    major_occ_px: int = 0           # occlusion border pixels kept as Type-2 hidden-band boundaries
    thin_occ_px: int = 0            # needle/fragment border pixels demoted to Type-1 feathered overlap


def _nearest_extrapolate_float(values: np.ndarray, valid_mask: np.ndarray, max_dist: int = 20) -> np.ndarray:
    """
    Fast exact nearest-valid-pixel extrapolation of a float32 field into invalid pixels
    (within `max_dist` pixels, using OpenCV distanceTransformWithLabels).
    """
    valid_u8 = (valid_mask > 0).astype(np.uint8)
    if valid_u8.all() or not valid_u8.any():
        return values.copy()

    inv = 1 - valid_u8
    dist, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # OpenCV labels are 1-based indices into row-major coordinates of zero pixels (i.e. valid_u8 == 1)
    ys, xs = np.nonzero(valid_u8)
    flat_vals = values[ys, xs]
    idx = np.clip(labels - 1, 0, len(flat_vals) - 1)
    nearest = flat_vals[idx]

    out = np.where(valid_u8 > 0, values, nearest).astype(np.float32)
    if max_dist > 0:
        # Smooth the extrapolated exterior gently so vertex interpolation stays silky smooth
        smooth_ext = cv2.GaussianBlur(out, (0, 0), 1.8)
        out = np.where(valid_u8 > 0, values, smooth_ext).astype(np.float32)
    return out


def _smooth_exterior_depth(values: np.ndarray, support_mask: np.ndarray, guard_px: int = 24) -> np.ndarray:
    """Diffuse support depth smoothly across the alpha==0 exterior while holding a constant-depth
    guard band around silhouettes so coarse mesh triangles crossing alpha edges stay flat."""
    sup = support_mask > 0
    if sup.all() or not sup.any():
        return values.copy()
    nearest = _nearest_extrapolate_float(values, support_mask, max_dist=0)
    dist = cv2.distanceTransform((~sup).astype(np.uint8), cv2.DIST_L2, 5)
    guard = (~sup) & (dist <= float(guard_px))
    cur = nearest
    for sigma in (32.0, 16.0, 8.0, 4.0, 2.0):
        blurred = cv2.GaussianBlur(cur, (0, 0), sigma)
        cur = np.where(sup, values, blurred)
        if guard_px > 0:
            cur = np.where(guard, nearest, cur)
    return np.clip(cur, 0.0, 1.0).astype(np.float32)


def resize_zone_label_depth(
    depth_ref: np.ndarray,
    labels_ref: np.ndarray,
    rx0: int,
    ry0: int,
    rx1: int,
    ry1: int,
    bw: int,
    bh: int,
    num_layers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Majority-vote label resample with depth averaged only over source pixels of the winning label."""
    crop_d = depth_ref[ry0:ry1, rx0:rx1].astype(np.float32)
    crop_l = labels_ref[ry0:ry1, rx0:rx1].astype(np.int32)
    interp = cv2.INTER_AREA if (rx1 - rx0) > bw else cv2.INTER_LINEAR
    votes, nums = [], []
    for k in range(num_layers):
        m = (crop_l == k).astype(np.float32)
        votes.append(cv2.resize(m, (bw, bh), interpolation=interp))
        nums.append(cv2.resize(crop_d * m, (bw, bh), interpolation=interp))
    votes = np.stack(votes, axis=-1)
    z_labels = np.argmax(votes, axis=-1).astype(np.int32)
    z_depth = np.zeros((bh, bw), dtype=np.float32)
    wsum = np.zeros((bh, bw), dtype=np.float32)
    for k in range(num_layers):
        sel = (z_labels == k) & (votes[..., k] > 1e-4)
        den = np.maximum(votes[..., k], 1e-4)
        z_depth[sel] = nums[k][sel] / den[sel]
        wsum[sel] = votes[..., k][sel]
    fallback = cv2.resize(crop_d, (bw, bh), interpolation=interp)
    z_depth = np.where(wsum > 1e-4, z_depth, fallback).astype(np.float32)
    return z_depth, z_labels


def _harmonic_extrapolate_depth(
    depth: np.ndarray,
    known_mask: np.ndarray,
    fill_mask: np.ndarray,
    far_cap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Smoothly extrapolates background depth from `known_mask` into `fill_mask` (hidden occluded band),
    strictly NEVER sampling foreground pixels, and optionally capping below `far_cap` so the hidden
    background never pokes forward through the occluder!
    """
    if not fill_mask.any() or not known_mask.any():
        return depth.copy()

    # Start from nearest-known extrapolation (handles wide bands cleanly without Telea boundary artifacts)
    base = _nearest_extrapolate_float(depth, known_mask, max_dist=0)

    # Multi-scale masked diffusion inside `fill_mask` (smooth harmonic continuation!)
    cur = base.copy()
    fm = fill_mask > 0
    km = known_mask > 0
    for sigma in (16.0, 8.0, 4.0, 2.0):
        blurred = cv2.GaussianBlur(cur, (0, 0), sigma)
        cur = np.where(km, depth, np.where(fm, blurred, cur))

    if far_cap is not None:
        cur = np.where(fm, np.minimum(cur, far_cap), cur)
    return np.clip(cur, 0.0, 1.0).astype(np.float32)




def filter_major_occlusion_border(
    occ_border: np.ndarray,
    near_mask: np.ndarray,
    thick_radius: int = 2,
    min_area_frac: float = 0.0002,
    min_px_abs: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep Type-2 occlusion borders on thick occluders; demote needle-scale fragments to Type-1 overlap."""
    occ = occ_border.astype(bool)
    if not occ.any():
        return np.zeros_like(occ), np.zeros_like(occ)
    near = near_mask > 0
    major_near = near
    if thick_radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(thick_radius) + 1, 2 * int(thick_radius) + 1))
        major_near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
        if not major_near.any():
            k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            major_near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, k1) > 0
    if not major_near.any():
        return np.zeros_like(occ), occ
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    major = occ & (cv2.dilate(major_near.astype(np.uint8), kd) > 0)
    h, w = occ.shape
    min_px = max(int(min_px_abs), int(round(float(min_area_frac) * h * w)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(major.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(occ)
    for cid in range(1, n):
        if int(st[cid, cv2.CC_STAT_AREA]) >= min_px:
            keep |= cc == cid
    return keep, occ & ~keep






def extract_zone_ldi_sheets(
    depth: np.ndarray,
    label_map: np.ndarray,
    num_layers: int,
    thresholds: List[float],
    occ_thresh: float = 0.04,
    max_parallax_px: int = 58,
    cont_overlap_px: int = 12,
    occ_min_thick_r: int = 2,
    occ_min_border_frac: float = 0.0002,
    thin_overlap_px: int = 4,
    foreground_mask: Optional[np.ndarray] = None,
) -> List[LDISheet]:
    """
    Constructs the exact LDI sheets for a single zone from its true continuous depth `depth`
    and globally consistent `label_map`.
    """
    h, w = depth.shape[:2]
    k3 = np.ones((3, 3), np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    # Parallax pixel scaling: at depthScale=0.44, yaw=22 deg (~tan=0.40), 1.0 depth span shifts ~0.09*H px
    parallax_px_per_unit = max(90.0, float(min(h, w)) * 0.125)

    sheets: List[LDISheet] = []
    for i in range(num_layers):
        vis = (label_map == i).astype(np.uint8)
        above = (label_map > i).astype(np.uint8)
        below = (label_map < i).astype(np.uint8)

        d_min = float(thresholds[i])
        d_max = float(min(1.0, thresholds[i + 1]))
        d_mean = float(np.median(depth[vis > 0])) if vis.any() else 0.5 * (d_min + d_max)

        # ---- Classify boundary between `vis` (sheet i) and `above` (closer sheets > i) ----
        #   Type-2 True Occlusion: depth jump >= occ_thresh (or sheet 0 sky behind terrain)
        #   Type-1 Continuous:     depth jump <  occ_thresh (smooth lake / gradual slope)
        if i == 0:
            # Layer 0 (Sky / Far Horizon Backdrop): ALWAYS occluded behind mountains!
            inpaint_mask = above.copy()
            cont_overlap = np.zeros((h, w), dtype=np.uint8)
            context_exclude = np.zeros((h, w), dtype=np.uint8)
            render_alpha = np.ones((h, w), dtype=np.float32)
            crisp_vis = cv2.GaussianBlur(vis.astype(np.float32), (0, 0), 0.7)
            sil_rim = np.zeros((h, w), dtype=np.float32)
            # Layer 0 stays flat at true sky depth (0.015) so padded outer rims never distort
            layer_depth = np.full((h, w), 0.015, dtype=np.float32)
            if vis.any():
                # Keep gentle continuous depth on any faint far mist/horizon assigned to layer 0
                l0_d = np.where(vis > 0, np.clip(depth, 0.010, 0.08), 0.015).astype(np.float32)
                layer_depth = cv2.GaussianBlur(l0_d, (0, 0), 2.5)
            synth_soft = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), 1.5)
            major_occ_px = 0
            thin_occ_px = 0
        else:
            # Find border strip on `above` directly touching `vis`
            vis_dil = cv2.dilate(vis, k_border) > 0
            above_border = (above > 0) & vis_dil

            # Compute local depth jump right across the boundary between `above` (near) and `vis` (far)
            d_near_local = cv2.dilate(np.where(above > 0, depth, 0.0).astype(np.float32), k5)
            d_far_local = cv2.erode(np.where(vis > 0, depth, 1.0).astype(np.float32), k5)
            border_jump = np.where(above_border, np.maximum(0.0, d_near_local - d_far_local), 0.0).astype(np.float32)

            fg_above = None
            if foreground_mask is not None and foreground_mask.shape == (h, w):
                fg_above = (foreground_mask > 0) & (above > 0)
            occ_border_raw = above_border & (border_jump >= float(occ_thresh))
            if fg_above is not None:
                # Solid foreground silhouettes (rocks/banks/architectures) are true occluders even when
                # the smoothed depth jump happens to be below occ_thresh.
                occ_border_raw |= above_border & fg_above
            occ_border, thin_border = filter_major_occlusion_border(
                occ_border_raw, above, thick_radius=occ_min_thick_r, min_area_frac=occ_min_border_frac
            )
            major_occ_px = int(occ_border.sum())
            thin_occ_px = int(thin_border.sum())
            cont_border = above_border & (~occ_border)

            # ---- Type-2 True Occlusion Hidden Band (angle-bounded, proportional to local ΔD!) ----
            if occ_border.any():
                # Propagate local border_jump outward into `above` via nearest-border pixel
                jump_prop = _nearest_extrapolate_float(border_jump, occ_border, max_dist=0)
                dist_from_occ = cv2.distanceTransform((~occ_border).astype(np.uint8), cv2.DIST_L2, 5)
                req_radius = np.clip(jump_prop * parallax_px_per_unit + 16.0, 24.0, float(max_parallax_px))
                inpaint_mask = ((above > 0) & (dist_from_occ <= req_radius)).astype(np.uint8)
                # Smoothly close tiny 1-2px gaps in the hidden band
                inpaint_mask = (cv2.morphologyEx(inpaint_mask, cv2.MORPH_CLOSE, k5) & above).astype(np.uint8)
                # Exclude a 3px halo on `vis` right next to `occ_border` from LaMa/SDXL context
                # so dark foreground willow/rock edges NEVER bleed into background inpainting!
                occ_halo = (cv2.dilate(occ_border.astype(np.uint8), k5) > 0) & (vis > 0)
                context_exclude = occ_halo.astype(np.uint8)
            else:
                inpaint_mask = np.zeros((h, w), dtype=np.uint8)
                context_exclude = np.zeros((h, w), dtype=np.uint8)

            # ---- Type-1 Continuous Overlap (REAL original pixels, ZERO inpainting!) ----
            if cont_border.any():
                dist_from_cont = cv2.distanceTransform((~cont_border).astype(np.uint8), cv2.DIST_L2, 5)
                # Only keep pixels that remain continuous in depth (never jump across a nearby occlusion!)
                cont_d_ref = _nearest_extrapolate_float(depth, vis > 0, max_dist=0)
                cont_overlap = (
                    (above > 0)
                    & (inpaint_mask == 0)
                    & (dist_from_cont <= float(cont_overlap_px))
                    & (np.abs(depth - cont_d_ref) < float(occ_thresh) * 1.15)
                ).astype(np.uint8)
                if fg_above is not None:
                    cont_overlap[fg_above] = 0
            else:
                cont_overlap = np.zeros((h, w), dtype=np.uint8)

            # Thin needle/twig occlusion borders are too small for clean inpainting: demote them to
            # feathered Type-1 real-pixel overlap so no fragmented hidden band is generated.
            thin_zone = np.zeros((h, w), dtype=np.uint8)
            if thin_border.any() and thin_overlap_px > 0:
                kt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(thin_overlap_px) + 1, 2 * int(thin_overlap_px) + 1))
                thin_zone = ((cv2.dilate(thin_border.astype(np.uint8), kt) > 0) & (above > 0) & (inpaint_mask == 0))
                if fg_above is not None:
                    thin_zone &= ~fg_above
                thin_zone = thin_zone.astype(np.uint8)
                if thin_zone.any():
                    cont_overlap = np.maximum(cont_overlap, thin_zone)

            # ---- True Continuous Layer Depth Map ----
            # 1. Exact original depth on `vis` and `cont_overlap`
            known_d_mask = (vis > 0) | (cont_overlap > 0)
            layer_depth = depth.copy()

            # 2. Smooth harmonic far-side depth extrapolation inside `inpaint_mask`
            #    Capped strictly below foreground depth - 0.025 so hidden background never pokes forward!
            if inpaint_mask.any() and known_d_mask.any():
                far_cap = np.maximum(0.02, depth - 0.025)
                layer_depth = _harmonic_extrapolate_depth(
                    layer_depth, known_mask=known_d_mask, fill_mask=(inpaint_mask > 0), far_cap=far_cap
                )

            # 3. Smooth diffusion of support depth across `alpha == 0` exterior
            #    CRITICAL: prevents WebGL mesh vertices outside a sharp peak or thin willow branch
            #    from sampling nearest-neighbor Voronoi ridges (silhouette bevel / rubber-stretch!).
            support = (known_d_mask | (inpaint_mask > 0)).astype(np.uint8)
            if support.any():
                layer_depth = _smooth_exterior_depth(layer_depth, support)

            # ---- Adaptive Render Alpha: Razor-sharp (0.55px) on Occlusion Edges, Silky (1.2px) on Continuous Edges! ----
            # Classify outer edge of `support` bordering `below` (farther sheets):
            sup_u8 = support
            below_adj = (cv2.dilate(below, k5) > 0) & (sup_u8 > 0)
            d_sup_local = cv2.dilate(np.where(sup_u8 > 0, depth, 0.0).astype(np.float32), k5)
            d_bel_local = cv2.erode(np.where(below > 0, depth, 1.0).astype(np.float32), k5)
            is_cont_outer = below_adj & ((d_sup_local - d_bel_local) < float(occ_thresh))
            if thin_zone.any():
                thin_soft = cv2.dilate(thin_zone.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                is_cont_outer = is_cont_outer | (thin_soft & (sup_u8 > 0))
            is_cont_zone = cv2.dilate(is_cont_outer.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
            is_cont_zone = cv2.GaussianBlur(is_cont_zone, (0, 0), 2.0)

            # Sharp opaque interior + 0.55px anti-aliased occlusion silhouette
            alpha_sharp = cv2.GaussianBlur(sup_u8.astype(np.float32), (0, 0), sigmaX=0.55)
            alpha_sharp = np.where(sup_u8 > 0, np.maximum(alpha_sharp, 0.992), alpha_sharp)
            # Smooth 1.25px cross-fade ONLY along Type-1 continuous seams (on top of sheet i-1's cont_overlap!)
            alpha_cont = cv2.GaussianBlur(sup_u8.astype(np.float32), (0, 0), sigmaX=1.25)
            # Slight 1px interior hold on continuous seam so there is never an alpha dip
            sup_erode = cv2.erode(sup_u8, k3)
            alpha_cont = np.where(sup_erode > 0, 1.0, alpha_cont)

            render_alpha = np.clip(alpha_sharp * (1.0 - is_cont_zone) + alpha_cont * is_cont_zone, 0.0, 1.0).astype(np.float32)
            # Crisp 0.65px visible mask for Exploded View (hides behind-occluder inpainted bands when exploded)
            crisp_vis = cv2.GaussianBlur(vis.astype(np.float32), (0, 0), sigmaX=0.65)
            crisp_vis = np.where(vis > 0, np.maximum(crisp_vis, 0.98), crisp_vis).astype(np.float32)

            # Silhouette rim highlight for Exploded View
            vis_dil_r = cv2.dilate(vis, k3)
            vis_ero_r = cv2.erode(vis, k3)
            rim = np.clip((vis_dil_r - vis_ero_r).astype(np.float32), 0.0, 1.0)
            sil_rim = cv2.GaussianBlur(rim, (0, 0), 0.6).astype(np.float32)
            synth_soft = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), 1.3).astype(np.float32)

        sheets.append(
            LDISheet(
                index=i,
                depth_min=d_min,
                depth_max=d_max,
                depth_mean=d_mean,
                visible_mask=vis,
                cont_overlap_mask=cont_overlap,
                inpaint_mask=inpaint_mask,
                context_exclude=context_exclude,
                render_alpha=render_alpha,
                crisp_visible=crisp_vis,
                silhouette_rim=sil_rim,
                layer_depth=layer_depth,
                synth_mask_soft=synth_soft,
                occ_coverage=round(float(inpaint_mask.mean()), 4),
                major_occ_px=major_occ_px,
                thin_occ_px=thin_occ_px,
            )
        )

    return sheets

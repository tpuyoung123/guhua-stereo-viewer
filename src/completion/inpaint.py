from __future__ import annotations

import gc
import logging
import os
import urllib.request
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ..core.config import PipelineConfig

logger = logging.getLogger(__name__)

BIG_LAMA_URLS = (
    "https://modelscope.cn/models/seaair/big-lama/resolve/master/big-lama.pt",
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
)


def _prepare_layer_source(
    rgb: np.ndarray,
    visible_mask: np.ndarray,
    inpaint_mask: np.ndarray,
) -> np.ndarray:
    """
    Zero out pixels outside the layer's clean visible region before inpainting so
    closer foreground colors never leak across occlusion boundaries.
    """
    clean = (visible_mask == 1) & (inpaint_mask == 0)
    if np.all(clean):
        return rgb.copy()
    if not np.any(clean):
        return rgb.copy()

    # Pre-fill occluded pixels with smooth nearest-visible color (prevents dark halos)
    src = rgb.copy()
    hole = (~clean).astype(np.uint8)
    # Fast coarse telea seed for regions outside visible layer
    small_h = max(64, rgb.shape[0] // 4)
    small_w = max(64, rgb.shape[1] // 4)
    rgb_s = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    hole_s = cv2.resize(hole * 255, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
    seed_s = cv2.inpaint(rgb_s, hole_s, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    seed = cv2.resize(seed_s, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    src[~clean] = seed[~clean]
    return src


def traditional_inpaint_color(
    rgb: np.ndarray,
    visible_mask: np.ndarray,
    inpaint_mask: np.ndarray,
) -> np.ndarray:
    """
    Control Group B (Traditional Image Processing Baseline):
    Multi-scale OpenCV Telea Fast Marching + Navier-Stokes fusion with subtle paper-grain noise.
    """
    mask_u8 = (inpaint_mask > 0).astype(np.uint8) * 255
    if int(mask_u8.sum()) == 0:
        return rgb.copy()

    src = _prepare_layer_source(rgb, visible_mask, inpaint_mask)
    bgr = cv2.cvtColor(src, cv2.COLOR_RGB2BGR)

    # Combine Telea (fast marching) and Navier-Stokes for a clean classical baseline
    res_telea = cv2.inpaint(bgr, mask_u8, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    res_ns = cv2.inpaint(bgr, mask_u8, inpaintRadius=5, flags=cv2.INPAINT_NS)
    blended = cv2.addWeighted(res_telea, 0.68, res_ns, 0.32, 0)

    out_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    # Preserve exact original pixels outside inpaint mask
    soft = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), sigmaX=1.2)[..., None]
    final = rgb.astype(np.float32) * (1.0 - soft) + out_rgb.astype(np.float32) * soft
    return np.clip(final, 0, 255).astype(np.uint8)


class LaMaInpainter:
    """
    LaMa (Large Mask Inpainting with Fast Fourier Convolutions) for joint color + depth
    synthesis behind occluded foreground layers.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.backend_name = "traditional-fallback"

    def _ensure_lama_weight(self) -> str | None:
        self.config.models_dir.mkdir(parents=True, exist_ok=True)
        weight_path = self.config.models_dir / "big-lama.pt"
        if weight_path.exists() and weight_path.stat().st_size > 100_000_000:
            return str(weight_path)
        for url in BIG_LAMA_URLS:
            try:
                logger.info("Downloading big-lama.pt from %s ...", url)
                req = urllib.request.Request(url, headers={"User-Agent": "GuofengScroll3D/1.0"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    weight_path.write_bytes(resp.read())
                if weight_path.exists() and weight_path.stat().st_size > 100_000_000:
                    return str(weight_path)
            except Exception as exc:
                logger.warning("Failed downloading big-lama.pt from %s: %s", url, exc)
                weight_path.unlink(missing_ok=True)
        return None

    def _load(self) -> None:
        if self.model is not None or not self.config.use_lama:
            return
        try:
            local_weight = self._ensure_lama_weight()
            if local_weight:
                load_path = local_weight
                if not str(Path(local_weight).resolve()).isascii():
                    # torch.jit.load on Windows fails on non-ASCII absolute paths; relative ASCII paths work.
                    try:
                        rel = os.path.relpath(Path(local_weight).resolve(), Path.cwd())
                        if not rel.startswith("..") and rel.isascii():
                            load_path = rel
                    except ValueError:
                        pass
                os.environ["LAMA_MODEL"] = load_path
            from simple_lama_inpainting import SimpleLama

            logger.info("Loading LaMa inpainting model on %s", self.config.device)
            self.model = SimpleLama(device=torch.device(self.config.device))
            self.backend_name = "big-lama"
        except Exception as exc:
            logger.warning("Failed to load SimpleLama (%s), falling back to traditional.", exc)
            self.model = None
            self.backend_name = "traditional-fallback"

    def _run_lama_rgb(self, src_rgb: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        """Run LaMa on an RGB uint8 image and binary uint8 mask (0/255)."""
        h, w, _ = src_rgb.shape
        pil_img = Image.fromarray(src_rgb)
        pil_mask = Image.fromarray(mask_u8).convert("L")
        with torch.no_grad():
            res = self.model(pil_img, pil_mask)
        res_np = np.array(res.convert("RGB"))
        if res_np.shape[0] != h or res_np.shape[1] != w:
            res_np = res_np[:h, :w]
        return res_np

    def inpaint_layer(
        self,
        rgb: np.ndarray,
        layer_depth: np.ndarray,
        visible_mask: np.ndarray,
        inpaint_mask: np.ndarray,
        depth_min: float,
        depth_max: float,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Jointly inpaint occluded color and depth for a single layer.
        Returns (inpainted_rgb_uint8, inpainted_depth_float32, backend_name).
        """
        mask_u8 = (inpaint_mask > 0).astype(np.uint8) * 255
        if int(mask_u8.sum()) == 0:
            return rgb.copy(), layer_depth.copy(), self.backend_name

        self._load()
        if self.model is None:
            color = traditional_inpaint_color(rgb, visible_mask, inpaint_mask)
            return color, layer_depth.copy(), self.backend_name

        src = _prepare_layer_source(rgb, visible_mask, inpaint_mask)
        pred_rgb = self._run_lama_rgb(src, mask_u8)

        # Feather blend strictly on the inpainted region to keep visible brushstrokes untouched
        soft = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), sigmaX=1.5)[..., None]
        color_out = rgb.astype(np.float32) * (1.0 - soft) + pred_rgb.astype(np.float32) * soft
        color_out = np.clip(color_out, 0, 255).astype(np.uint8)

        # Joint depth continuation: feed normalized layer depth as 3-channel image into LaMa
        # so curved mountain slopes continue smoothly behind foreground occluders
        d_u8 = np.clip(layer_depth * 255.0, 0, 255).astype(np.uint8)
        d_rgb = np.repeat(d_u8[..., None], 3, axis=-1)
        pred_d_rgb = self._run_lama_rgb(d_rgb, mask_u8)
        pred_d = pred_d_rgb.mean(axis=-1).astype(np.float32) / 255.0

        # Blend with extrapolated layer_depth and clamp within safe layer bounds
        d_soft = soft[..., 0]
        d_out = layer_depth * (1.0 - d_soft) + (0.65 * pred_d + 0.35 * layer_depth) * d_soft
        margin = 0.045
        d_out = np.clip(d_out, max(0.0, depth_min - margin), min(1.0, depth_max + margin))
        return color_out, d_out.astype(np.float32), self.backend_name

    def release(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

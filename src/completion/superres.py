from __future__ import annotations

import gc
import logging
import urllib.request
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ..core.config import PipelineConfig

logger = logging.getLogger(__name__)

# Official lightweight Real-ESRGAN x2plus weight (~64MB) + HF mirror fallback
REALESRGAN_X2_URLS = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "https://hf-mirror.com/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth",
)
REALESRGAN_X2_NAME = "RealESRGAN_x2plus.pth"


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
    grain_u8 = np.clip(128.0 + grain * 24.0, 0, 255).astype(np.uint8)
    return grain_u8


def extract_high_freq_detail(sr_rgb: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """
    Extract normalized high-frequency brushstroke detail map (uint8 centered at 128)
    representing crisp details added by super-resolution.
    """
    h, w, _ = sr_rgb.shape
    base_up = cv2.resize(base_rgb, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    diff = sr_rgb.astype(np.float32) - base_up
    # Amplify subtle brush texture slightly so 8-bit storage keeps precision
    hf = np.clip(128.0 + diff * 1.5, 0, 255).astype(np.uint8)
    return hf


def _ink_enhance_fallback(rgb: np.ndarray, scale: int = 2) -> np.ndarray:
    """High-quality classical multi-scale Lanczos + edge-aware ink sharpening fallback."""
    h, w, _ = rgb.shape
    up = cv2.resize(rgb, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
    # Bilateral preserves smooth paper while sharpening ink edges
    smooth = cv2.bilateralFilter(up, d=5, sigmaColor=24, sigmaSpace=5)
    detail = up.astype(np.float32) - smooth.astype(np.float32)
    # Unsharp mask in luminance space to avoid chroma artifacts
    lab = cv2.cvtColor(up, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[..., 0]
    l_blur = cv2.GaussianBlur(l_chan, (0, 0), sigmaX=1.4)
    lab[..., 0] = np.clip(l_chan + 0.55 * (l_chan - l_blur), 0, 255)
    sharp = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    out = np.clip(sharp.astype(np.float32) + 0.25 * detail, 0, 255).astype(np.uint8)
    return out


class DetailEnhancer:
    """
    Real-ESRGAN x2plus super-resolution engine powered by Spandrel on CUDA with tiled
    inference (< 2.5GB VRAM on RTX 4060) and Guofeng ink-preserving blending.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.model_scale = 2
        self.backend_name = "lanczos-ink-fallback"

    def _ensure_weights(self) -> Path | None:
        self.config.models_dir.mkdir(parents=True, exist_ok=True)
        weight_path = self.config.models_dir / REALESRGAN_X2_NAME
        if weight_path.exists() and weight_path.stat().st_size > 10_000_000:
            return weight_path
        for url in REALESRGAN_X2_URLS:
            try:
                logger.info("Downloading RealESRGAN x2 weights from %s ...", url)
                req = urllib.request.Request(url, headers={"User-Agent": "GuofengScroll3D/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    weight_path.write_bytes(resp.read())
                if weight_path.exists() and weight_path.stat().st_size > 10_000_000:
                    return weight_path
            except Exception as exc:
                logger.warning("Could not download RealESRGAN from %s: %s", url, exc)
                weight_path.unlink(missing_ok=True)
        return None

    def _load(self) -> None:
        if self.model is not None or not self.config.use_superres:
            return
        weight_path = self._ensure_weights()
        if weight_path is None:
            return
        try:
            import spandrel

            desc = spandrel.ModelLoader(device=self.config.device).load_from_file(str(weight_path))
            desc.model.eval()
            if self.config.device == "cuda" and self.config.fp16:
                desc.model.half()
            self.model = desc.model
            self.model_scale = desc.scale
            self.backend_name = "RealESRGAN_x2plus"
            logger.info("Loaded %s (scale=%dx) on %s", self.backend_name, self.model_scale, self.config.device)
        except Exception as exc:
            logger.warning("Spandrel Real-ESRGAN load failed (%s), using classical enhancer.", exc)
            self.model = None
            self.backend_name = "lanczos-ink-fallback"

    def _infer_tiled(self, rgb: np.ndarray) -> np.ndarray:
        """Tile-based GPU super-resolution with overlap feathering to keep VRAM < 2.5GB."""
        h, w, _ = rgb.shape
        scale = self.model_scale
        tile = self.config.superres_tile_size
        pad = 24

        out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
        weight_acc = np.zeros((h * scale, w * scale, 1), dtype=np.float32)

        dtype = torch.float16 if (self.config.device == "cuda" and self.config.fp16) else torch.float32

        with torch.no_grad():
            for y in range(0, h, tile):
                for x in range(0, w, tile):
                    x0 = max(0, x - pad)
                    y0 = max(0, y - pad)
                    x1 = min(w, x + tile + pad)
                    y1 = min(h, y + tile + pad)

                    patch = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
                    t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(
                        device=self.config.device, dtype=dtype
                    )
                    sr_t = self.model(t).float().clamp(0.0, 1.0)
                    sr_patch = (sr_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0)

                    # Crop interior valid region back into output canvas
                    ox0, oy0 = x * scale, y * scale
                    ox1, oy1 = min(w, x + tile) * scale, min(h, y + tile) * scale
                    px0, py0 = (x - x0) * scale, (y - y0) * scale
                    px1, py1 = px0 + (ox1 - ox0), py0 + (oy1 - oy0)

                    out[oy0:oy1, ox0:ox1] += sr_patch[py0:py1, px0:px1]
                    weight_acc[oy0:oy1, ox0:ox1] += 1.0

        out /= np.maximum(weight_acc, 1.0)
        return np.clip(out, 0, 255).astype(np.uint8)

    def enhance(self, rgb: np.ndarray, scale: int = 2) -> Tuple[np.ndarray, str]:
        """
        Upscale an RGB image with authentic Guofeng brushstroke preservation.
        """
        self._load()
        h, w, _ = rgb.shape
        target_w, target_h = w * scale, h * scale

        if self.model is None:
            return _ink_enhance_fallback(rgb, scale=scale), self.backend_name

        sr = self._infer_tiled(rgb)
        if scale > self.model_scale:
            # Second pass for 4x ROI boost
            sr = self._infer_tiled(sr)
        if sr.shape[1] != target_w or sr.shape[0] != target_h:
            sr = cv2.resize(sr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        # Guofeng ink-preserving blend: prevent AI over-smoothing fine dry-brush texture
        alpha = self.config.ink_preserve_alpha
        if alpha > 0:
            lanczos = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            # Blend subtle original brush grain back in
            sr_f = sr.astype(np.float32) * (1.0 - alpha) + lanczos.astype(np.float32) * alpha
            sr = np.clip(sr_f, 0, 255).astype(np.uint8)

        return sr, self.backend_name

    def enhance_roi_pil(self, pil_img: Image.Image, scale: int = 2) -> Tuple[Image.Image, str]:
        """Fast ROI super-resolution helper for the FastAPI on-demand zoom refinement endpoint."""
        rgb = np.array(pil_img.convert("RGB"))
        sr, backend = self.enhance(rgb, scale=scale)
        return Image.fromarray(sr), backend

    def release(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

"""Depth Anything V2 单图深度推理（离线预处理）。

约定：模型输出的是 **相对逆深度（disparity）**，数值越大表示越近；
本脚本保存的 16-bit 深度图与 8-bit 可视化图都遵循"亮/大 = 近"。
若后续管线需要"亮 = 远"，请自行取反。

用法：
    python -m src.depth_infer assets/raw/xishan_crop_trees_2048.jpg \
        --model models/Depth-Anything-V2-Small-hf --size 1036 \
        --out outputs/depth_infer
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from ..core.common import colorize, percentile_norm


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_model(model_dir: str, device: str, dtype: str = "fp32"):
    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForDepthEstimation.from_pretrained(model_dir)
    if dtype != "fp32" and device == "cuda":
        model.to(DTYPES[dtype])
    model.to(device).eval()
    return processor, model


@torch.inference_mode()
def infer_disparity(processor, model, bgr: np.ndarray, size: int, device: str,
                    dtype: str = "fp32") -> np.ndarray:
    """返回与原图同尺寸的 float32 disparity（越大越近）。"""
    h, w = bgr.shape[:2]
    if w >= h:
        tw, th = size, max(14, round(size * h / w / 14) * 14)
    else:
        th, tw = size, max(14, round(size * w / h / 14) * 14)

    rgb = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), size={"height": th, "width": tw},
                       keep_aspect_ratio=False, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    if dtype != "fp32" and device == "cuda":
        inputs = {k: (v.to(DTYPES[dtype]) if v.is_floating_point() else v) for k, v in inputs.items()}
    out = model(**inputs)
    pred = torch.nn.functional.interpolate(
        out.predicted_depth.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    )
    return pred[0, 0].float().cpu().numpy()


@torch.inference_mode()
def infer_tta(processor, model, bgr: np.ndarray, size: int, device: str,
              dtype: str = "fp32", n_scales: int = 2) -> np.ndarray:
    """TTA：4 种翻转 × n 个尺度，各自按中位数归一后平均。"""
    scales = [((round(size * (1.0 + 0.5 * i)) // 14) * 14) for i in range(n_scales)]
    acc = []
    for s in scales:
        for hf, vf in ((False, False), (True, False), (False, True), (True, True)):
            im = bgr[:, ::-1] if hf else bgr
            im = im[::-1] if vf else im
            d = infer_disparity(processor, model, im, s, device, dtype)
            if hf:
                d = d[:, ::-1]
            if vf:
                d = d[::-1]
            acc.append(d / max(float(np.median(d)), 1e-6))
    return np.mean(acc, axis=0)


def save_outputs(bgr: np.ndarray, norm: np.ndarray, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_dir / f"{stem}_depth16.png"), (norm * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out_dir / f"{stem}_depth8.png"), (norm * 255).round().astype(np.uint8))

    vis = colorize(norm)
    cv2.imwrite(str(out_dir / f"{stem}_depth_color.png"), vis)

    # 原图与彩色深度图并排，便于目视对照
    pair = np.hstack([bgr, vis])
    scale = 1600 / pair.shape[1]
    if scale < 1:
        pair = cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / f"{stem}_side_by_side.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    ap = argparse.ArgumentParser(description="Depth Anything V2 单图深度推理（亮 = 近）")
    ap.add_argument("image")
    ap.add_argument("--model", default="models/Depth-Anything-V2-Small-hf")
    ap.add_argument("--size", type=int, default=1036, help="长边推理分辨率，建议 518 或 1036")
    ap.add_argument("--out", default="outputs/depth_infer")
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPES), help="显存不足时用 bf16")
    ap.add_argument("--tta", action="store_true", help="4 翻转 × 2 尺度测试时增强")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"无法读取图像：{args.image}")

    processor, model = load_model(args.model, args.device, args.dtype)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    disp = (infer_tta(processor, model, bgr, args.size, args.device, args.dtype)
            if args.tta else
            infer_disparity(processor, model, bgr, args.size, args.device, args.dtype))
    if args.device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        peak = float("nan")
    elapsed = time.perf_counter() - t0

    norm = percentile_norm(disp)
    stem = Path(args.image).stem
    save_outputs(bgr, norm, Path(args.out), stem)

    print(f"image      : {args.image}  {bgr.shape[1]}x{bgr.shape[0]}")
    print(f"model      : {args.model}  ({n_params:.1f}M params, {args.dtype})")
    print(f"infer size : {args.size}{' + TTA(4x2)' if args.tta else ''}")
    print(f"elapsed    : {elapsed*1000:.0f} ms")
    print(f"peak VRAM  : {peak:.0f} MB")
    print(f"disparity  : min={disp.min():.3f} max={disp.max():.3f} "
          f"p1={np.percentile(disp,1):.3f} p99={np.percentile(disp,99):.3f}")
    print(f"outputs    : {args.out}")


if __name__ == "__main__":
    main()

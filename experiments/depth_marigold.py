"""Marigold（扩散式单目深度）推理，作为第二深度源。

输出约定与 depth_infer.py 一致：16-bit PNG，数值大 = 近。

Marigold 的预测是仿射不变相对深度（数值大 = 近），与 DAV2 的 disparity 同向；
脚本内仍做一次方向自检（与可选参照深度求相关），为负则自动翻转。

注：探索阶段实验脚本，不参与主链路（实测有横向条纹伪影，结论见 README）。

用法：
    python -m experiments.depth_marigold assets/raw/xishan_crop_trees_2048.jpg \
        --model models/marigold-depth-lcm-v1-0 --steps 4 --ensemble 5 \
        --out outputs/experiments/marigold_test
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline.common import colorize, percentile_norm, read_image


def main() -> None:
    ap = argparse.ArgumentParser(description="Marigold 扩散式单目深度推理（探索实验，弃用）")
    ap.add_argument("image")
    ap.add_argument("--model", default="models/marigold-depth-lcm-v1-0")
    ap.add_argument("--steps", type=int, default=4, help="LCM 采样步数")
    ap.add_argument("--ensemble", type=int, default=5, help="多噪声平均次数")
    ap.add_argument("--size", type=int, default=768, help="推理分辨率（长边）")
    ap.add_argument("--ref", default=None, help="可选参照深度图，用于自动判断方向")
    ap.add_argument("--out", default="outputs/experiments/marigold_test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from diffusers import MarigoldDepthPipeline

    bgr = read_image(args.image)
    h, w = bgr.shape[:2]

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    pipe = MarigoldDepthPipeline.from_pretrained(args.model, torch_dtype=dtype, variant="fp16")
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=True)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pred = pipe(Image.fromarray(rgb), num_inference_steps=args.steps,
                ensemble_size=args.ensemble, processing_resolution=args.size,
                match_input_resolution=False).prediction
    if args.device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        peak = float("nan")
    elapsed = time.perf_counter() - t0

    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    pred = np.asarray(pred, dtype=np.float32)
    while pred.ndim > 2:
        pred = pred[0]
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)

    # 方向自检：与参照深度正相关则保持，负相关则翻转
    flipped = False
    if args.ref:
        ref = cv2.imread(args.ref, cv2.IMREAD_UNCHANGED)
        if ref is not None:
            ref = cv2.resize(ref.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            r = np.corrcoef(pred.ravel(), ref.ravel())[0, 1]
            if r < 0:
                pred = -pred
                flipped = True
            print(f"orientation: corr={r:+.3f} -> {'flipped' if flipped else 'kept'}")

    norm = percentile_norm(pred)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out / f"{stem}_depth16.png"), (norm * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / f"{stem}_depth_color.png"), colorize(norm))

    pair = np.hstack([bgr, colorize(norm)])
    pair = cv2.resize(pair, None, fx=1600 / pair.shape[1], fy=1600 / pair.shape[1],
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{stem}_side_by_side.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"model      : {args.model}")
    print(f"steps={args.steps}  ensemble={args.ensemble}  size={args.size}")
    print(f"elapsed    : {elapsed*1000:.0f} ms")
    print(f"peak VRAM  : {peak:.0f} MB")
    print(f"prediction : min={pred.min():.3f} max={pred.max():.3f}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

"""墨色深度先验 + 边缘引导自适应融合（第一版，保留为对照组/消融实验）。

主链路已升级为 depth_optimize.py：在明度/笔触密度/纵向位置之外加入饱和度、
DoG 笔触密度、留白·云雾·水面先验、三远构图参数与法线图输出。公共工具
（percentile_norm / guided_filter 等）已移到 pipeline/common.py。

思路：
1. InkPrior：中国画"墨分五色"——近浓远淡、近处笔触密、下方多为近景。
   由明度、笔触密度、纵向位置三项线性组合成 prior（值大 = 近）。
2. 自适应融合：模型局部结构强的地方信模型，平坦/云雾处信先验，
   融合系数 alpha 控制对模型的整体信任度。
3. 边缘引导：用原画明度做 guided filter 的引导图，把融合结果对齐到笔触边界。

用法：
    python -m src.ink_prior assets/raw/xishan_crop_trees_2048.jpg \
        --depth outputs/xishan_small/depth_model16.png \
        --alpha 0.35 --out outputs/ink_prior_test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..core.common import (box_filter, colorize, guided_filter, label, load_depth16,
                     percentile_norm, read_image)

# prior 三项权重：明度 / 笔触密度 / 纵向位置
W_LUM, W_TEX, W_VERT = 0.45, 0.30, 0.25


def ink_prior(bgr: np.ndarray, r_tex: int = 16) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """返回 (prior, 各分量)，prior 数值越大表示越近。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    # 近浓远淡：墨色越重越近
    lum = percentile_norm(1.0 - gray)

    # 笔触密度：局部梯度幅值均值，越密越近（远山/云雾笔触稀疏）
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tex = percentile_norm(box_filter(np.sqrt(gx * gx + gy * gy), r_tex))

    # 纵向位置：画面下方多为近景（高远/平远构图共性，权重最小）
    vert = np.tile(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (1, w))

    prior = W_LUM * lum + W_TEX * tex + W_VERT * vert
    return percentile_norm(prior, 0.5, 99.5), {"lum": lum, "tex": tex, "vert": vert}


def fuse(d_model: np.ndarray, prior: np.ndarray, bgr: np.ndarray,
         alpha: float = 0.35, r: int = 16, eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """自适应融合：alpha 是模型的信任下限，模型局部结构越强越信模型。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # 模型局部分辨率下给出的结构强度（深度梯度），作为"可信度"
    gx = cv2.Sobel(d_model, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_model, cv2.CV_32F, 0, 1, ksize=3)
    conf = percentile_norm(box_filter(np.sqrt(gx * gx + gy * gy), 8), 2, 98)

    w_model = alpha + (1.0 - alpha) * conf          # [alpha, 1]
    base = w_model * d_model + (1.0 - w_model) * prior

    fused = guided_filter(gray, base, r=r, eps=eps)  # 对齐到笔触边界
    return percentile_norm(fused, 0.5, 99.5), w_model


def main() -> None:
    ap = argparse.ArgumentParser(description="第一版墨色先验 + 边缘引导融合（消融对照）")
    ap.add_argument("image")
    ap.add_argument("--depth", required=True, help="16-bit 深度 PNG（亮=近）")
    ap.add_argument("--alpha", type=float, default=0.35, help="对模型深度的信任下限 0~1")
    ap.add_argument("--r", type=int, default=16, help="引导滤波半径")
    ap.add_argument("--eps", type=float, default=1e-2, help="引导滤波正则")
    ap.add_argument("--out", default="outputs/ink_prior_test")
    args = ap.parse_args()

    bgr = read_image(args.image)
    d_model = load_depth16(args.depth, bgr.shape[:2])

    prior, comps = ink_prior(bgr)
    fused, w_model = fuse(d_model, prior, bgr, args.alpha, args.r, args.eps)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    cv2.imwrite(str(out / f"{stem}_prior8.png"), (prior * 255).round().astype(np.uint8))
    cv2.imwrite(str(out / f"{stem}_prior_color.png"), colorize(prior))
    cv2.imwrite(str(out / f"{stem}_fused_depth16.png"), (fused * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / f"{stem}_fused_depth8.png"), (fused * 255).round().astype(np.uint8))
    cv2.imwrite(str(out / f"{stem}_fused_color.png"), colorize(fused))
    cv2.imwrite(str(out / f"{stem}_wmodel8.png"), (w_model * 255).round().astype(np.uint8))

    panels = [label(bgr.copy(), "original"), label(colorize(d_model), "DAV2-S"),
              label(colorize(prior), "InkPrior"), label(colorize(fused), f"fused a={args.alpha:g}")]
    row = np.hstack(panels)
    scale = 1800 / row.shape[1]
    row = cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{stem}_compare.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"alpha={args.alpha}  r={args.r}  eps={args.eps}")
    for k, v in comps.items():
        print(f"component {k:5s}: mean={v.mean():.3f} std={v.std():.3f}")
    print(f"prior      : mean={prior.mean():.3f}")
    print(f"model      : mean={d_model.mean():.3f}")
    print(f"fused      : mean={fused.mean():.3f}")
    print(f"mean w_model={w_model.mean():.3f}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

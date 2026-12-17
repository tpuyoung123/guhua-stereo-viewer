"""多深度源融合：逐像素中值 + 一致性加权（手动算法，CPU）。

不同深度模型在同一张画上的错误往往不相关：DAV2 把浓墨远山判近，扩散模型可能
在留白处乱猜。逐像素取中值可以去掉单源离群值；再用"偏离中值的距离"做一次
加权平均，让各源在自己有把握的像素上占更大权重。

同时输出逐像素分歧图（标准差），可直接说明哪些区域模型之间不一致。

注：探索阶段实验脚本，不参与主链路（实测多源融合为负收益，结论见 README）。

用法：
    python -m experiments.depth_fuse \
        --depth outputs/experiments/dav2_test_1036/xishan_crop_trees_2048_depth16.png \
                outputs/experiments/marigold_test/xishan_crop_trees_2048_depth16.png \
                outputs/experiments/moge_test/xishan_crop_trees_2048_depth16.png \
        --mode agree --out outputs/experiments/fused_multi
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from pipeline.common import colorize, label, load_depth16, percentile_norm


def main() -> None:
    ap = argparse.ArgumentParser(description="多深度源融合：逐像素中值 + 一致性加权（探索实验）")
    ap.add_argument("--depth", nargs="+", required=True, help="两个以上的 16-bit 深度图")
    ap.add_argument("--mode", choices=["median", "agree"], default="agree")
    ap.add_argument("--eps", type=float, default=0.01, help="一致性加权的正则项")
    ap.add_argument("--ref", default=None, help="可选参照深度图，仅用于打印相关性")
    ap.add_argument("--out", default="outputs/experiments/fused_multi")
    args = ap.parse_args()

    if len(args.depth) < 2:
        raise SystemExit("至少需要两个深度源")

    shape = load_depth16(args.depth[0]).shape[:2]

    names = [Path(p).parent.name for p in args.depth]
    stack = np.stack([percentile_norm(load_depth16(p, shape)) for p in args.depth])

    med = np.median(stack, axis=0).astype(np.float32)
    # 全局可靠度：与该源偏离中值的平均水平成反比（防止某个弱源在局部"自说自话"）
    dev = np.abs(stack - med[None]).reshape(len(stack), -1).mean(axis=1)
    rel = 1.0 / (1.0 + dev / max(float(np.median(dev)), 1e-6))
    if args.mode == "agree":
        diff = stack - med[None]
        w = 1.0 / (args.eps + diff * diff)
        w = np.minimum(w, 1.0 / args.eps) * rel[:, None, None]
        fused = (w * stack).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-8)
    else:
        fused = med
    fused = percentile_norm(fused.astype(np.float32))

    spread = stack.std(axis=0)
    spread_norm = percentile_norm(spread, 1, 99)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.depth[0]).stem.replace("_depth16", "")
    cv2.imwrite(str(out / f"{stem}_fused_depth16.png"), (fused * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / f"{stem}_fused_color.png"), colorize(fused))
    cv2.imwrite(str(out / f"{stem}_disagree8.png"), (spread_norm * 255).round().astype(np.uint8))
    cv2.imwrite(str(out / f"{stem}_disagree_color.png"),
                cv2.applyColorMap((spread_norm * 255).round().astype(np.uint8), cv2.COLORMAP_TURBO))

    panels = [label(colorize(d), n) for d, n in zip(stack, names)]
    panels.append(label(colorize(fused), f"fused {args.mode}"))
    panels.append(label(colorize(spread_norm), "disagreement"))
    row = np.hstack(panels)
    row = cv2.resize(row, None, fx=2000 / row.shape[1], fy=2000 / row.shape[1],
                     interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{stem}_compare.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"sources    : {', '.join(names)}  mode={args.mode}")
    for d, n, r in zip(stack, names, rel):
        print(f"{n:>12s}: mean|d-med|={np.mean(np.abs(d - med)):.4f}  std={d.std():.4f}  rel={r:.2f}")
    if args.ref:
        ref = percentile_norm(load_depth16(args.ref, shape))
        for d, n in zip(stack, names):
            print(f"corr({n}, ref) = {np.corrcoef(d.ravel(), ref.ravel())[0, 1]:+.3f}")
        print(f"corr(fused, ref) = {np.corrcoef(fused.ravel(), ref.ravel())[0, 1]:+.3f}")
    print(f"fused      : mean={fused.mean():.3f}  std={fused.std():.3f}")
    print(f"disagreement: mean={spread.mean():.3f}  p95={np.percentile(spread, 95):.3f}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

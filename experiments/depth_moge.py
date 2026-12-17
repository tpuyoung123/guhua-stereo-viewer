"""MoGe-2 单目几何推理：直接输出点图（point map）与深度。

与只给深度图的模型不同，MoGe 预测的是仿射不变的 3D 点图，可用于生成网格，
也能直接当作"每像素的 3D 坐标"送进分层/视差渲染。本脚本同时导出：
- 16-bit 深度（换算成逆深度，数值大 = 近，与 depth_infer.py 一致）
- 点图 + 相机内参 + 有效掩码（geometry.npz，供后续建网格）

注：探索阶段实验脚本，不参与主链路（实测有高频亮斑与景物错位，结论见 README）。

用法：
    python -m experiments.depth_moge assets/raw/xishan_crop_trees_2048.jpg \
        --model models/moge-2-vitb-normal/model.pt --size 1024 \
        --out outputs/experiments/moge_test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.common import colorize, percentile_norm, read_image


def install_utils3d_pt() -> None:
    """补齐 utils3d.pt 命名空间。

    PyPI 上的 utils3d 只是个空壳；MoGe 依赖的完整包在 GitHub（东八区下载不稳）。
    推理路径只用到两个函数，这里按 utils3d 的定义就地补齐（像素中心 +0.5，相机看 +Z）。
    """
    import types

    try:
        import utils3d
    except ImportError:  # 没装 utils3d 时补一个空模块
        utils3d = types.ModuleType("utils3d")
        sys.modules["utils3d"] = utils3d

    if hasattr(utils3d, "pt") and hasattr(utils3d.pt, "depth_map_to_point_map"):
        return

    mod = types.ModuleType("utils3d.pt")

    def intrinsics_from_focal_center(fx, fy, cx, cy, **_):
        ref = next(v for v in (fx, fy, cx, cy) if torch.is_tensor(v))

        def cast(v):
            return v.to(ref) if torch.is_tensor(v) else torch.tensor(v, device=ref.device, dtype=ref.dtype)

        fx, fy, cx, cy = cast(fx), cast(fy), cast(cx), cast(cy)
        m = torch.zeros(3, 3, device=ref.device, dtype=ref.dtype)
        m[0, 0], m[1, 1], m[0, 2], m[1, 2], m[2, 2] = fx, fy, cx, cy, 1
        return m

    def depth_map_to_point_map(depth, intrinsics=None, **_):
        h, w = depth.shape[-2:]
        if intrinsics is None:
            intrinsics = torch.eye(3, device=depth.device, dtype=depth.dtype)
        ys = torch.arange(h, device=depth.device, dtype=depth.dtype) + 0.5
        xs = torch.arange(w, device=depth.device, dtype=depth.dtype) + 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        x = (xx - intrinsics[0, 2]) / intrinsics[0, 0]
        y = (yy - intrinsics[1, 2]) / intrinsics[1, 1]
        return torch.stack([x * depth, y * depth, depth], dim=-1)

    mod.intrinsics_from_focal_center = intrinsics_from_focal_center
    mod.depth_map_to_point_map = depth_map_to_point_map
    utils3d.pt = mod
    sys.modules["utils3d.pt"] = mod


def main() -> None:
    ap = argparse.ArgumentParser(description="MoGe-2 单目几何推理（探索实验，弃用）")
    ap.add_argument("image")
    ap.add_argument("--model", default="models/moge-2-vitb-normal/model.pt")
    ap.add_argument("--size", type=int, default=1024, help="推理长边（14 的倍数）")
    ap.add_argument("--tokens", type=int, default=1800, help="ViT token 数，越大越细也越慢")
    ap.add_argument("--out", default="outputs/experiments/moge_test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    try:
        from moge.model.v2 import MoGeModel
    except ImportError:  # 没装 moge 时用项目内备份的源码
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models" / "moge-src"))
        from moge.model.v2 import MoGeModel
    install_utils3d_pt()

    bgr = read_image(args.image)
    h, w = bgr.shape[:2]

    size = max(14, round(args.size / 14) * 14)
    scale = size / max(h, w)
    tw, th = max(14, round(w * scale / 14) * 14), max(14, round(h * scale / 14) * 14)
    small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(args.device)

    model = MoGeModel.from_pretrained(args.model).to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.infer(tensor, num_tokens=args.tokens, use_fp16=args.device == "cuda")
    if args.device == "cuda":
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        peak = float("nan")
    elapsed = time.perf_counter() - t0

    depth = out["depth"].float().cpu().numpy()
    points = out["points"].float().cpu().numpy()
    intrinsics = out["intrinsics"].float().cpu().numpy()

    valid = np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float32)
    inv[valid] = 1.0 / depth[valid]
    inv_full = cv2.resize(inv, (w, h), interpolation=cv2.INTER_CUBIC)
    mask_full = cv2.resize(valid.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)

    norm = percentile_norm(inv_full)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(out_dir / f"{stem}_depth16.png"), (norm * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out_dir / f"{stem}_depth_color.png"), colorize(norm))
    cv2.imwrite(str(out_dir / f"{stem}_mask.png"), mask_full)

    np.savez(str(out_dir / f"{stem}_geometry.npz"),
             points=points.astype(np.float16), intrinsics=intrinsics, mask=valid)
    np.save(str(out_dir / f"{stem}_points.npy"), points.astype(np.float16))

    pair = np.hstack([bgr, colorize(norm)])
    pair = cv2.resize(pair, None, fx=1600 / pair.shape[1], fy=1600 / pair.shape[1],
                      interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / f"{stem}_side_by_side.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"model      : {args.model}  ({n_params:.1f}M)")
    print(f"infer size : {tw}x{th}  tokens={args.tokens}")
    print(f"elapsed    : {elapsed*1000:.0f} ms")
    print(f"peak VRAM  : {peak:.0f} MB")
    print(f"depth      : p1={np.percentile(depth[valid],1):.3f} "
          f"p99={np.percentile(depth[valid],99):.3f}  valid={valid.mean()*100:.1f}%")
    print(f"intrinsics : {np.round(intrinsics, 1).tolist()}")
    print(f"outputs    : {out_dir}")


if __name__ == "__main__":
    main()

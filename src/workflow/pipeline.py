"""一条命令跑通古画立体化的主链路（离线烘焙）。

流程：
    单图 → DAV2 深度 → 深度优化（墨色/留白云雾水面先验 + 边缘引导融合 + 法线）
         → 墨色区域分层 → 触地点定序 → 导出场景资产

产出目录（默认 outputs/<图名>_scene）：
    original.jpg    原画（前端底图）
    depth16.png     定序后的 16-bit 深度（亮 = 近）
    depth_model16.png  DAV2 原始深度（无先验基线，消融对比用）
    normal.png      定序深度的法线贴图（OpenGL 约定，+Y 向上，前端光照用）
    labels.png      区域标签（0 = 未覆盖）
    scene.json      尺寸、层等级、视差上限、法线/优化参数等前端配置
    contacts.jpg    触地线标注（调试/报告用）

用法：
    python -m src.workflow.pipeline assets/raw/xishan_crop_trees_2048.jpg
    python -m src.workflow.pipeline <图> --depth <已有16bit深度> --out <目录>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..core.common import guided_filter, load_depth16, percentile_norm, read_image
from ..depth import infer as depth_infer, optimize as depth_optimize
from ..layering import order as layer_order, regions as ink_layers


def main() -> None:
    ap = argparse.ArgumentParser(description="古画立体化主链路：深度 → 优化 → 分层 → 定序 → 导出")
    ap.add_argument("image")
    ap.add_argument("--out", default=None, help="输出目录，默认 outputs/<图名>_scene")
    ap.add_argument("--depth", default=None, help="复用已有 16-bit 深度（跳过推理）")
    ap.add_argument("--model", default="models/Depth-Anything-V2-Small-hf")
    ap.add_argument("--size", type=int, default=1036, help="深度推理长边")
    ap.add_argument("--dtype", default="fp32", choices=list(depth_infer.DTYPES))
    ap.add_argument("--tta", action="store_true", help="深度推理启用 TTA（慢，但更稳）")
    ap.add_argument("--alpha", type=float, default=0.35, help="深度优化时对模型深度的信任下限")
    ap.add_argument("--framing", choices=list(depth_optimize.FRAMING_GAMMA), default="gaoyuan",
                    help="三远构图先验（纵向先验幂次）")
    ap.add_argument("--void-strength", type=float, default=0.85, help="留白/云雾/水面压低先验的力度")
    ap.add_argument("--beta", type=float, default=0.6, help="触地点构图证据权重")
    ap.add_argument("--masks", default=None, help="外部掩码（标签图或目录），默认自动区域分层")
    ap.add_argument("--max-layers", type=int, default=12)
    ap.add_argument("--max-shift", type=int, default=80, help="前端相机平移上限（像素）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_all = time.perf_counter()
    bgr = read_image(args.image)
    h, w = bgr.shape[:2]
    stem = Path(args.image).stem
    out = Path(args.out or f"outputs/{stem}_scene")
    out.mkdir(parents=True, exist_ok=True)

    # 1. 深度
    if args.depth:
        d_model = load_depth16(args.depth, (h, w))
        print(f"[1/4] depth    : reused {args.depth}")
    else:
        t0 = time.perf_counter()
        processor, model = depth_infer.load_model(args.model, args.device, args.dtype)
        disp = (depth_infer.infer_tta(processor, model, bgr, args.size, args.device, args.dtype)
                if args.tta else
                depth_infer.infer_disparity(processor, model, bgr, args.size, args.device, args.dtype))
        d_model = percentile_norm(disp)
        print(f"[1/4] depth    : {args.model} @{args.size}"
              f"{' +TTA' if args.tta else ''}  {time.perf_counter()-t0:.2f}s")

    # 2. 深度优化：墨色/留白云雾水面先验 + 边缘引导融合（depth_optimize.py）
    t0 = time.perf_counter()
    opt = depth_optimize.optimize_depth(bgr, d_model, alpha=args.alpha, framing=args.framing,
                                        void_strength=args.void_strength)
    fused, w_model = opt["fused"], opt["w_model"]
    print(f"[2/4] optimize : alpha={args.alpha:g}  framing={args.framing}"
          f"  w_model={w_model.mean():.2f}  {time.perf_counter()-t0:.2f}s")

    # 3. 分层
    t0 = time.perf_counter()
    if args.masks:
        rank = layer_order.load_masks(args.masks, (h, w))
        background = 0
        source = args.masks
    else:
        rank = ink_layers.segment_regions(bgr, max_layers=args.max_layers)
        background = None
        source = f"region x{int(rank.max())}"
    print(f"[3/4] layers   : {source}  {time.perf_counter()-t0:.2f}s")

    # 4. 触地点定序 + 导出
    t0 = time.perf_counter()
    ordered, stats = layer_order.reorder(fused, rank, "contact", args.beta,
                                         min_area=0.002, background=background)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ordered = percentile_norm(guided_filter(gray, ordered, r=8, eps=1e-3), 0.5, 99.5)
    print(f"[4/4] ordering : beta={args.beta:g}  {time.perf_counter()-t0:.2f}s")

    scene = {
        "image": {"file": "original.jpg", "width": w, "height": h},
        "depth": {"file": "depth16.png", "near_is_bright": True},
        "depth_model": {"file": "depth_model16.png", "near_is_bright": True},
        "normal": {"file": "normal.png", "space": "opengl", "y_up": True},
        "depth_infer": ({"reused": args.depth} if args.depth else
                        {"model": Path(args.model).name, "infer_size": args.size,
                         "tta": bool(args.tta), "device": args.device}),
        "optimize": {"alpha": args.alpha, "framing": args.framing,
                     "void_strength": args.void_strength},
        "labels": "labels.png",
        "max_shift_px": args.max_shift,
        "layers": [
            {"id": int(s["id"]), "level": round(float(s["new_level"]), 4),
             "contact_y": round(float(s["contact_y"]), 4), "area": round(float(s["area"]), 4)}
            for s in sorted(stats, key=lambda x: x["id"])
        ],
    }

    cv2.imwrite(str(out / "original.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(str(out / "depth16.png"), (ordered * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / "depth_model16.png"), (opt["d_model"] * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / "normal.png"), depth_optimize.normal_map(ordered))
    cv2.imwrite(str(out / "labels.png"), rank.astype(np.uint8))
    cv2.imwrite(str(out / "contacts.jpg"),
                layer_order.draw_contacts(bgr, rank, stats), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "scene.json").write_text(json.dumps(scene, ensure_ascii=False, indent=2), encoding="utf-8")

    levels = [s["new_level"] for s in stats]
    print(f"total          : {time.perf_counter()-t_all:.2f}s  layers={len(stats)}"
          f"  level={min(levels):.2f}..{max(levels):.2f}")
    print(f"outputs        : {out}")


if __name__ == "__main__":
    main()

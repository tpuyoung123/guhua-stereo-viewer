"""景物整体掩码：用类别无关的 SlimSAM 自动掩码把画面分成若干"整体"，不分类别标签。

流程：自动掩码生成（密集网格点提示 + IoU/稳定性过滤）→ 按面积从大到小贪心放置，
每个像素归属包含它的最大掩码（嵌套的局部掩码自动让位给整体掩码）→ 得到对象分区图。
产物可直接传给 build_three_layers.py --objects，把同一对象覆盖的多个区域号约束到同组。

权重：SlimSAM-uniform-77（~39 MB，transformers 的 SamModel 格式），ModelScope 下载：
    models/SlimSAM-uniform-77/{config.json, preprocessor_config.json, model.safetensors}
    https://www.modelscope.cn/models/Zigeng/SlimSAM-uniform-77/resolve/master/<file>

用法：
    python -m src.object_masks outputs/zhashibiao_large/original.jpg \
        --model models/SlimSAM-uniform-77 --out outputs/zhashibiao_large/objects
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..core.common import read_image


def generate_masks(bgr: np.ndarray, model_dir: str | Path, points_per_crop: int = 32,
                   pred_iou: float = 0.82, stability: float = 0.88,
                   points_per_batch: int = 128, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """SlimSAM / SAM 自动掩码：返回 (N,H,W bool 掩码, N 分数)。需要 torchvision。"""
    from PIL import Image
    from transformers import SamModel, SamProcessor, pipeline

    model = SamModel.from_pretrained(str(model_dir)).to(device).eval()
    proc = SamProcessor.from_pretrained(str(model_dir))
    gen = pipeline("mask-generation", model=model, image_processor=proc.image_processor,
                   points_per_batch=points_per_batch, device=0 if device != "cpu" else -1)
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    out = gen(pil, points_per_crop=points_per_crop, pred_iou_thresh=pred_iou,
              stability_score_thresh=stability)
    masks = np.stack([np.asarray(m, dtype=bool) for m in out["masks"]])
    scores = np.asarray([float(s) for s in out["scores"]], dtype=np.float32)
    return masks, scores


def largest_first_partition(masks: np.ndarray, scores: np.ndarray,
                            min_area_frac: float = 0.0015) -> tuple[np.ndarray, list[dict]]:
    """按面积从大到小贪心放置掩码，像素归属包含它的最大掩码 → (对象标签图, 元信息)。"""
    h, w = masks.shape[1:]
    areas = masks.reshape(len(masks), -1).mean(axis=1)
    order = np.argsort(-areas)
    obj = np.zeros((h, w), np.int32)
    info: list[dict] = []
    for i in order:
        m = masks[i]
        new = m & (obj == 0)
        if new.mean() < min_area_frac:
            continue
        oid = len(info) + 1
        obj[new] = oid
        ys, xs = np.where(new)
        info.append({"id": oid, "mask": int(i), "score": round(float(scores[i]), 3),
                     "area": round(float(new.mean()), 5),
                     "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return obj, info


def apply_object_constraints(labels: np.ndarray, objects: np.ndarray, groups: dict[str, set[int]],
                             min_share: float = 0.15, majority: float = 0.60,
                             max_ratio: float = 3.0) -> tuple[dict[str, set[int]], list[str], list[str]]:
    """用整体掩码约束分组：同一对象覆盖的多个区域号必须同组（不修改入参）。

    规则：对每个对象统计其覆盖各区域号的占比；若最大占比 ≥ majority，则把占比 ≥ min_share
    且自身面积 ≤ max_ratio × 对象面积 的其他区域号并入多数组；否则只报告"歧义冲突"交人工。
    返回 (新 groups, 移动记录, 说明记录)。
    """
    groups = {k: set(v) for k, v in groups.items()}
    id2g = {i: g for g, s in groups.items() for i in s}
    moves: list[str] = []
    notes: list[str] = []
    for o in (int(v) for v in np.unique(objects) if v > 0):
        m = objects == o
        vals, cnt = np.unique(labels[m], return_counts=True)
        share = cnt / max(int(cnt.sum()), 1)
        k = int(np.argmax(share))
        major_id, major_share = int(vals[k]), float(share[k])
        parts = ", ".join(f"id{int(v)}:{f * 100:.0f}%" for v, f in zip(vals, share) if f >= min_share)
        if major_share < majority:
            if parts.count(","):
                notes.append(f"obj{o}: 无明确主体（{parts}），跳过")
            continue
        mg = id2g.get(major_id)
        if mg is None:
            continue
        for v, f in zip(vals, share):
            vid = int(v)
            if vid == major_id or f < min_share or id2g.get(vid) is None or id2g[vid] == mg:
                continue
            if float((labels == vid).mean()) > max_ratio * float(m.mean()):
                notes.append(f"obj{o}: id{vid} 占 {f * 100:.0f}% 但面积远大于对象，跳过")
                continue
            old = id2g[vid]
            groups[old].discard(vid)
            groups[mg].add(vid)
            id2g[vid] = mg
            moves.append(f"id{vid}: {old} -> {mg}（对象{o} 中与 id{major_id} 同体，占 {f * 100:.0f}%）")
    return groups, moves, notes


def colorize_objects(obj: np.ndarray) -> np.ndarray:
    ids = np.unique(obj)
    palette = np.zeros((int(obj.max()) + 1, 3), np.uint8)
    golden = 0.61803398875
    for i, lid in enumerate(ids):
        if lid == 0:
            continue
        hsv = np.uint8([[[int(((i * golden) % 1.0) * 179), 165, 235]]])
        palette[lid] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return palette[obj]


def annotate_objects(img: np.ndarray, obj: np.ndarray, info: list[dict],
                     scale: float = 1.6) -> np.ndarray:
    """在每个对象重心处标注编号（白描边 + 深色字）。"""
    for o in info:
        ys, xs = np.where(obj == o["id"])
        if len(ys) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        t = str(o["id"])
        org = (cx - int(10 * scale), cy + int(12 * scale))
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (36, 32, 28), 3, cv2.LINE_AA)
    return img


def instance_map(obj: np.ndarray, info: list[dict]) -> np.ndarray:
    """独立的分割实例图：每个实例一种颜色，未覆盖处为浅灰，并标注实例编号。"""
    vis = np.full((*obj.shape, 3), (238, 236, 232), np.uint8)
    color = colorize_objects(obj)
    m = obj > 0
    vis[m] = (0.58 * color[m].astype(np.float32) + 0.42 * 255.0).astype(np.uint8)
    scale = max(1.0, obj.shape[1] / 2400.0 * 1.6)
    return annotate_objects(vis, obj, info, scale)


def main() -> None:
    ap = argparse.ArgumentParser(description="SlimSAM 自动掩码 → 景物整体分区（无类别标签）")
    ap.add_argument("image")
    ap.add_argument("--model", default="models/SlimSAM-uniform-77")
    ap.add_argument("--out", default="outputs/objects")
    ap.add_argument("--points-per-crop", type=int, default=32, help="每边采样点数（总点数=平方），16 更快但掩码更少")
    ap.add_argument("--pred-iou", type=float, default=0.82)
    ap.add_argument("--stability", type=float, default=0.88)
    ap.add_argument("--points-per-batch", type=int, default=128)
    ap.add_argument("--device", default="", help="cuda / cpu；缺省有 GPU 用 cuda，否则 cpu")
    ap.add_argument("--min-area", type=float, default=0.0015, help="对象最小面积占比")
    args = ap.parse_args()

    device = args.device
    if not device:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    bgr = read_image(args.image)
    t0 = time.time()
    masks, scores = generate_masks(bgr, args.model, args.points_per_crop, args.pred_iou,
                                   args.stability, args.points_per_batch, device)
    t1 = time.time()
    obj, info = largest_first_partition(masks, scores, args.min_area)
    color = colorize_objects(obj)
    overlay = cv2.addWeighted(bgr, 0.5, color, 0.5, 0)
    overlay = annotate_objects(overlay, obj, info, scale=max(1.0, obj.shape[1] / 2400.0 * 1.6))
    vis = instance_map(obj, info)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "objects.png"), obj.astype(np.uint8))
    cv2.imwrite(str(out / "objects_overlay.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "objects_vis.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta = {"image": str(args.image), "model": Path(args.model).name, "infer_s": round(t1 - t0, 1),
            "points_per_crop": args.points_per_crop, "pred_iou": args.pred_iou,
            "stability": args.stability, "raw_masks": int(len(masks)),
            "objects": info, "uncovered": round(float((obj == 0).mean()), 4)}
    (out / "objects.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"masks={len(masks)} -> objects={len(info)}  uncovered={(obj == 0).mean() * 100:.1f}%  "
          f"infer={t1 - t0:.1f}s")
    for o in info:
        print(f"  obj{o['id']:>2}  score={o['score']:.2f}  area={o['area'] * 100:4.1f}%  bbox={o['bbox']}")
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()

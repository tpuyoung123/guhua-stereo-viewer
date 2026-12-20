"""把 12 个区域合成近/中/远三张透明图，并做视差与展台自检。

分组按景物（而不是按深度均分），避免一棵树被切成两层：
    近层：前景岩石与松树      8,9,10,11,12
    中层：浅色崖面与坡地      2,6,7
    远层：山脊、雾、边角山体  1,3,4,5

远层输出为**铺满画布的背景纸片**：原画内容保留，被近/中层遮住的地方用
Telea 从四周向里补出窄带（第一版只保证小幅位移不露黑洞，不把补出来的内容
当作原画）。

除三张 PNG 外还产出：
    aligned.jpg        三层对齐（应还原原画构图）
    stage.jpg          展台模式（三层错位 + 纸底 + 淡投影）
    look_left/right.jpg 探看模式两端（±24/10/3 px 差速位移）
    preview.jpg        四联预览
    inpaint_mask.png   远层窄环补洞区域（白 = Telea 补洞，供前端补全高亮）

用法：
    python -m src.build_three_layers \
        --image outputs/xishan_large/original.jpg \
        --labels outputs/xishan_large/labels.png \
        --out outputs/xishan_large/layers3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.common import guided_filter, read_image
from .masks import apply_object_constraints

PAPER = (222, 233, 242)  # BGR：米色宣纸


def load_labels(path: str, shape: tuple[int, int]) -> np.ndarray:
    lab = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise SystemExit(f"标签图读取失败：{path}")
    if lab.ndim == 3:
        lab = lab[..., 0]
    if lab.shape[:2] != shape:
        lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return lab.astype(np.int32)


def parse_ids(text: str) -> set[int]:
    return {int(t) for t in text.replace(" ", "").split(",") if t}


def refine_alpha(mask: np.ndarray, gray: np.ndarray, sigma: float, radius: int) -> np.ndarray:
    """先沿笔触边缘对齐（引导滤波），再做亚像素羽化；sigma 越大过渡越柔。"""
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    a = guided_filter(gray, a, r=radius, eps=1e-4)
    a = cv2.GaussianBlur(a, (0, 0), sigma)
    a = np.clip((a - 0.02) / 0.96, 0.0, 1.0)
    return a


def compose(base: np.ndarray, layers: list[dict], shifts: list[tuple[int, int]]) -> np.ndarray:
    """按远→近顺序合成；先在四周留出边距再位移，避免画框边缘伪造接缝。"""
    h, w = base.shape[:2]
    p = max(4, max(abs(dx) for dx, _ in shifts), max(abs(dy) for _, dy in shifts)) + 4
    canvas = np.full((h + 2 * p, w + 2 * p, 3), PAPER, np.float32)
    for layer, (dx, dy) in zip(layers, shifts):
        if layer["alpha"].min() > 0.99:  # 满幅背景层：用边缘延展，避免位移后露纸边
            big = cv2.copyMakeBorder(layer["color"], 3 * p, 3 * p, 3 * p, 3 * p, cv2.BORDER_REPLICATE)
            canvas = big[2 * p - dy:2 * p - dy + h + 2 * p,
                         2 * p - dx:2 * p - dx + w + 2 * p].copy()
            continue
        m = np.float32([[1, 0, dx + p], [0, 1, dy + p]])
        a = cv2.warpAffine(layer["alpha"], m, (w + 2 * p, h + 2 * p),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        color = cv2.warpAffine(layer["color"], m, (w + 2 * p, h + 2 * p),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        canvas = color * a[..., None] + canvas * (1.0 - a[..., None])
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    return out[p:p + h, p:p + w]


def stage_view(layers: list[dict], size: tuple[int, int]) -> np.ndarray:
    """展台：三层平铺成三张纸片，各自带卡纸边与淡投影。"""
    w, h = size
    scale, pad, gap = 0.6, 60, 40
    cw, ch = int(w * scale), int(h * scale)
    canvas = np.full((ch + 2 * pad, 3 * cw + 2 * gap + 2 * pad, 3), PAPER, np.uint8)
    card, edge, shade = (246, 242, 232), (196, 188, 172), (206, 199, 184)

    for idx, (label, i) in enumerate([("FAR", 0), ("MID", 1), ("NEAR", 2)]):
        dx = pad + idx * (cw + gap)
        dy = pad
        cv2.rectangle(canvas, (dx + 12, dy + 14), (dx + cw + 12, dy + ch + 14), shade, -1)
        cv2.rectangle(canvas, (dx, dy), (dx + cw, dy + ch), card, -1)

        a = cv2.resize(layers[i].get("cut", layers[i]["alpha"]), (cw, ch), interpolation=cv2.INTER_AREA)
        color = cv2.resize(layers[i]["color"], (cw, ch), interpolation=cv2.INTER_AREA)
        roi = canvas[dy:dy + ch, dx:dx + cw].astype(np.float32)
        canvas[dy:dy + ch, dx:dx + cw] = np.clip(
            color * a[..., None] + roi * (1 - a[..., None]), 0, 255).astype(np.uint8)
        cv2.rectangle(canvas, (dx, dy), (dx + cw, dy + ch), edge, 2)
        cv2.putText(canvas, label, (dx + 16, dy + 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (110, 105, 95), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="合成近/中/远三张透明剪纸并做视差与展台自检")
    ap.add_argument("--image", default="outputs/xishan_large/original.jpg")
    ap.add_argument("--labels", default="outputs/xishan_large/labels.png")
    ap.add_argument("--near", default="8,9,10,11,12")
    ap.add_argument("--mid", default="2,6,7")
    ap.add_argument("--far", default="1,3,4,5")
    ap.add_argument("--shift", default="24,10,3", help="近/中/远最大位移 px")
    ap.add_argument("--out", default="outputs/xishan_large/layers3")
    ap.add_argument("--objects", default="",
                    help="可选：object_masks.py 产出的 objects.png；同一对象覆盖的多个区域号自动约束到同组")
    ap.add_argument("--obj-min-share", type=float, default=0.15, help="对象内区域号并入的最小组内占比")
    ap.add_argument("--obj-majority", type=float, default=0.60, help="对象主体的最小占比，低于则只报告不移动")
    ap.add_argument("--obj-max-ratio", type=float, default=3.0, help="可被并入的区域号面积上限（相对对象面积倍数）")
    args = ap.parse_args()

    bgr = read_image(args.image)
    h, w = bgr.shape[:2]
    labels = load_labels(args.labels, (h, w))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    near_ids, mid_ids, far_ids = parse_ids(args.near), parse_ids(args.mid), parse_ids(args.far)
    all_ids = set(np.unique(labels).tolist()) - {0}
    assigned = near_ids | mid_ids | far_ids
    if not assigned <= all_ids:
        raise SystemExit(f"分组里出现不存在的层号：{sorted(assigned - all_ids)}")
    if all_ids - assigned:
        print(f"warning: 未分组层号 {sorted(all_ids - assigned)} 归入远层")
        far_ids |= (all_ids - assigned)

    obj_meta = None
    if args.objects:
        op = Path(args.objects)
        if not op.exists():
            raise SystemExit(f"对象分区图不存在：{op}")
        obj = cv2.imread(str(op), cv2.IMREAD_UNCHANGED)
        if obj is None:
            raise SystemExit(f"对象分区图读取失败：{op}")
        if obj.ndim == 3:
            obj = obj[..., 0]
        if obj.shape[:2] != (h, w):
            obj = cv2.resize(obj, (w, h), interpolation=cv2.INTER_NEAREST)
        groups, moves, notes = apply_object_constraints(
            labels, obj.astype(np.int32), {"near": near_ids, "mid": mid_ids, "far": far_ids},
            args.obj_min_share, args.obj_majority, args.obj_max_ratio)
        near_ids, mid_ids, far_ids = groups["near"], groups["mid"], groups["far"]
        for line in moves:
            print(f"objects: 移动 {line}")
        for line in notes:
            print(f"objects: 说明 {line}")
        obj_meta = {"path": str(op), "moves": moves, "notes": notes}

    m_near = np.isin(labels, list(near_ids)).astype(np.uint8) * 255
    m_mid = np.isin(labels, list(mid_ids)).astype(np.uint8) * 255
    m_far = np.isin(labels, list(far_ids)).astype(np.uint8) * 255
    s_near, s_mid, s_far = (int(v) for v in args.shift.split(","))

    # 远层：全画布背景。只补"位移后会露出来"的窄环带，环内保留原画
    # （大片前景内部永远被遮住，没必要补，补了反而产生长距离涂抹）
    fg = ((m_near | m_mid) > 0).astype(np.uint8)
    k = 2 * (max(s_near, s_mid) + 8) + 1
    core = cv2.erode(fg, np.ones((k, k), np.uint8))
    hole = (fg - core) * 255
    hole = cv2.dilate(hole, np.ones((3, 3), np.uint8))
    pad = 16
    far_color = cv2.inpaint(
        cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE),
        cv2.copyMakeBorder(hole, pad, pad, pad, pad, cv2.BORDER_REPLICATE),
        5, cv2.INPAINT_TELEA)[pad:pad + h, pad:pad + w]
    # 只替换洞内像素，洞外保留原画，避免轮廓周围出现补洞白边
    far_color = np.where(hole[..., None] > 0, far_color, bgr)
    far_alpha = np.ones((h, w), np.float32)

    layers = [
        {"name": "far", "color": far_color.astype(np.float32), "alpha": far_alpha,
         "cut": refine_alpha(m_far, gray, sigma=3.0, radius=8)},
        {"name": "mid", "color": bgr.astype(np.float32),
         "alpha": refine_alpha(m_mid, gray, sigma=1.8, radius=8)},
        {"name": "near", "color": bgr.astype(np.float32),
         "alpha": refine_alpha(m_near, gray, sigma=0.7, radius=4)},
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        rgba = np.dstack([layer["color"].astype(np.uint8),
                          (np.clip(layer["alpha"], 0, 1) * 255).round().astype(np.uint8)])
        cv2.imwrite(str(out / f"{layer['name']}.png"), rgba)
    cv2.imwrite(str(out / "inpaint_mask.png"), hole)

    aligned = compose(np.full((h, w, 3), PAPER, np.uint8), layers, [(0, 0)] * 3)
    cv2.imwrite(str(out / "aligned.jpg"), aligned, [cv2.IMWRITE_JPEG_QUALITY, 94])

    left = compose(np.full((h, w, 3), PAPER, np.uint8),
                   layers, [(-s_far, 0), (-s_mid, 0), (-s_near, 0)])
    right = compose(np.full((h, w, 3), PAPER, np.uint8),
                    layers, [(s_far, 0), (s_mid, 0), (s_near, 0)])
    cv2.imwrite(str(out / "look_left.jpg"), left, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out / "look_right.jpg"), right, [cv2.IMWRITE_JPEG_QUALITY, 92])

    stage = stage_view(layers, (w, h))
    cv2.imwrite(str(out / "stage.jpg"), stage, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def thumb(im: np.ndarray, width: int = 900) -> np.ndarray:
        s = width / im.shape[1]
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    panels = [thumb(x) for x in (stage, aligned, left, right)]
    top = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, top - p.shape[0], 0, 0,
                                 cv2.BORDER_CONSTANT, value=PAPER) for p in panels]
    cv2.imwrite(str(out / "preview.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90])

    meta = {
        "size": [w, h],
        "groups": {"near": sorted(near_ids), "mid": sorted(mid_ids), "far": sorted(far_ids)},
        "shift_px": {"near": s_near, "mid": s_mid, "far": s_far},
        "coverage": {"near": float((m_near > 0).mean()), "mid": float((m_mid > 0).mean())},
        "inpainted_fraction": float((hole > 0).mean()),
    }
    if obj_meta is not None:
        meta["objects"] = obj_meta
    (out / "layers3.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"near={sorted(near_ids)}  mid={sorted(mid_ids)}  far={sorted(far_ids)}")
    print(f"coverage    : near={meta['coverage']['near']*100:.1f}%  "
          f"mid={meta['coverage']['mid']*100:.1f}%  inpaint={meta['inpainted_fraction']*100:.1f}%")
    print(f"shift       : near={s_near} mid={s_mid} far={s_far} px")
    print(f"outputs     : {out}")


if __name__ == "__main__":
    main()

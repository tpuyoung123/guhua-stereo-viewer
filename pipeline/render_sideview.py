"""三层侧视（立体立牌）展示图：按参考图版式生成。

版式：
    左上「原画」+ 右上「深度图」（灰度，亮=近）两个带框小图；
    画面主体是三层竖立剪纸立牌：每层裁剪到自身轮廓包围盒，**三层的最低点
    共用同一条水平基线**，自左向右水平错开（相邻重叠约 1/4）并按距离缩小——
        前景层（近）最左、最大；中景层（中）居中、等高但更窄；远景层（远）最右、最矮并雾化减淡；
    每层配薄标签 + 引线（前景层（近）/ 中景层（中）/ 远景层（远））。

用法：
    python -m pipeline.render_sideview \
        --src outputs/xishan_large/layers3 \
        --labels outputs/xishan_large/labels.png \
        --out outputs/xishan_large/layers3/sideview.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .common import read_image

FONT = "C:/Windows/Fonts/msyh.ttc"
BG_CENTER = np.array([244, 236, 228], np.float32)
BG_EDGE = np.array([232, 223, 213], np.float32)
SHADOW = np.array([96, 86, 72], np.float32)
HAZE = np.array([243, 239, 232], np.float32)
TAG_FILL = (251, 249, 244)
TAG_LINE = (148, 140, 127)
TEXT = (62, 57, 50)

CANVAS_W = 2480
BOTTOM_PAD = 170     # 公共基线到画布底边的距离（放标签）
INSET_W = 440        # 「原画 / 深度图」小图宽度
INSET_X, INSET_Y, INSET_GAP, INSET_PAD = 84, 80, 36, 10

LAYOUT_MARGIN_L, LAYOUT_MARGIN_R = 90.0, 80.0
OVERLAP = 0.25       # 相邻层水平重叠比例
FAR_HEIGHT_RATIO = 0.62
# 视差旋转（绕竖轴 yaw 的透视效果）：右侧相对左侧的高度增减比例。
# 正值 = 右侧更近（更大更高），负值 = 右侧更远（更小更矮）；
# 近层朝右前转，中/远景层朝右后转，形成参考图那种折页扇形。
YAW = {"near": 0.11, "mid": -0.14, "far": -0.10}
STYLE = {"far": {"fade": 0.12, "blur": 0.7}, "mid": {"fade": 0.04, "blur": 0.0},
         "near": {"fade": 0.0, "blur": 0.0}}
TAGS = [("near", ["前景层", "（近）"]),
        ("mid", ["中景层", "（中）"]),
        ("far", ["远景层", "（远）"])]


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def load_layer(src: Path, meta: dict, labels_path: Path, name: str, small: int = 1200,
               ignore_ids: set[int] | None = None, top_crop: float = 0.0) -> np.ndarray:
    """返回裁剪到轮廓包围盒、并沿水平裁切线修底的 RGBA；远层 alpha 由 labels.png 重建。

    裁切线：在底部 20% 范围内，从下往上找第一行「不透明覆盖 ≥ 30% 峰值覆盖」的行，
    这样纸片底边是一条穿过内容的直线，能真正立在公共基线上（类似参考图的切纸边）。
    ignore_ids：显示时剔除的区域号（如误分组进层的画布边框区域）。
    top_crop：再从顶部裁掉的比例（如剔除贴在顶边的细碎内容条）。
    """
    w0, h0 = meta["size"]
    sh = max(1, round(small * h0 / w0))
    lab = None
    if name == "far" or ignore_ids:
        lab = np.array(Image.open(labels_path).convert("L").resize((small, sh), Image.NEAREST))
    if name == "far":
        rgb = np.array(Image.open(src / "far.png").convert("RGB").resize((small, sh), Image.LANCZOS))
        ids = [i for i in meta["groups"]["far"] if not (ignore_ids and i in ignore_ids)]
        mask = np.isin(lab, ids).astype(np.uint8) * 255
        alpha = np.array(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(1.4)))
        rgba = np.dstack([rgb, alpha])
    else:
        rgba = np.array(Image.open(src / f"{name}.png").convert("RGBA").resize((small, sh), Image.LANCZOS))
        if ignore_ids:
            ig = np.isin(lab, list(ignore_ids))
            rgba[..., 3] = np.where(ig, 0, rgba[..., 3])
    ys, xs = np.where(rgba[..., 3] > 40)
    if len(xs) == 0:
        return rgba
    rgba = rgba[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
    # 剔除顶部与主体之间隔着长空行带的细框/碎片（如误分组进层的画布边框残留）；
    # 仅在顶部 15% 高度内、空行带 ≥15 行、带上方内容稀疏时生效，不伤树梢/山脊。
    rows = (rgba[..., 3] > 128).mean(axis=1)
    h = len(rows)
    i, lim = 3, int(h * 0.15)
    while i < lim:
        if rows[i] < 0.015:
            j = i
            while j < h and rows[j] < 0.015:
                j += 1
            if j - i >= 15 and rows[:i].mean() < 0.10:
                nxt = np.where(rows[j:] > 0.02)[0]
                if len(nxt):
                    rgba = rgba[j + int(nxt[0]):]
                break
            i = j + 1
        else:
            i += 1
    if top_crop > 0:
        rgba = rgba[int(round(len(rgba) * top_crop)):]
    rows = (rgba[..., 3] > 128).mean(axis=1)
    h = len(rows)
    lo = int(h * 0.80)
    hit = np.where(rows[lo:] >= 0.30 * max(float(rows.max()), 1e-6))[0]
    if len(hit):
        rgba = rgba[:lo + int(hit.max()) + 1]
    return rgba


def make_layout(sizes: dict[str, tuple[int, int]], inset_bottom: float,
                ) -> tuple[dict[str, list[tuple[float, float]]], float]:
    """sizes: name -> (h, w) 裁剪后的层尺寸。返回各层 [TL, TR, BR, BL] 与公共基线 y0。

    近/中层等高 H、远层 0.62H；各层宽度 = 高度 × 自身包围盒宽高比（不拉伸变形）；
    三层底边都在 y = y0 同一水平线上，自左向右按 OVERLAP 错开，自适应占满画布宽度；
    每层再按 YAW 做绕竖轴的透视旋转：竖边仍竖直，顶边随远近倾斜（近层右高、中/远层右低）。
    """
    asp = {k: w / h for k, (h, w) in sizes.items()}
    denom = ((1 - OVERLAP) * asp["near"] + (1 - OVERLAP) * asp["mid"]
             + FAR_HEIGHT_RATIO * asp["far"])
    height = (CANVAS_W - LAYOUT_MARGIN_R - LAYOUT_MARGIN_L) / denom
    heights = {"near": height, "mid": height, "far": FAR_HEIGHT_RATIO * height}
    widths = {k: heights[k] * asp[k] for k in heights}
    top_extent = max(heights[k] * (1.0 + abs(YAW[k])) for k in heights)
    y0 = inset_bottom + 30.0 + top_extent
    xs = {"near": LAYOUT_MARGIN_L}
    xs["mid"] = xs["near"] + widths["near"] * (1 - OVERLAP)
    xs["far"] = xs["mid"] + widths["mid"] * (1 - OVERLAP)
    quads = {}
    for name in ("near", "mid", "far"):
        w, h = widths[name], heights[name]
        hl, hr = h * (1.0 - YAW[name]), h * (1.0 + YAW[name])
        x = xs[name]
        quads[name] = [(x, y0 - hl), (x + w, y0 - hr), (x + w, y0), (x, y0)]
    return quads, float(y0)


def style_layer(rgba: np.ndarray, fade: float = 0.0, blur: float = 0.0) -> np.ndarray:
    """空气透视：远层向雾色减淡并轻微模糊。"""
    if fade <= 0 and blur <= 0:
        return rgba
    out = rgba.copy()
    rgb = rgba[..., :3].astype(np.float32)
    if fade > 0:
        rgb = rgb * (1.0 - fade) + HAZE * fade
    if blur > 0:
        rgb = cv2.GaussianBlur(rgb, (0, 0), blur)
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    return out


def add_upright(canvas: np.ndarray, rgba: np.ndarray,
                quad: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """把立牌按透视四边形贴到画布上，并给后层投一片淡影。返回 (canvas, 屏幕空间 alpha)。"""
    h, w = rgba.shape[:2]
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src_pts, np.float32(quad))
    size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), m, size,
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
    rgb = warped[..., [2, 1, 0]].astype(np.float32)
    a = warped[..., 3].astype(np.float32) / 255.0
    a_sh = cv2.warpAffine(a, np.float32([[1, 0, 12], [0, 1, -10]]), size)
    sh = cv2.GaussianBlur(a_sh, (0, 0), 13) * 0.28
    canvas = canvas * (1.0 - sh[..., None]) + SHADOW[None, None, :] * sh[..., None]
    return canvas * (1.0 - a[..., None]) + rgb * a[..., None], a


def tag_anchor_x(alpha: np.ndarray, quad: list[tuple[float, float]], vis_left: float, y0: float) -> float:
    """在可见区段内挑底边不透明段最宽处的中心作为标签横坐标。"""
    row = alpha[max(0, int(round(y0)) - 4):int(round(y0)) - 1, :].max(axis=0) > 0.5
    xs = np.where(row)[0]
    lo, hi = max(quad[3][0], vis_left) + 25.0, quad[2][0] - 25.0
    xs = xs[(xs >= lo) & (xs <= hi)]
    if len(xs) == 0:
        return 0.5 * (lo + hi)
    runs, s, p = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - p > 30:
            runs.append((s, p))
            s = x
        p = x
    runs.append((s, p))
    best = max(runs, key=lambda r: r[1] - r[0])
    return float(0.5 * (best[0] + best[1]))


def shadow_rect(canvas: np.ndarray, rect: tuple[int, int, int, int],
                sigma: float = 14, off: tuple[int, int] = (8, 12), opacity: float = 0.26) -> np.ndarray:
    h, w = canvas.shape[:2]
    m = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = (int(v) for v in rect)
    m[max(0, y0):y1, max(0, x0):x1] = 1.0
    m = cv2.warpAffine(m, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (w, h))
    m = cv2.GaussianBlur(m, (0, 0), sigma) * opacity
    return canvas * (1.0 - m[..., None]) + SHADOW[None, None, :] * m[..., None]


def text_w(draw: ImageDraw.ImageDraw, s: str, font: ImageFont.FreeTypeFont) -> int:
    b = draw.textbbox((0, 0), s, font=font)
    return b[2] - b[0]


def draw_inline_tag(draw: ImageDraw.ImageDraw, x: float, y: float, s: str,
                    font: ImageFont.FreeTypeFont) -> None:
    tw = text_w(draw, s, font)
    draw.rounded_rectangle([x, y, x + tw + 28, y + font.size + 16], radius=6,
                           fill=TAG_FILL, outline=TAG_LINE, width=2)
    draw.text((x + 14, y + 7), s, font=font, fill=TEXT)


def draw_layer_tag(draw: ImageDraw.ImageDraw, ax: float, ay: float, tag_top: float,
                   lines: list[str], font: ImageFont.FreeTypeFont) -> None:
    lh = 44
    tw = max(text_w(draw, s, font) for s in lines) + 48
    th = len(lines) * lh + 16
    draw.line([(ax, ay), (ax, tag_top)], fill=(110, 100, 88), width=2)
    draw.ellipse([ax - 7, ay - 7, ax + 7, ay + 7], fill=(96, 88, 76))
    draw.rounded_rectangle([ax - tw / 2, tag_top, ax + tw / 2, tag_top + th], radius=9,
                           fill=TAG_FILL, outline=TAG_LINE, width=2)
    for i, s in enumerate(lines):
        draw.text((ax - text_w(draw, s, font) / 2, tag_top + 9 + i * lh), s, font=font, fill=TEXT)


def main() -> None:
    ap = argparse.ArgumentParser(description="三层侧视（立体立牌）展示图")
    ap.add_argument("--src", default="outputs/xishan_large/layers3")
    ap.add_argument("--labels", default="outputs/xishan_large/labels.png")
    ap.add_argument("--image", default=None, help="原画，默认取 src 同级目录的 original.jpg")
    ap.add_argument("--depth", default=None, help="16-bit 深度图，默认取 src 同级目录的 depth16.png")
    ap.add_argument("--out", default="outputs/xishan_large/layers3/sideview.jpg")
    ap.add_argument("--ignore-ids", default="", help="逗号分隔的区域号，显示时剔除（如误入分组的画布边框区域）")
    ap.add_argument("--top-crop", default="", help="按层裁掉顶部细条，格式 层名:比例（逗号分隔），如 mid:0.03")
    ap.add_argument("--quality", type=int, default=94)
    args = ap.parse_args()
    ignore_ids = {int(t) for t in args.ignore_ids.replace(" ", "").split(",") if t}
    top_crop: dict[str, float] = {}
    for item in args.top_crop.replace(" ", "").split(","):
        if item:
            key, val = item.split(":")
            top_crop[key] = float(val)

    src, labels_path = Path(args.src), Path(args.labels)
    scene_dir = src.parent
    meta = json.loads((src / "layers3.json").read_text(encoding="utf-8"))
    w0, h0 = meta["size"]
    k = h0 / w0
    img_path = Path(args.image) if args.image else (scene_dir / "original.jpg")
    depth_path = Path(args.depth) if args.depth else (scene_dir / "depth16.png")
    if not depth_path.exists():
        depth_path = scene_dir / "depth_model16.png"

    # ---------- 小图尺寸（先算，供立牌排版避让） ----------
    inner_w = INSET_W - 2 * INSET_PAD
    inner_h = max(1, round(inner_w * k))
    box_h = inner_h + 2 * INSET_PAD
    inset_bottom = INSET_Y + box_h

    # ---------- 三层立牌：裁剪到各自轮廓包围盒后按公共基线排布 ----------
    layers = {name: load_layer(src, meta, labels_path, name, ignore_ids=ignore_ids or None,
                               top_crop=top_crop.get(name, 0.0))
              for name in ("far", "mid", "near")}
    sizes = {name: rgba.shape[:2] for name, rgba in layers.items()}
    quads, y0 = make_layout(sizes, inset_bottom)
    canvas_h = int(round(y0 + BOTTOM_PAD))

    yy, xx = np.mgrid[0:canvas_h, 0:CANVAS_W].astype(np.float32)
    rr = np.sqrt(((xx - CANVAS_W / 2) / (CANVAS_W / 2)) ** 2 +
                 ((yy - canvas_h / 2) / (canvas_h / 2)) ** 2) / np.sqrt(2)
    t = smoothstep(0.45, 1.05, rr)[..., None]
    canvas = BG_CENTER * (1.0 - t) + BG_EDGE * t

    alphas: dict[str, np.ndarray] = {}
    for name in ("far", "mid", "near"):
        rgba = style_layer(layers[name], **STYLE[name])
        canvas, alphas[name] = add_upright(canvas, rgba, quads[name])

    # ---------- 小图框投影 ----------
    x_img, x_dep = INSET_X, INSET_X + INSET_W + INSET_GAP
    for bx in (x_img, x_dep):
        canvas = shadow_rect(canvas, (bx, INSET_Y, bx + INSET_W, INSET_Y + box_h))

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    # ---------- 左上原画 / 右上深度图 ----------
    f_inset = ImageFont.truetype(FONT, 30)
    bgr = read_image(img_path)
    orig_rgb = cv2.cvtColor(cv2.resize(bgr, (inner_w, inner_h), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2RGB)
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"深度图读取失败：{depth_path}")
    if raw.dtype == np.uint16:
        d8 = (raw.astype(np.float32) / 257.0).round().clip(0, 255).astype(np.uint8)
    else:
        d8 = raw
    if d8.ndim == 3:
        d8 = cv2.cvtColor(d8, cv2.COLOR_BGR2GRAY)
    d8 = cv2.resize(d8, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
    depth_rgb = cv2.cvtColor(d8, cv2.COLOR_GRAY2RGB)

    for bx, im_rgb, label in ((x_img, orig_rgb, "原画"), (x_dep, depth_rgb, "深度图")):
        draw.rectangle([bx, INSET_Y, bx + INSET_W, INSET_Y + box_h],
                       fill=(250, 247, 242), outline=TAG_LINE, width=2)
        img.paste(Image.fromarray(im_rgb), (bx + INSET_PAD, INSET_Y + INSET_PAD))
        draw.rectangle([bx + INSET_PAD, INSET_Y + INSET_PAD,
                        bx + INSET_PAD + inner_w - 1, INSET_Y + INSET_PAD + inner_h - 1],
                       outline=(172, 164, 150), width=1)
        draw_inline_tag(draw, bx + 16, INSET_Y + 14, label, f_inset)

    # ---------- 立牌标签：统一挂在公共基线 y0 上，三段底边同一高度 ----------
    vis_left = {"near": quads["near"][3][0], "mid": quads["near"][2][0], "far": quads["mid"][2][0]}
    f_tag = ImageFont.truetype(FONT, 31)
    print(f"layout: y0={y0:.0f}  canvas={CANVAS_W}x{canvas_h}")
    for n2 in ("near", "mid", "far"):
        q = quads[n2]
        print(f"  {n2:4s}: x[{q[0][0]:.0f},{q[1][0]:.0f}]  top y(L/R)=[{q[0][1]:.0f},{q[1][1]:.0f}]  "
              f"bottom y={q[3][1]:.0f}  yaw={YAW[n2]:+.3f}")
    for name, lines in TAGS:
        ax = tag_anchor_x(alphas[name], quads[name], vis_left[name], y0)
        ay = y0
        tag_top = min(ay + 46, canvas_h - 18 - (len(lines) * 44 + 16))
        draw_layer_tag(draw, ax, ay, tag_top, lines, f_tag)
        print(f"tag {name:4s}: attach=({ax:.0f}, {ay:.0f})  tag_top={tag_top:.0f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=args.quality)
    print(f"sideview -> {out}  {img.size}")


if __name__ == "__main__":
    main()

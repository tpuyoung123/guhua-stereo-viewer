"""三层侧视（立体立牌）展示图：按参考图版式生成。

版式（对照参考图）：
    左上「原画」+ 右上「深度图」两张小图，白边细框 + 淡投影，角上贴宋体小标签；
    主体是三张异形剪纸立牌：每层沿自身轮廓裁切，并留一圈宣纸白边（模切贴纸感），
    自左向右错落站立在"桌面"上——前景层最左、最大、基线最低；
    中景层居中、基线后退抬高；远景层最右、基线最高，整体带雾化减淡；
    每层绕竖轴带透视旋转（近层右前、中/远层右后），脚下有淡投影与接触阴影；
    每层底部挂宋体小标签 + 引线 + 圆点（前景层（近）/ 中景层（中）/ 远景层（远））。

用法：
    python -m src.rendering.sideview \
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

from ..core.common import read_image

FONT = "C:/Windows/Fonts/simsun.ttc"          # 宋体，与参考图标签一致
BG_CENTER = np.array([244, 238, 229], np.float32)
BG_EDGE = np.array([233, 225, 214], np.float32)
SHADOW = np.array([104, 94, 80], np.float32)
HAZE = np.array([243, 239, 232], np.float32)
PAPER_EDGE = (247, 243, 235)                   # 立牌模切白边（宣纸色）
TAG_FILL = (245, 240, 231)
TAG_LINE = (150, 142, 128)
TEXT = (62, 57, 50)
BADGE_FILL = (252, 250, 246)
BADGE_LINE = (86, 80, 72)

CANVAS_W = 2480
SMALL = 1500          # 立牌工作分辨率（宽）
MARGIN = {"near": 20, "mid": 20, "far": 18}    # 模切白边宽度（工作分辨率下 px）
SOLID_LOWER = 0.5                              # 立牌自下而上补齐为实体块的高度比例

# ---------- 左上小图 ----------
INSET_W, INSET_X, INSET_Y, INSET_GAP = 700, 64, 50, 44

# ---------- 立牌排版 ----------
LAYOUT_FRAC = {"near_w": 0.552, "mid_w": 0.352, "far_w": 0.530, "mid_right": 0.798}
MARGIN_L, MARGIN_R = 64.0, 56.0
DEPTH_ROW = 165.0     # 每后退一层，基线抬高的 px
TOP_GAP = 40.0        # 立牌最高点与小图底部的间距
MAX_H = 0.46 * CANVAS_W
# 绕竖轴透视：yaw>0 右侧更近（更高更大），<0 右侧更远；tilt>0 基线右低左高
YAW = {"near": 0.11, "mid": -0.10, "far": -0.05}
TILT = {"near": 0.050, "mid": -0.025, "far": -0.020}
STYLE = {"far": {"fade": 0.10, "blur": 0.6}, "mid": {"fade": 0.03, "blur": 0.0},
         "near": {"fade": 0.0, "blur": 0.0}}
TAGS = [("near", ["前景层", "（近）"]),
        ("mid", ["中景层", "（中）"]),
        ("far", ["远景层", "（远）"])]
TAG_FONT, TAG_LH, TAG_PAD = 38, 48, (22, 12)
TAG_GAP, BOTTOM_PAD = 62.0, 66.0


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def inpaint_smooth(base_bgr: np.ndarray, need: np.ndarray, scale: int = 4) -> np.ndarray:
    """大块补洞：缩小后 Telea 再放大，避免大区域出现放射状条纹。"""
    h, w = need.shape
    sw, sh = max(8, w // scale), max(8, h // scale)
    small = cv2.resize(base_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    m = cv2.resize(need.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, m, 5, cv2.INPAINT_TELEA)
    return cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)


def diecut_margin(rgba: np.ndarray, margin: int, solid_lower: float = SOLID_LOWER) -> np.ndarray:
    """给轮廓裁切图加一圈宣纸白边并补齐下半部分，得到完整的模切立牌外形。

    参考图里每层立牌的下半部分都是完整实体块：先取原画面轮廓（含封闭空洞），
    再在自下而上 solid_lower 高度范围内逐行把左右外缘之间的空隙填实（底边成为完整
    直边）；补出来的区域用该层自身画面的颜色向内平滑修补，最后对整个完整轮廓统一
    做圆角化模切白边。上半部的开放镂空（树冠间隙等）保持透明。
    """
    pad = margin + 4
    a = cv2.copyMakeBorder(rgba[..., 3], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    rgb = cv2.copyMakeBorder(rgba[..., :3], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    known = a > 40
    mask = (a > 96).astype(np.uint8)
    ff = mask.copy()
    m2 = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 1)
    holes0 = (ff == 0).astype(np.uint8)                           # 原轮廓内部的封闭空洞
    body = np.maximum(mask, holes0)
    rows_any = np.where(body.any(axis=1))[0]
    top, base = int(rows_any.min()), int(rows_any.max())
    y_cut = int(round(base - solid_lower * (base - top)))
    added = np.zeros_like(body)
    for y in range(y_cut, base + 1):                             # 下半部逐行补齐成实体块
        xs = np.where(body[y] > 0)[0]
        if len(xs) > 1 and xs.max() > xs.min():
            seg = np.zeros(body.shape[1], np.uint8)
            seg[xs.min():xs.max() + 1] = 1
            added[y] = seg & (1 - body[y])
            body[y] = np.maximum(body[y], seg)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    dil = cv2.dilate(body, k).astype(np.float32)
    dil = cv2.GaussianBlur(dil, (0, 0), max(margin * 0.7, 1.0))   # 圆角化模切轮廓
    shape = (dil > 0.5).astype(np.uint8)
    soft = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 1.0)
    af = a.astype(np.float32) / 255.0
    paper = np.array(PAPER_EDGE, np.float32)
    content = rgb.astype(np.float32)
    fill = (body > 0) & (~known)                                  # 补出来的空区（含封闭空洞）
    if fill.any():
        paper_u8 = np.array(PAPER_EDGE, np.uint8)
        base_img = np.where(known[..., None], rgb, paper_u8).astype(np.uint8)
        inp = inpaint_smooth(base_img, fill)
        content = np.where(fill[..., None], inp.astype(np.float32), content)
    art = content * af[..., None] + paper * (1.0 - af[..., None])
    # 画内：素材原像素或修补色；模切白边（轮廓外圈）：宣纸色
    in_body = (body > 0)[..., None]
    out_rgb = np.where(in_body, np.where(fill[..., None], content, art), paper)
    out = np.dstack([np.clip(out_rgb, 0, 255), soft[..., None] * 255.0]).astype(np.uint8)
    ys, xs = np.where(soft > 0.02)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def load_layer(src: Path, meta: dict, labels_path: Path, name: str, small: int = SMALL,
               ignore_ids: set[int] | None = None, top_crop: float = 0.0) -> np.ndarray:
    """返回带白边的异形立牌 RGBA；远层 alpha 由 labels.png 重建。"""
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
    # 剔除顶部与主体之间隔着长空行带的细框/碎片（如误分组进层的画布边框残留）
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
    return diecut_margin(np.ascontiguousarray(rgba), MARGIN[name])


def make_layout(sizes: dict[str, tuple[int, int]], inset_bottom: float,
                ) -> tuple[dict[str, list[tuple[float, float]]], float]:
    """sizes: name -> (h, w)（含白边的立牌尺寸）。返回各层 [TL, TR, BR, BL] 与画布高。

    前景层靠左、基线最低；中景层右移并后退一层（基线抬高 DEPTH_ROW）；
    远景层靠右、再后退一层。各层绕竖轴做透视旋转（顶边与基线同时倾斜）。
    """
    asp = {k: w / h for k, (h, w) in sizes.items()}

    def fit(frac_w: float, asp_key: str) -> float:
        w = frac_w * CANVAS_W
        if w / asp[asp_key] > MAX_H:
            w = MAX_H * asp[asp_key]
        return w

    wn = fit(LAYOUT_FRAC["near_w"], "near")
    wm = fit(LAYOUT_FRAC["mid_w"], "mid")
    wf = fit(LAYOUT_FRAC["far_w"], "far")
    widths = {"near": wn, "mid": wm, "far": wf}
    heights = {k: widths[k] / asp[k] for k in widths}
    xs = {"near": MARGIN_L,
          "mid": LAYOUT_FRAC["mid_right"] * CANVAS_W - wm,
          "far": CANVAS_W - MARGIN_R - wf}
    yb = {"near": 0.0, "mid": -DEPTH_ROW, "far": -2.0 * DEPTH_ROW}

    def quads_at(shift: float) -> dict[str, list[tuple[float, float]]]:
        q = {}
        for name in ("near", "mid", "far"):
            x, w, h = xs[name], widths[name], heights[name]
            y = yb[name] + shift
            t, yw = TILT[name], YAW[name]
            bl = (x, y - t * w / 2.0)
            br = (x + w, y + t * w / 2.0)
            tl = (x, bl[1] - h * (1.0 - yw))
            tr = (x + w, br[1] - h * (1.0 + yw))
            q[name] = [tl, tr, br, bl]
        return q

    q0 = quads_at(0.0)
    top = min(min(p[1] for p in q0[n]) for n in q0)
    shift = (inset_bottom + TOP_GAP) - top
    quads = quads_at(shift)
    canvas_h = max(quads[n][2][1] for n in quads) + TAG_GAP + (2 * TAG_LH + 2 * TAG_PAD[1]) + BOTTOM_PAD
    return quads, float(canvas_h)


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


def ground_shadow(canvas: np.ndarray, alpha_src: np.ndarray,
                  quad: list[tuple[float, float]]) -> np.ndarray:
    """立牌脚下的桌面投影：把剪影压扁向后右方倾斜成地面阴影，并加沿基线的接触阴影。"""
    H, W = canvas.shape[:2]
    hs, ws = alpha_src.shape
    TL, TR, BR, BL = quad
    hp = 0.5 * ((BR[1] - TR[1]) + (BL[1] - TL[1]))
    src = np.float32([[0, 0], [ws, 0], [ws, hs], [0, hs]])
    dst = np.float32([[TL[0] + 0.44 * hp, BL[1] - 0.20 * hp],
                      [TR[0] + 0.52 * hp, BR[1] - 0.20 * hp],
                      [BR[0] + 12, BR[1] + 10],
                      [BL[0] + 12, BL[1] + 10]])
    m = cv2.getPerspectiveTransform(src, dst)
    sh = cv2.warpPerspective(alpha_src, m, (W, H), flags=cv2.INTER_LINEAR)
    sh = cv2.GaussianBlur(sh, (0, 0), 20.0)
    band = np.zeros((H, W), np.float32)
    cv2.line(band, (int(round(BL[0])), int(round(BL[1] + 8))),
             (int(round(BR[0])), int(round(BR[1] + 8))), 1.0, 22)
    band = cv2.GaussianBlur(band, (0, 0), 11.0)
    s = np.clip(sh * 0.20 + band * 0.26, 0.0, 0.55)
    return canvas * (1.0 - s[..., None]) + SHADOW[None, None, :] * s[..., None]


def add_upright(canvas: np.ndarray, rgba: np.ndarray,
                quad: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """把立牌按透视四边形贴到画布上。返回 (canvas, 屏幕空间 alpha)。"""
    h, w = rgba.shape[:2]
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src_pts, np.float32(quad))
    size = (canvas.shape[1], canvas.shape[0])
    warped = cv2.warpPerspective(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), m, size,
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
    rgb = warped[..., [2, 1, 0]].astype(np.float32)
    a = warped[..., 3].astype(np.float32) / 255.0
    a_sh = cv2.warpAffine(a, np.float32([[1, 0, 6], [0, 1, -6]]), size)
    sh = cv2.GaussianBlur(a_sh, (0, 0), 9) * 0.16
    canvas = canvas * (1.0 - sh[..., None]) + SHADOW[None, None, :] * sh[..., None]
    return canvas * (1.0 - a[..., None]) + rgb * a[..., None], a


def base_y(quad: list[tuple[float, float]], x: float) -> float:
    x0, x1 = quad[3][0], quad[2][0]
    return float(quad[3][1] + (x - x0) * (quad[2][1] - quad[3][1]) / max(x1 - x0, 1e-6))


def tag_anchor_x(alpha: np.ndarray, quad: list[tuple[float, float]], vis_left: float) -> float:
    """在可见区段内挑底边不透明段最宽处的中心作为标签横坐标（沿倾斜基线采样）。"""
    x0, x1 = quad[3][0], quad[2][0]
    lo, hi = int(max(x0, vis_left) + 30), int(x1 - 30)
    if hi <= lo:
        return 0.5 * (max(x0, vis_left) + x1)
    cols = np.arange(lo, hi + 1)
    hits = np.zeros(len(cols), bool)
    H = alpha.shape[0]
    for off in (4, 7, 11, 16, 22):
        ys = np.clip((np.array([base_y(quad, c) for c in cols]) - off).astype(int), 0, H - 1)
        hits |= alpha[ys, cols] > 0.45
    xs = cols[hits]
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
                sigma: float = 12, off: tuple[int, int] = (6, 8), opacity: float = 0.20) -> np.ndarray:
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


def draw_inline_badge(draw: ImageDraw.ImageDraw, x: float, y: float, s: str,
                      font: ImageFont.FreeTypeFont) -> None:
    tw = text_w(draw, s, font)
    draw.rounded_rectangle([x, y, x + tw + 24, y + font.size + 14], radius=4,
                           fill=BADGE_FILL, outline=BADGE_LINE, width=2)
    draw.text((x + 12, y + 5), s, font=font, fill=(36, 33, 29))


def draw_layer_tag(draw: ImageDraw.ImageDraw, ax: float, ay: float, tag_top: float,
                   lines: list[str], font: ImageFont.FreeTypeFont) -> None:
    lh = TAG_LH
    tw = max(text_w(draw, s, font) for s in lines) + 2 * TAG_PAD[0]
    th = len(lines) * lh + 2 * TAG_PAD[1]
    draw.line([(ax, ay), (ax, tag_top)], fill=(112, 103, 90), width=2)
    draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=(96, 88, 76))
    draw.rounded_rectangle([ax - tw / 2, tag_top, ax + tw / 2, tag_top + th], radius=5,
                           fill=TAG_FILL, outline=TAG_LINE, width=2)
    for i, s in enumerate(lines):
        draw.text((ax - text_w(draw, s, font) / 2, tag_top + TAG_PAD[1] + i * lh), s,
                  font=font, fill=TEXT)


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

    # ---------- 小图尺寸 ----------
    inner_w = INSET_W
    inner_h = max(1, round(inner_w * k))
    inset_bottom = INSET_Y + inner_h

    # ---------- 三张异形立牌 + 错落透视排版 ----------
    layers = {name: load_layer(src, meta, labels_path, name, ignore_ids=ignore_ids or None,
                               top_crop=top_crop.get(name, 0.0))
              for name in ("far", "mid", "near")}
    sizes = {name: rgba.shape[:2] for name, rgba in layers.items()}
    quads, canvas_h = make_layout(sizes, inset_bottom)
    canvas_h = int(round(canvas_h))

    yy, xx = np.mgrid[0:canvas_h, 0:CANVAS_W].astype(np.float32)
    rr = np.sqrt(((xx - CANVAS_W / 2) / (CANVAS_W / 2)) ** 2 +
                 ((yy - canvas_h / 2) / (canvas_h / 2)) ** 2) / np.sqrt(2)
    t = smoothstep(0.45, 1.05, rr)[..., None]
    canvas = BG_CENTER * (1.0 - t) + BG_EDGE * t

    alphas: dict[str, np.ndarray] = {}
    for name in ("far", "mid", "near"):          # 远→近依次贴图，每层先铺脚下投影
        rgba = style_layer(layers[name], **STYLE[name])
        canvas = ground_shadow(canvas, rgba[..., 3].astype(np.float32) / 255.0, quads[name])
        canvas, alphas[name] = add_upright(canvas, rgba, quads[name])

    # ---------- 左上原画 / 深度图小图（白边细框 + 淡投影 + 角标） ----------
    x_img, x_dep = INSET_X, INSET_X + INSET_W + INSET_GAP
    for bx in (x_img, x_dep):
        canvas = shadow_rect(canvas, (bx, INSET_Y, bx + inner_w, INSET_Y + inner_h))

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    f_badge = ImageFont.truetype(FONT, 32)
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
        draw.rectangle([bx - 4, INSET_Y - 4, bx + inner_w + 3, INSET_Y + inner_h + 3],
                       fill=(252, 250, 246), outline=(196, 188, 174), width=2)
        img.paste(Image.fromarray(im_rgb), (bx, INSET_Y))
        draw.rectangle([bx, INSET_Y, bx + inner_w - 1, INSET_Y + inner_h - 1],
                       outline=(178, 170, 156), width=1)
        draw_inline_badge(draw, bx + 8, INSET_Y + 8, label, f_badge)

    # ---------- 立牌标签：挂在各自基线下方，宋体两行 ----------
    vis_left = {"near": quads["near"][3][0], "mid": quads["near"][2][0], "far": quads["mid"][2][0]}
    f_tag = ImageFont.truetype(FONT, TAG_FONT)
    print(f"layout: canvas={CANVAS_W}x{canvas_h}")
    for n2 in ("near", "mid", "far"):
        q = quads[n2]
        print(f"  {n2:4s}: x[{q[0][0]:.0f},{q[1][0]:.0f}]  top y(L/R)=[{q[0][1]:.0f},{q[1][1]:.0f}]  "
              f"base y(L/R)=[{q[3][1]:.0f},{q[2][1]:.0f}]  yaw={YAW[n2]:+.3f} tilt={TILT[n2]:+.3f}")
    for name, lines in TAGS:
        ax = tag_anchor_x(alphas[name], quads[name], vis_left[name])
        ay = base_y(quads[name], ax)
        tag_top = ay + TAG_GAP
        draw_layer_tag(draw, ax, ay, tag_top, lines, f_tag)
        print(f"tag {name:4s}: attach=({ax:.0f}, {ay:.0f})  tag_top={tag_top:.0f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=args.quality)
    print(f"sideview -> {out}  {img.size}")


if __name__ == "__main__":
    main()

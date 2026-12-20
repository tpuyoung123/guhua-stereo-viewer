"""分层级层序修正：触地点定深 + 层内细节保留（手动算法，CPU）。

两个判据：
- contact（默认）：先求每层的**触地点**——层内像素在画面上的最低位置（98% 分位行），
  以及该处一小段底带内的模型深度中位数。物体与地面的接触点决定它的远近，
  比"整层平均纵向位置"更符合中国画"移动视点/地平面"的构图规则
  （Ma et al. 2011, Binocular Stereopsis of Traditional Chinese Paintings）。
- meany：旧判据（层内平均纵坐标），保留用于 A/B 对照。

分层来源：
- k-means 深度分层（默认，--k）
- 外部掩码（--masks）：单张标签图，或一个掩码目录（每张 PNG 一个层）。
  ink_layers.py 的 SLIC 区域分割、SAM / FastSAM 的掩码都能直接喂进来。

用法：
    python -m src.layer_order assets/raw/xishan_crop_trees_2048.jpg \
        --depth outputs/experiments/ink_prior_test/xishan_crop_trees_2048_fused_depth16.png \
        --masks outputs/experiments/ink_layers/xishan_crop_trees_2048_labels.png \
        --beta 0.6 --out outputs/layer_order_contact
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..core.common import colorize, guided_filter, label, load_depth16, percentile_norm, read_image


def quantize_layers(depth: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """1D k-means 量化，返回 (每像素层号, 各层中心值)。"""
    d = depth.reshape(-1)
    rng = np.random.default_rng(seed)
    sample = d[rng.choice(d.size, size=min(200_000, d.size), replace=False)].reshape(-1, 1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(sample.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    centers = np.sort(centers.ravel())

    bounds = (centers[:-1] + centers[1:]) / 2
    rank = np.searchsorted(bounds, d).reshape(depth.shape).astype(np.int32)
    rank = cv2.medianBlur(rank.astype(np.uint8), 5).astype(np.int32)  # 去掉孤立像素
    return rank, centers


def load_masks(path: str, shape: tuple[int, int]) -> np.ndarray:
    """读取外部掩码：标签图，或目录下每张 PNG 一个二值层（文件名顺序即层号）。"""
    p = Path(path)
    h, w = shape
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".bmp"})
        if not files:
            raise SystemExit(f"掩码目录为空：{p}")
        rank = np.zeros(shape, np.int32)
        for i, f in enumerate(files, start=1):
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise SystemExit(f"掩码读取失败：{f}")
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            rank[m > 127] = i
        return rank

    lab = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise SystemExit(f"掩码读取失败：{p}")
    if lab.ndim == 3:
        lab = cv2.cvtColor(lab, cv2.COLOR_BGR2GRAY)
    if lab.dtype != np.uint8:
        lab = np.clip(lab.astype(np.float64), 0, 65535)
        lab = np.round(lab / max(65535.0 / 255.0, 1.0)).astype(np.uint8)
    if lab.shape[:2] != (h, w):
        lab = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
    return lab.astype(np.int32)


def contact_stats(depth: np.ndarray, mask: np.ndarray,
                  q: float = 0.98, band_frac: float = 0.02) -> dict[str, float]:
    """触地点：层内纵向 98% 分位行 + 该行上方一小段底带的深度中位数。"""
    h = depth.shape[0]
    rows = np.flatnonzero(mask.any(axis=1))
    counts = mask.sum(axis=1)[rows]
    cum = np.cumsum(counts)
    con_row = int(rows[np.searchsorted(cum, q * counts.sum())])

    band = max(1, int(round(band_frac * h)))
    r0 = max(0, con_row - band)
    sub = depth[r0:con_row + 1][mask[r0:con_row + 1]]
    if sub.size == 0:
        sub = depth[con_row][mask[con_row]]
    return {
        "contact_y": con_row / max(h - 1, 1),
        "contact_row": float(con_row),
        "contact_depth": float(np.median(sub)) if sub.size else 0.0,
        "contact_pixels": float(sub.size),
    }


def reorder(depth: np.ndarray, rank: np.ndarray, criterion: str, beta: float,
            min_area: float = 0.002, background: int | None = None,
            residual_gain: float = 0.35) -> tuple[np.ndarray, list[dict[str, float]]]:
    """按层重定序，返回 (新深度, 层统计表)。深度亮=近。"""
    h, w = depth.shape
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w)) / max(h - 1, 1)

    stats: list[dict[str, float]] = []
    for i in np.unique(rank):
        if background is not None and i == background:  # 掩码未覆盖处 = 最远
            continue
        m = rank == i
        area = float(m.mean())
        if area < min_area:  # 面积过小的碎片不参与定序，交给引导滤波填补
            continue
        s = contact_stats(depth, m)
        s.update(id=int(i), area=area,
                 mean_y=float(ys[m].mean()), old=float(depth[m].mean()))
        stats.append(s)
    if not stats:
        raise SystemExit("没有可用的层（掩码为空或面积全小于 --min-area？）")

    if criterion == "contact":
        # 模型证据：按触地深度排序（层数少、深度差极小时不做人为放大）
        depths = np.array([s["contact_depth"] for s in stats], dtype=np.float32)
        order = sorted(range(len(stats)), key=lambda j: stats[j]["contact_depth"])
        for r, j in enumerate(order):
            stats[j]["model_level"] = (0.5 if depths.max() - depths.min() < 0.02
                                       else r / max(len(stats) - 1, 1))
        # 构图证据：触地行归一化到本图内，避免"远山也落在画面中部"带来绝对偏移
        ys_contact = np.array([s["contact_y"] for s in stats], dtype=np.float32)
        lo, hi = ys_contact.min(), ys_contact.max()
        span = hi - lo
        for s in stats:
            s["prior_level"] = ((s["contact_y"] - lo) / span) if span >= 0.05 else 0.5
            s["new_level"] = (1 - beta) * s["model_level"] + beta * s["prior_level"]
    else:
        order = sorted(range(len(stats)), key=lambda j: stats[j]["mean_y"])
        for r, j in enumerate(order):
            stats[j]["y_rank"] = r / max(len(stats) - 1, 1)
        old_vals = np.array([s["old"] for s in stats], dtype=np.float32)
        lo, hi = old_vals.min(), old_vals.max()
        for s in stats:
            old_level = (s["old"] - lo) / max(hi - lo, 1e-6)
            s["model_level"] = old_level
            s["prior_level"] = s["y_rank"]
            s["new_level"] = (1 - beta) * old_level + beta * s["y_rank"]

    out = np.zeros_like(depth, dtype=np.float32)
    for s in stats:
        m = rank == s["id"]
        out[m] = s["new_level"] + residual_gain * (depth[m] - s["old"])
    return percentile_norm(out, 0.5, 99.5), stats


def draw_contacts(bgr: np.ndarray, rank: np.ndarray, stats: list[dict[str, float]]) -> np.ndarray:
    """在原画上标出每层的触地行，方便核对层序是否符合构图。"""
    vis = bgr.copy()
    h, w = rank.shape
    for s in stats:
        m = rank == s["id"]
        xs = np.flatnonzero(m.any(axis=0))
        if xs.size == 0:
            continue
        y = int(round(s["contact_row"]))
        color = (0, 220, 120) if s["new_level"] >= 0.5 else (80, 160, 255)
        cv2.line(vis, (int(xs[0]), y), (int(xs[-1]), y), color, 3)
        cv2.putText(vis, f"{s['id']}", (int(xs[0]) + 4, max(y - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description="分层定序：触地点定深 + 层内细节保留")
    ap.add_argument("image")
    ap.add_argument("--depth", required=True, help="16-bit 深度 PNG（亮=近）")
    ap.add_argument("--masks", default=None, help="外部掩码：标签图或掩码目录")
    ap.add_argument("--k", type=int, default=5, help="k-means 层数（无掩码时生效）")
    ap.add_argument("--criterion", choices=["contact", "meany"], default="contact")
    ap.add_argument("--beta", type=float, default=0.6, help="触地点构图证据权重 0~1")
    ap.add_argument("--min-area", type=float, default=0.002, help="小于该面积占比的碎片层不参与定序")
    ap.add_argument("--out", default="outputs/layer_order_contact")
    args = ap.parse_args()

    bgr = read_image(args.image)
    depth = load_depth16(args.depth, bgr.shape[:2])

    if args.masks:
        rank = load_masks(args.masks, depth.shape)
        centers = np.array([])
        background = 0  # 掩码未覆盖区域
    else:
        rank, centers = quantize_layers(depth, args.k)
        background = None

    ordered, stats = reorder(depth, rank, args.criterion, args.beta, args.min_area, background)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ordered = percentile_norm(guided_filter(gray, ordered, r=8, eps=1e-3), 0.5, 99.5)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    cv2.imwrite(str(out / f"{stem}_ordered_depth16.png"), (ordered * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / f"{stem}_ordered_color.png"), colorize(ordered))
    scale_layer = max(int(rank.max()), 1)
    layer_vis = cv2.applyColorMap((rank.astype(np.float32) / scale_layer * 255).round().astype(np.uint8),
                                  cv2.COLORMAP_TURBO)
    cv2.imwrite(str(out / f"{stem}_layers.png"), layer_vis)
    contacts = draw_contacts(bgr, rank, stats)
    cv2.imwrite(str(out / f"{stem}_contacts.jpg"), contacts, [cv2.IMWRITE_JPEG_QUALITY, 92])

    panels = [label(bgr.copy(), "original"), label(colorize(depth), "fused"),
              label(colorize(ordered), f"ordered {args.criterion} b={args.beta:g}"),
              label(layer_vis, "layers")]
    row = np.hstack(panels)
    row = cv2.resize(row, None, fx=1800 / row.shape[1], fy=1800 / row.shape[1],
                     interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{stem}_compare.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"layers={len(stats)}  criterion={args.criterion}  beta={args.beta:g}")
    print(f"{'层':>3s}{'面积%':>8s}{'触地行':>9s}{'触地深度':>10s}"
          f"{'平均纵坐标':>10s}{'旧层深':>8s}{'新等级':>8s}")
    for s in sorted(stats, key=lambda x: x["id"]):
        print(f"{s['id']:3d}{s['area']*100:8.1f}{s['contact_y']:9.2f}{s['contact_depth']:10.3f}"
              f"{s['mean_y']:10.2f}{s['old']:8.2f}{s['new_level']:8.2f}")
    if centers.size:
        print(f"centers    : {np.round(centers, 3)}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

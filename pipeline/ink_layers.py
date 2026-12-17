"""墨色区域分割：把一张画自动切成"类物体"区域，供 layer_order.py 分层使用。

不依赖深度模型和额外权重：SLIC 超像素 → 区域邻接图按 Lab 颜色合并 → 小区域
并入相邻大区域。得到的每块区域近似"一个物体/一片山石/一块留白"，比按深度
k-means 分层更接近层序所需的对象粒度（对应 Liu et al. 2023 的语义分割路线）。

若已有 SAM / FastSAM 掩码，不必用本脚本：直接把掩码目录或标签图传给
    python -m pipeline.layer_order ... --masks <掩码路径>

用法：
    python -m pipeline.ink_layers assets/raw/xishan_crop_trees_2048.jpg \
        --max-side 1024 --max-layers 12 --out outputs/ink_layers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .common import read_image


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        p = self.parent
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def superpixels(bgr: np.ndarray, region_size: int) -> tuple[np.ndarray, int]:
    """SLIC 超像素，返回 (标签图, 数量)。需要 opencv-contrib（cv2.ximgproc）。"""
    if not hasattr(cv2, "ximgproc"):
        raise SystemExit("ink_layers 需要 opencv-contrib-python（cv2.ximgproc.SLIC）；"
                         "请先 pip install -r requirements.txt")
    slic = cv2.ximgproc.createSuperpixelSLIC(
        bgr, algorithm=cv2.ximgproc.SLIC, region_size=region_size, ruler=10.0)
    slic.iterate(10)
    slic.enforceLabelConnectivity(max(region_size, 8))
    return slic.getLabels(), int(slic.getNumberOfSuperpixels())


def region_features(lab: np.ndarray, sp: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """每个超像素的颜色均值与面积。"""
    flat = sp.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float64)

    def mean_of(ch: np.ndarray) -> np.ndarray:
        return np.bincount(flat, weights=ch.ravel(), minlength=n) / np.maximum(cnt, 1)

    color = np.stack([mean_of(lab[..., 0]), mean_of(lab[..., 1]), mean_of(lab[..., 2])], axis=1)
    return color, cnt


def adjacency(sp: np.ndarray) -> np.ndarray:
    """四邻域相邻超像素对（去重、升序）。"""
    pairs = np.concatenate([
        np.stack([sp[:, :-1].ravel(), sp[:, 1:].ravel()], axis=1),
        np.stack([sp[:-1, :].ravel(), sp[1:, :].ravel()], axis=1),
    ])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs.sort(axis=1)
    return np.unique(pairs, axis=0)


def merge_adjacent(color: np.ndarray, cnt: np.ndarray,
                   pairs: np.ndarray, thresh: float, max_rounds: int = 8) -> np.ndarray:
    """区域邻接图上按颜色距离并查集合并，返回每个超像素的根编号。"""
    n = len(cnt)
    uf = UnionFind(n)
    tiny = max(4.0, 0.002 * cnt.sum())  # 面积过小的超像素放宽阈值

    for _ in range(max_rounds):
        roots = np.array([uf.find(i) for i in range(n)])
        _, inv = np.unique(roots, return_inverse=True)
        w = np.bincount(inv, weights=cnt)
        col = np.stack([np.bincount(inv, weights=color[:, c] * cnt) for c in range(3)], axis=1)
        col = col / np.maximum(w, 1)[:, None]

        merged = False
        for a, b in pairs:
            ia, ib = inv[uf.find(int(a))], inv[uf.find(int(b))]
            if ia == ib:
                continue
            dist = float(np.linalg.norm(col[ia] - col[ib]))
            limit = thresh * (1.8 if min(w[ia], w[ib]) < tiny else 1.0)
            if dist < limit:
                uf.union(int(a), int(b))
                merged = True
        if not merged:
            break

    return np.array([uf.find(i) for i in range(n)])


def neighbor_map(labels: np.ndarray) -> dict[int, list[int]]:
    """区域 → 相邻区域列表（按公共边界长度降序）。"""
    pairs = np.concatenate([
        np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1),
        np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1),
    ])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs.sort(axis=1)
    uniq, counts = np.unique(pairs, axis=0, return_counts=True)

    table: dict[int, list[tuple[int, int]]] = {}
    for (a, b), c in zip(uniq, counts):
        table.setdefault(int(a), []).append((int(b), int(c)))
        table.setdefault(int(b), []).append((int(a), int(c)))
    return {k: [i for i, _ in sorted(v, key=lambda t: -t[1])] for k, v in table.items()}


def absorb(labels: np.ndarray, targets: np.ndarray, neighbor: dict[int, list[int]]) -> None:
    """把 targets 里的区域并入公共边界最长的相邻区域（原地修改）。"""
    tset = {int(t) for t in targets}
    for rid in sorted(tset):
        cand = [c for c in neighbor.get(rid, []) if c not in tset]
        if not cand:
            cand = neighbor.get(rid, [])
        if not cand:
            continue
        labels[labels == rid] = cand[0]


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    """固定调色板着色，保证同一 label 每次同色。"""
    ids = np.unique(labels)
    palette = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    golden = 0.61803398875
    for i, lid in enumerate(ids):
        hsv = np.uint8([[[int(((i * golden) % 1.0) * 179), 170, 235]]])
        palette[lid] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return palette[labels]


def segment_regions(bgr: np.ndarray, max_side: int = 1024, region_size: int = 18,
                    color_thresh: float = 7.0, min_area: float = 0.003,
                    max_layers: int = 12) -> np.ndarray:
    """返回与原图同尺寸的区域标签图，编号 1..N（0 保留给未覆盖区域）。"""
    h, w = bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    sp, n_sp = superpixels(small, region_size)
    color, cnt = region_features(lab, sp, n_sp)
    roots = merge_adjacent(color, cnt, adjacency(sp), color_thresh)

    _, inv = np.unique(roots, return_inverse=True)
    labels = inv[sp]

    # 小区域并入邻居，再限制层数
    min_px = max(1, int(min_area * labels.size))
    absorb(labels, np.unique(labels)[np.bincount(labels.ravel()) < min_px], neighbor_map(labels))

    neighbor = neighbor_map(labels)
    ids, counts = np.unique(labels, return_counts=True)
    if len(ids) > max_layers:
        keep = set(int(i) for i in ids[np.argsort(-counts)[:max_layers]])
        absorb(labels, np.array([int(i) for i in ids if int(i) not in keep]), neighbor)

    ids = np.unique(labels)
    remap = np.zeros(int(ids.max()) + 1, np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    labels = remap[labels]
    return cv2.resize(labels.astype(np.float32), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="墨色区域分割：SLIC 超像素 + Lab 颜色合并")
    ap.add_argument("image")
    ap.add_argument("--max-side", type=int, default=1024, help="分割时的工作分辨率长边")
    ap.add_argument("--region-size", type=int, default=18, help="SLIC 超像素尺寸")
    ap.add_argument("--color-thresh", type=float, default=7.0, help="Lab 颜色合并阈值")
    ap.add_argument("--min-area", type=float, default=0.003, help="最小区域面积占比")
    ap.add_argument("--max-layers", type=int, default=12, help="保留的最大区域数")
    ap.add_argument("--out", default="outputs/ink_layers")
    args = ap.parse_args()

    bgr = read_image(args.image)
    h, w = bgr.shape[:2]

    full = segment_regions(bgr, args.max_side, args.region_size,
                           args.color_thresh, args.min_area, args.max_layers)
    color = colorize_labels(full)
    n_layers = int(full.max())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    ok = cv2.imwrite(str(out / f"{stem}_labels.png"), full)
    if not ok:
        raise SystemExit("标签图写入失败")
    cv2.imwrite(str(out / f"{stem}_labels_color.png"), color)
    cv2.imwrite(str(out / f"{stem}_labels_overlay.jpg"),
                cv2.addWeighted(bgr, 0.55, color, 0.45, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])

    print(f"layers={n_layers}  size={w}x{h}")
    print(f"{'层':>3s}{'面积%':>8s}{'平均墨色':>9s}{'平均纵坐标':>10s}")
    g_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ys = np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w))
    for lid in range(1, n_layers + 1):
        m = full == lid
        print(f"{lid:3d}{m.mean()*100:8.2f}{g_full[m].mean():9.2f}{ys[m].mean():10.2f}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

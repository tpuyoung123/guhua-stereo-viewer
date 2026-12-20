"""自动三层分组 + 景物整体性约束（探究工具，CPU）。

在既有管线之上探索「自动分层」与「同一景物不被拆层」：
    - level    : 直接用 scene.json 的区域 level 做面积加权 1D 最优 3 类聚类（基线）
    - contact  : 只用触地行 contact_y 做同类聚类（构图先验基线）
    - object   : 先用 SlimSAM 对象掩码把区域合并成「景物单元」（同体区域并为一个单元），
                 再对单元整体重算触地点定序（整物触地投票）→ 3 类聚类
    - constrain: level 聚类后套用 object_masks.apply_object_constraints（既有做法）

用法：
    python -m src.auto_group outputs/xishan_large --method level
    python -m src.auto_group outputs/shenzhou_large --method object \
        --objects outputs/shenzhou_large/objects/objects.png --out outputs/shenzhou_large/auto_group
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.common import load_depth16, read_image
from ..depth import optimize as depth_optimize
from . import order as layer_order
from .masks import apply_object_constraints
from .regions import UnionFind, colorize_labels

GROUP_ORDER = ("far", "mid", "near")
GROUP_BGR = {"far": (166, 143, 111), "mid": (94, 162, 201), "near": (63, 85, 184)}
GROUP_NAMES = ("far", "mid", "near")
METHODS = ("level", "contact", "object", "constrain")


def load_labels(path: Path, shape: tuple[int, int]) -> np.ndarray:
    lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise SystemExit(f"标签图读取失败：{path}")
    if lab.ndim == 3:
        lab = lab[..., 0]
    if lab.shape[:2] != tuple(shape):
        lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return lab.astype(np.int32)


def load_objects(path: Path, shape: tuple[int, int]) -> np.ndarray:
    obj = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if obj is None:
        raise SystemExit(f"对象分区图读取失败：{path}")
    if obj.ndim == 3:
        obj = obj[..., 0]
    if obj.shape[:2] != tuple(shape):
        obj = cv2.resize(obj, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return obj.astype(np.int32)


def compute_fused_depth(scene_dir: Path) -> np.ndarray:
    """按 scene.json 记录的优化参数重算 fused 深度（与 run_pipeline 定序输入一致）。"""
    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    bgr = read_image(scene_dir / "original.jpg")
    d_model = load_depth16(scene_dir / "depth_model16.png", bgr.shape[:2])
    opt = scene.get("optimize", {})
    res = depth_optimize.optimize_depth(
        bgr, d_model, alpha=float(opt.get("alpha", 0.35)),
        framing=opt.get("framing", "gaoyuan"), void_strength=float(opt.get("void_strength", 0.85)))
    return res["fused"]


def optimal_1d_clusters(values: np.ndarray, weights: np.ndarray, k: int = 3) -> np.ndarray:
    """1D 面积加权最优 k 聚类（精确 DP，最小化加权类内平方和），返回 0..k-1（值升序）。"""
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(x)
    k = max(1, min(int(k), n))
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]

    cw = np.concatenate([[0.0], np.cumsum(ws)])
    cx = np.concatenate([[0.0], np.cumsum(ws * xs)])
    cx2 = np.concatenate([[0.0], np.cumsum(ws * xs * xs)])

    def cost(i: int, j: int) -> float:
        sw = cw[j] - cw[i]
        if sw <= 1e-12:
            return 0.0
        sx = cx[j] - cx[i]
        return float(cx2[j] - cx2[i] - sx * sx / sw)

    inf = float("inf")
    dp = np.full((k + 1, n + 1), inf)
    back = np.zeros((k + 1, n + 1), dtype=np.int32)
    dp[0][0] = 0.0
    for t in range(1, k + 1):
        for j in range(t, n + 1):
            best, arg = inf, t - 1
            for i in range(t - 1, j):
                v = dp[t - 1][i] + cost(i, j)
                if v < best:
                    best, arg = v, i
            dp[t][j] = best
            back[t][j] = arg

    assign = np.zeros(n, dtype=np.int32)
    j = n
    for t in range(k, 0, -1):
        i = int(back[t][j])
        assign[order[i:j]] = t - 1
        j = i
    return assign


def build_units(labels: np.ndarray, objects: np.ndarray,
                min_share: float = 0.15, majority: float = 0.60,
                max_ratio: float = 3.0) -> tuple[np.ndarray, dict[int, list[int]]]:
    """用对象分区图把区域号合并为景物单元（同一对象的区域并为一个单元）。"""
    ids = [int(v) for v in np.unique(labels) if v > 0]
    uf = UnionFind(len(ids))
    idx = {rid: i for i, rid in enumerate(ids)}
    for o in (int(v) for v in np.unique(objects) if v > 0):
        m = objects == o
        if not m.any():
            continue
        vals, cnt = np.unique(labels[m], return_counts=True)
        share = cnt / max(int(cnt.sum()), 1)
        k = int(np.argmax(share))
        major_id, major_share = int(vals[k]), float(share[k])
        if major_id == 0 or major_share < majority:
            continue
        obj_frac = float(m.mean())
        for v, f in zip(vals, share):
            vid = int(v)
            if vid == 0 or vid == major_id or f < min_share:
                continue
            if float((labels == vid).mean()) > max_ratio * max(obj_frac, 1e-9):
                continue
            uf.union(idx[major_id], idx[vid])

    roots = {r: uf.find(i) for r, i in idx.items()}
    unit_of_region = {}
    root2unit = {}
    for rid in ids:
        root = roots[rid]
        if root not in root2unit:
            root2unit[root] = len(root2unit) + 1
        unit_of_region[rid] = root2unit[root]

    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for rid, uid in unit_of_region.items():
        lut[rid] = uid
    unit_labels = lut[np.clip(labels, 0, len(lut) - 1)]
    unit_regions: dict[int, list[int]] = {}
    for rid, uid in unit_of_region.items():
        unit_regions.setdefault(uid, []).append(rid)
    for uid in unit_regions:
        unit_regions[uid].sort()
    return unit_labels, unit_regions


def _groups_from_assign(ids: list[int], assign: np.ndarray, k: int = 3) -> dict[str, set[int]]:
    names = ("far", "mid", "near") if k == 3 else tuple(f"g{i}" for i in range(k))
    out = {n: set() for n in names}
    for rid, a in zip(ids, assign):
        out[names[int(a)]].add(int(rid))
    return out


def _scene_levels(scene_dir: Path) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    layers = scene.get("layers", [])
    ids = [int(l["id"]) for l in layers]
    level = np.array([float(l.get("level", 0.0)) for l in layers], dtype=np.float64)
    contact_y = np.array([float(l.get("contact_y", 0.0)) for l in layers], dtype=np.float64)
    area = np.array([float(l.get("area", 1.0)) for l in layers], dtype=np.float64)
    return ids, level, contact_y, area


def auto_group(scene_dir: Path, method: str = "level", objects_path: Path | None = None,
               beta: float = 0.6, k: int = 3, min_share: float = 0.15,
               majority: float = 0.60, max_ratio: float = 3.0) -> dict:
    """返回 {"groups": {far,mid,near: set}, "regions": [...], "meta": {...}}。"""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    scene = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    img = scene["image"]
    labels = load_labels(scene_dir / "labels.png", (int(img["height"]), int(img["width"])))
    ids, level, contact_y, area = _scene_levels(scene_dir)

    meta = {"method": method, "beta": beta, "k": k, "units": len(ids), "merged": []}
    objects = None
    if objects_path is not None:
        objects = load_objects(objects_path, labels.shape)

    if method == "level" or method == "contact":
        values = level if method == "level" else contact_y
        assign = optimal_1d_clusters(values, area, k=k)
        groups = _groups_from_assign(ids, assign, k)
        unit_assign = {rid: assign[i] for i, rid in enumerate(ids)}
    elif method == "constrain":
        if objects is None:
            raise SystemExit("constrain 需要 --objects")
        assign = optimal_1d_clusters(level, area, k=k)
        groups = _groups_from_assign(ids, assign, k)
        groups, moves, notes = apply_object_constraints(
            labels, objects, groups, min_share, majority, max_ratio)
        meta.update({"moves": moves, "notes": notes})
        unit_assign = {rid: next(i for i, n in enumerate(("far", "mid", "near")) if rid in groups[n])
                       for rid in ids}
    else:  # object
        if objects is None:
            raise SystemExit("object 需要 --objects")
        unit_labels, unit_regions = build_units(labels, objects, min_share, majority, max_ratio)
        fused = compute_fused_depth(scene_dir)
        background = 0 if (unit_labels == 0).any() else None
        _, stats = layer_order.reorder(fused, unit_labels, "contact", beta,
                                       min_area=0.0, background=background)
        uids = [int(s["id"]) for s in stats]
        ulevel = np.array([float(s["new_level"]) for s in stats], dtype=np.float64)
        uarea = np.array([float(s["area"]) for s in stats], dtype=np.float64)
        kk = max(1, min(k, len(uids)))
        uassign = optimal_1d_clusters(ulevel, uarea, k=kk)
        groups = {n: set() for n in GROUP_NAMES[:kk]} if kk == 3 else {f"g{i}": set() for i in range(kk)}
        names = GROUP_NAMES if kk == 3 else tuple(f"g{i}" for i in range(kk))
        for uid, a in zip(uids, uassign):
            for rid in unit_regions.get(uid, []):
                groups[names[int(a)]].add(rid)
        unit_assign = {}
        for uid, a in zip(uids, uassign):
            for rid in unit_regions.get(uid, []):
                unit_assign[rid] = int(a)
        meta["units"] = len(uids)
        meta["merged"] = [v for v in unit_regions.values() if len(v) > 1]
        meta["unit_levels"] = {str(uid): round(float(lv), 4) for uid, lv in zip(uids, ulevel)}
        meta["unit_regions"] = {str(uid): v for uid, v in unit_regions.items()}

    regions = []
    for i, rid in enumerate(ids):
        regions.append({
            "id": rid,
            "level": round(float(level[i]), 4),
            "contactY": round(float(contact_y[i]), 4),
            "area": round(float(area[i]), 4),
            "group": next((n for n in GROUP_NAMES if rid in groups.get(n, set())), "none"),
        })
    return {"groups": {n: sorted(groups.get(n, set())) for n in GROUP_NAMES},
            "regions": regions, "meta": meta}


def render_groups_overlay(bgr: np.ndarray, labels: np.ndarray, groups: dict[str, set[int]],
                          title: str = "", scale_width: int = 900) -> np.ndarray:
    h, w = bgr.shape[:2]
    overlay = bgr.astype(np.float32)
    for name in GROUP_ORDER:
        ids = groups.get(name, set())
        if not ids:
            continue
        m = np.isin(labels, list(ids))
        color = np.array(GROUP_BGR[name], dtype=np.float32)
        overlay[m] = 0.42 * overlay[m] + 0.58 * color
    vis = np.clip(overlay, 0, 255).astype(np.uint8)
    for rid in (int(v) for v in np.unique(labels) if v > 0):
        ys, xs = np.where(labels == rid)
        if len(ys) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        cv2.putText(vis, str(rid), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(vis, str(rid), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if title:
        bar = np.full((46, vis.shape[1], 3), 28, np.uint8)
        cv2.putText(bar, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (238, 238, 238), 2, cv2.LINE_AA)
        vis = np.vstack([bar, vis])
    if vis.shape[1] > scale_width:
        s = scale_width / vis.shape[1]
        vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description="自动三层分组 + 景物整体性约束（探究工具）")
    ap.add_argument("scene", help="场景输出目录（含 scene.json / labels.png / original.jpg）")
    ap.add_argument("--method", choices=list(METHODS), default="level")
    ap.add_argument("--objects", default="", help="object_masks.py 产出的 objects.png（object/constrain 需要）")
    ap.add_argument("--beta", type=float, default=0.6, help="object 方法重定序时的构图证据权重")
    ap.add_argument("--k", type=int, default=3, help="分组数")
    ap.add_argument("--out", default=None, help="输出目录，默认 outputs/<scene>/auto_group")
    args = ap.parse_args()

    scene_dir = Path(args.scene)
    out = Path(args.out or scene_dir / "auto_group")
    out.mkdir(parents=True, exist_ok=True)
    objects_path = Path(args.objects) if args.objects else None

    res = auto_group(scene_dir, args.method, objects_path, beta=args.beta, k=args.k)
    groups = res["groups"]
    bgr = read_image(scene_dir / "original.jpg")
    labels = load_labels(scene_dir / "labels.png", bgr.shape[:2])
    vis = render_groups_overlay(bgr, labels, groups, title=f"{scene_dir.name} · {args.method}")
    cv2.imwrite(str(out / f"auto_groups_{args.method}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / f"auto_groups_{args.method}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    g = res["groups"]
    print(f"method={args.method}  units={res['meta'].get('units')}  k={args.k}")
    for name in ("near", "mid", "far"):
        if g.get(name):
            print(f"  {name:>4s} [{len(g[name])}]: {g[name]}")
    if res["meta"].get("merged"):
        print(f"  merged units: {res['meta']['merged']}")
    print(f"  build_three_layers args: --near {','.join(map(str, g['near']))} "
          f"--mid {','.join(map(str, g['mid']))} --far {','.join(map(str, g['far']))}")
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()

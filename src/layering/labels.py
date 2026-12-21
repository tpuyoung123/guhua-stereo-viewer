"""Stage 2 (graph-cut variant): object-level 3-layer LDI label generation.

Best-pipeline defaults:
  FH superpixel units (SLIC + FH predicate) -> residual nearest fill -> iterative cross-height merge
  -> graph-cut alpha-expansion graph cut (fixed K=3) -> degenerate-group guard + edge-weighted binary graph cut
  -> CLPD whole-tree majority vote + root-ground anchoring + tree inner-hole filling
  -> forced enclosed-hole fusion -> min-block absorption (0.1%)
  -> full-resolution edge-guided refinement (guided filter + light smoothing + full-res cleanup)
  -> low-texture semantic/region-continuity constraint (strict top-connected sky/cloud to far; coherent water vote)
CLPD semantics are optional; when sem_map is None semantic guard steps are skipped.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

# ---------- union-find ----------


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


# ---------- SLIC superpixels (ximgproc if available, else scikit-image) ----------


def superpixels(bgr: np.ndarray, region_size: int):
    h, w = bgr.shape[:2]
    if hasattr(cv2, "ximgproc"):
        slic = cv2.ximgproc.createSuperpixelSLIC(bgr, algorithm=cv2.ximgproc.SLIC, region_size=region_size, ruler=10.0)
        slic.iterate(10)
        slic.enforceLabelConnectivity(max(region_size, 8))
        return slic.getLabels().astype(np.int32), int(slic.getNumberOfSuperpixels())
    from skimage.segmentation import slic as sk_slic
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    n_seg = max(16, int(round((h * w) / float(max(region_size, 2) ** 2))))
    lab = sk_slic(rgb, n_segments=n_seg, compactness=10.0, sigma=0, start_label=0,
                  enforce_connectivity=True, channel_axis=-1)
    return lab.astype(np.int32), int(lab.max()) + 1


def region_features(lab: np.ndarray, sp: np.ndarray, n: int):
    flat = sp.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    def mean_of(ch):
        return np.bincount(flat, weights=ch.ravel(), minlength=n) / np.maximum(cnt, 1)
    color = np.stack([mean_of(lab[..., 0]), mean_of(lab[..., 1]), mean_of(lab[..., 2])], axis=1)
    return color, cnt


def adjacency(sp: np.ndarray) -> np.ndarray:
    pairs = np.concatenate([
        np.stack([sp[:, :-1].ravel(), sp[:, 1:].ravel()], axis=1),
        np.stack([sp[:-1, :].ravel(), sp[1:, :].ravel()], axis=1),
    ])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs.sort(axis=1)
    return np.unique(pairs, axis=0)


def extract_units(bgr: np.ndarray, depth: np.ndarray, region_size: int = 14, wd: float = 90.0,
                  k: float = 2.0, min_area: float = 0.0015, max_area: float = 1.0) -> np.ndarray:
    """FH units on SLIC superpixels: Lab + wd*depth mean edge weight, FH predicate, area filter."""
    h, w = bgr.shape[:2]
    sp, n_sp = superpixels(bgr, region_size)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    color, cnt = region_features(lab, sp, n_sp)
    dsum = np.bincount(sp.ravel(), weights=depth.ravel(), minlength=n_sp)
    dmean = dsum / np.maximum(cnt, 1)
    pairs = adjacency(sp)
    feat = np.hstack([color, (dmean * wd)[:, None]])
    wts = np.linalg.norm(feat[pairs[:, 0]] - feat[pairs[:, 1]], axis=1)
    order = np.argsort(wts)
    uf = UnionFind(n_sp)
    intdiff = np.zeros(n_sp, dtype=np.float64)
    for idx in order:
        ra, rb = uf.find(int(pairs[idx, 0])), uf.find(int(pairs[idx, 1]))
        if ra == rb:
            continue
        if wts[idx] <= min(intdiff[ra], intdiff[rb]) + k:
            uf.union(ra, rb)
            intdiff[uf.find(ra)] = wts[idx]
    roots = np.array([uf.find(i) for i in range(n_sp)])
    comp_px = np.bincount(roots, weights=cnt, minlength=n_sp)
    min_px = min_area * cnt.sum()
    for idx in order:
        ra, rb = uf.find(int(pairs[idx, 0])), uf.find(int(pairs[idx, 1]))
        if ra == rb:
            continue
        pa, pb = comp_px[ra], comp_px[rb]
        if pa < min_px or pb < min_px:
            uf.union(ra, rb)
            root = uf.find(ra)
            comp_px[root] = pa + pb
    roots = np.array([uf.find(i) for i in range(n_sp)])
    uniq, inv = np.unique(roots, return_inverse=True)
    area_by = np.bincount(inv, weights=cnt)
    keep = (area_by >= min_px) & (area_by <= max_area * cnt.sum())
    lut = np.full(len(uniq), -1, np.int32)
    nxt = 1
    for i, ok in enumerate(keep):
        if ok:
            lut[i] = nxt
            nxt += 1
    unit_s = np.where(lut[inv][sp] < 0, 0, lut[inv][sp]).astype(np.int32)
    res = unit_s == 0
    if res.any():
        nn, cc, st, _ = cv2.connectedComponentsWithStats(res.astype(np.uint8), connectivity=8)
        for i in range(1, nn):
            area = int(st[i, cv2.CC_STAT_AREA])
            if min_px <= area <= max_area * cnt.sum():
                unit_s[cc == i] = nxt
                nxt += 1
    # residual pixels (tiny/oversized leftovers) join nearest valid unit instead of unit 0
    valid = unit_s > 0
    if (~valid).any() and valid.any():
        inv = (~valid).astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(valid)
        idx = np.clip(lab[~valid] - 1, 0, len(ys) - 1)
        unit_s = unit_s.copy()
        unit_s[~valid] = unit_s[ys, xs][idx]
    return unit_s


# ---------- cross-height merge assets (from merge_units_exp.py) ----------

DEFAULT_PARAMS = {
    "vfrac_min": 0.40, "ovx_min": 0.25, "dc_max": 30.0, "ddm_max": 0.10, "dd16_max": 0.45,
    "l_rel_margin": 35.0, "blen_min": 4.0,
}
# tunable graph-cut Stage-2 defaults (fixed 3 layers)
MERGE_PARAMS = {
    "vfrac_min": 0.30, "ovx_min": 0.18, "dc_max": 38.0, "ddm_max": 0.11, "dd16_max": 0.50,
    "l_rel_margin": 28.0, "blen_min": 4.0,
}
MERGE_ROUNDS = 2
MIX_WEIGHTS = (0.25, 0.375, 0.375)
GRAPH_CUT_CFG = dict(lam=2.0, sigma=0.18, q=75, R=4, tc=32.0, tdm=0.045, td16=0.30,
               barrier_beta=1.0, barrier_mode="zone")
BARRIER_FLOOR = 0.25
WORK_MAX_SIDE = 1024
UNIT_MAX_AREA = 1.0
MONOTONIC_FIX = False
TREE_RADIUS = 0            # max gap width (work px) to bridge non-adjacent foreground units; 0=off
TREE_FG_PCT = 55.0         # foreground units: median depth >= this percentile of unit median depths
TREE_DTOL = 0.08           # max median-depth difference between bridged units
TREE_COLOR_TOL = 55.0      # max Lab mean color distance between bridged units
TREE_MAX_UNIT_FRAC = 0.10  # only bridge units smaller than this canvas fraction (leaf clusters / branches)
TREE_BG_DEPTH = 0.35       # gap pixels between two units must be mostly background-depth (< this)
TREE_BG_FRAC = 0.5         # required fraction of gap-region pixels with depth < TREE_BG_DEPTH
CLPD_TREE_VOTE = True      # whole-tree layer vote with CLPD ID_TREES=3 when sem_map is provided
CLPD_TREE_CLOSE_R = 4      # morphological closing radius at graph-cut work resolution
CLPD_TREE_MIN_AREA = 0.0005
CLPD_TREE_MAX_AREA = 0.80  # allow dominant foreground trees (previously 0.20 skipped large pine canopies)
CLPD_TREE_UNIT_FRAC = 0.5
CLPD_TREE_FRINGE_R = 6          # work-px radius around tree mask for adopting dark ink fringe
CLPD_TREE_INK_DELTA = 0.045     # luminance drop vs local bright backdrop to classify ink fringe
CLPD_TREE_ROOT_GROUND = True
CLPD_TREE_ROOT_BAND = 0.20
CLPD_TREE_GROUND_GAP = 0.015
CLPD_TREE_GROUND_MIN = 0.0001
ROOT_GROUND_IDS = (1, 2, 5, 11, 13, 14)
CLPD_TREE_FILL_HOLES = True
CLPD_TREE_HOLE_MAX = 0.005
MIN_BLOCK_AREA = 0.001
MIN_GROUP_FRAC = 0.03
EDGE_REFINE = True
EDGE_GUIDE_RADIUS = 0
EDGE_GUIDE_EPS = 0.008
EDGE_SMOOTH_SIGMA = 0.8
SPLIT_GC = True
SPLIT_GC_LAM = 0.8
SPLIT_GC_SIGMA = 0.65
SPLIT_GC_SEED_FRAC = 0.20
SPLIT_GC_SEED_W = 40.0
LOWTEX_SEM_CONSTRAINT = True
LOWTEX_SEM_GRAD_PCT = 35.0
LOWTEX_MIN_AREA = 0.002
LOWTEX_SKYCLOUD_FAR = True
LOWTEX_WATER_VOTE = True
LOWTEX_SKY_TOP_FRAC = 0.01
LOWTEX_WATER_MAX_AREA = 0.08
LOWTEX_WATER_MIN_PURITY = 0.65
CLPD_HOLE_FILL = True
CLPD_HOLE_FORCE = True
CLPD_HOLE_MAX_AREA = 0.02
CLPD_HOLE_BG_FRAC = 0.6
HOLE_BG_IDS = (0, 1, 4, 10, 11, 12)
FOREGROUND_FRINGE_R = 6
FOREGROUND_FRINGE_IDS = (3, 5, 11, 13, 14)


def adj_pairs(unit: np.ndarray):
    M = int(unit.max()) + 1
    def collect(a, b, is_v):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            return np.empty(0, np.int64), np.empty(0), np.empty(0)
        p = np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], axis=1).astype(np.int64)
        key = p[:, 0] * M + p[:, 1]
        uniq, inv = np.unique(key, return_inverse=True)
        bl = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        vl = np.bincount(inv, weights=np.full(len(inv), float(is_v)), minlength=len(uniq))
        return uniq, bl, vl
    hk, hb, hv = collect(unit[:, :-1].ravel(), unit[:, 1:].ravel(), 0.0)
    vk, vb, vv = collect(unit[:-1, :].ravel(), unit[1:, :].ravel(), 1.0)
    key = np.concatenate([hk, vk]); bl = np.concatenate([hb, vb]); vl = np.concatenate([hv, vv])
    o = np.argsort(key)
    key, bl, vl = key[o], bl[o], vl[o]
    uniq, start = np.unique(key, return_index=True)
    bls = np.add.reduceat(bl, start); vls = np.add.reduceat(vl, start)
    pairs = np.stack([uniq // M, uniq % M], axis=1).astype(np.int32)
    return pairs, bls.astype(np.float64), vls.astype(np.float64)


def make_assets(unit: np.ndarray, lab: np.ndarray, d16: np.ndarray, dm: np.ndarray) -> dict:
    M = int(unit.max())
    flat = unit.ravel()
    area = np.bincount(flat, minlength=M + 1).astype(np.float64)
    def sum_of(x):
        return np.bincount(flat, weights=x.ravel(), minlength=M + 1).astype(np.float64)
    col = np.stack([sum_of(lab[..., c]) for c in range(3)], axis=1) / np.maximum(area, 1)[:, None]
    sd16, sdm = sum_of(d16), sum_of(dm)
    h, w = unit.shape
    ys, xs = np.mgrid[0:h, 0:w]
    big = 1 << 20
    x0 = np.full(M + 1, big, np.int64); x1 = np.full(M + 1, -1, np.int64)
    y0 = np.full(M + 1, big, np.int64); y1 = np.full(M + 1, -1, np.int64)
    m = unit > 0
    np.minimum.at(x0, unit[m], xs[m]); np.maximum.at(x1, unit[m], xs[m])
    np.minimum.at(y0, unit[m], ys[m]); np.maximum.at(y1, unit[m], ys[m])
    pairs, blen, vlen = adj_pairs(unit)
    return {"unit": unit, "area": area, "col_sum": col * area[:, None], "sd16": sd16, "sdm": sdm,
            "col": col, "x0": x0.astype(np.float64), "x1": x1.astype(np.float64) + 1,
            "y0": y0.astype(np.float64), "y1": y1.astype(np.float64) + 1,
            "pairs": pairs, "blen": blen, "vlen": vlen, "total": area[1:].sum()}


def add_paper_gate(A: dict, bgr: np.ndarray, unit: np.ndarray) -> dict:
    small = cv2.resize(bgr, (unit.shape[1], unit.shape[0]), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    thr = float(np.percentile(L, 80))
    paper = np.median(lab[L >= thr].reshape(-1, 3), axis=0)
    A["dpaper"] = np.linalg.norm(A["col"] - paper, axis=1)
    A["paper_lab"] = paper
    return A


def merge_units(A: dict, params: dict | None = None):
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    unit = A["unit"]
    n = len(A["area"])
    area = np.maximum(A["area"], 1)
    col = A["col"]; d16 = A["sd16"] / area; dm = A["sdm"] / area
    x0, x1 = A["x0"], A["x1"]
    lmax = float(A["paper_lab"][0]) - float(p["l_rel_margin"])
    uf = UnionFind(n)
    for (a, b), bl, vl in zip(A["pairs"], A["blen"], A["vlen"]):
        a, b = int(a), int(b)
        if bl < p["blen_min"] or vl / max(bl, 1.0) < p["vfrac_min"]:
            continue
        ox = max(0.0, min(x1[a], x1[b]) - max(x0[a], x0[b]))
        if ox / max(1.0, min(x1[a] - x0[a], x1[b] - x0[b])) < p["ovx_min"]:
            continue
        if float(np.linalg.norm(col[a] - col[b])) > p["dc_max"]:
            continue
        if abs(dm[a] - dm[b]) > p["ddm_max"] or abs(d16[a] - d16[b]) > p["dd16_max"]:
            continue
        if max(col[a, 0], col[b, 0]) > lmax:
            continue
        uf.union(a, b)
    roots = np.array([uf.find(i) for i in range(n)])
    _, inv = np.unique(roots, return_inverse=True)
    out = inv.astype(np.int32)[unit]
    n_units = int(len(np.unique(out)) - (1 if (out == 0).any() else 0))
    return out, n_units


def merge_units_iter(unit: np.ndarray, bgr: np.ndarray, d16: np.ndarray, dm: np.ndarray,
                     params: dict | None = None, rounds: int = 2):
    cur = unit.astype(np.int32).copy()
    n_units = int(len(np.unique(cur[cur > 0])))
    for _ in range(max(1, int(rounds))):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        A = add_paper_gate(make_assets(cur, lab, d16, dm), bgr, cur)
        nxt, n_next = merge_units(A, params)
        cur = nxt
        if n_next >= n_units:
            n_units = n_next
            break
        n_units = n_next
    return cur, n_units


# ---------- 1D clustering & features ----------


def optimal_1d_clusters(values: np.ndarray, weights: np.ndarray, k: int = 3) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = len(x)
    k = max(1, min(int(k), n))
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.concatenate([[0.0], np.cumsum(ws)])
    cx = np.concatenate([[0.0], np.cumsum(ws * xs)])
    cx2 = np.concatenate([[0.0], np.cumsum(ws * xs * xs)])
    def cost(i, j):
        sw = cw[j] - cw[i]
        if sw <= 1e-12:
            return 0.0
        sx = cx[j] - cx[i]
        return float(cx2[j] - cx2[i] - sx * sx / sw)
    inf = float("inf")
    dp = np.full((k + 1, n + 1), inf); back = np.zeros((k + 1, n + 1), dtype=np.int32)
    dp[0][0] = 0.0
    for t in range(1, k + 1):
        for j in range(t, n + 1):
            best, arg = inf, t - 1
            for i in range(t - 1, j):
                v = dp[t - 1][i] + cost(i, j)
                if v < best:
                    best, arg = v, i
            dp[t][j] = best; back[t][j] = arg
    assign = np.zeros(n, dtype=np.int32)
    j = n
    for t in range(k, 0, -1):
        i = int(back[t][j])
        assign[order[i:j]] = t - 1
        j = i
    return assign


def contact_y_map(unit: np.ndarray, q: float = 0.98) -> np.ndarray:
    h, w = unit.shape
    M = int(unit.max())
    flat = unit.ravel().astype(np.int64)
    total = np.bincount(flat, minlength=M + 1).astype(np.float64)
    ys = np.broadcast_to(np.arange(h, dtype=np.int64)[:, None], (h, w)).ravel()
    hist = np.bincount(flat * h + ys, minlength=(M + 1) * h).reshape(M + 1, h).astype(np.float64)
    cum = np.cumsum(hist, axis=1)
    con_row = np.argmax(cum >= q * total[:, None], axis=1)
    lut = con_row.astype(np.float32) / max(h - 1, 1)
    lut[0] = 0.0
    return lut[unit]


def rank01(vals_map: np.ndarray, unit: np.ndarray) -> np.ndarray:
    M = int(unit.max())
    uids = [u for u in range(1, M + 1) if (unit == u).any()]
    med = np.array([float(np.median(vals_map[unit == u])) for u in uids])
    o = np.argsort(med)
    r = np.empty(len(uids), np.float32)
    r[o] = np.linspace(0.0, 1.0, len(uids)) if len(uids) > 1 else 0.5
    lut = np.zeros(M + 1, np.float32)
    for u, v in zip(uids, r):
        lut[u] = v
    return lut[unit]


def _boundary_grad(unit, grad, Mx):
    def collect(a, b, vals):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            return np.empty(0, np.int64), np.empty(0, np.float32)
        p = np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], axis=1).astype(np.int64)
        key = p[:, 0] * (Mx + 1) + p[:, 1]
        return key, vals[m]
    kh, vh = collect(unit[:, :-1], unit[:, 1:], grad[:, :-1])
    kv, vv = collect(unit[:-1, :], unit[1:, :], grad[:-1, :])
    return np.concatenate([kh, kv]), np.concatenate([vh, vv])


def unit_features(unit, d):
    unit = unit.astype(np.int32)
    A = make_assets(unit, d["lab_s"], d["d16_s"], d["dm_s"])
    A = add_paper_gate(A, d["bgr_s"], unit)
    Mx = int(unit.max())
    area = np.maximum(A["area"], 1.0)
    A["dm"] = A["sdm"] / area; A["d16"] = A["sd16"] / area
    flat = unit.ravel()
    A["gmean"] = np.bincount(flat, weights=d["grad"].ravel(), minlength=Mx + 1) / area
    gsc = d["grad_scale"]; pairs = A["pairs"]; P = Mx + 1
    key, vals = _boundary_grad(unit, d["grad"], Mx)
    pkey = pairs[:, 0].astype(np.int64) * P + pairs[:, 1]
    gsum_pair = np.zeros(len(pairs))
    if len(key):
        o = np.argsort(key)
        keys, vs = key[o], vals[o]
        uniq, start = np.unique(keys, return_index=True)
        csum = np.add.reduceat(vs, start)
        ucount = np.diff(np.append(start, len(vs)))
        gmean_by_key = csum / np.maximum(ucount, 1)
        pos = np.searchsorted(uniq, pkey)
        hit = (pos < len(uniq)) & (uniq[np.minimum(pos, len(uniq) - 1)] == pkey)
        gsum_pair[hit] = gmean_by_key[pos[hit]]
    A["g_edge"] = gsum_pair / gsc
    g_internal = 0.5 * (A["gmean"][pairs[:, 0]] + A["gmean"][pairs[:, 1]]) / gsc
    A["g_rel"] = A["g_edge"] / np.maximum(g_internal, 0.05)
    return A


def pair_table(A: dict):
    pairs = A["pairs"]
    a, b = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
    col, dm, d16 = A["col"], A["dm"], A["d16"]
    vfrac = A["vlen"] / np.maximum(A["blen"], 1.0)
    x0, x1 = A["x0"], A["x1"]
    ox = np.maximum(0.0, np.minimum(x1[a], x1[b]) - np.maximum(x0[a], x0[b]))
    oxr = ox / np.maximum(1.0, np.minimum(x1[a] - x0[a], x1[b] - x0[b]))
    return {"a": a, "b": b, "bl": A["blen"], "vfrac": vfrac, "ox": oxr,
            "dc": np.linalg.norm(col[a] - col[b], axis=1),
            "ddm": np.abs(dm[a] - dm[b]), "dd16": np.abs(d16[a] - d16[b])}


# ---------- graph-cut graph cut ----------


class Dinic:
    def __init__(self, n):
        self.n = n; self.g = [[] for _ in range(n)]
    def add_edge(self, u, v, cap):
        self.g[u].append([v, cap, len(self.g[v])]); self.g[v].append([u, 0.0, len(self.g[u]) - 1])
    def add_undirected(self, u, v, cap):
        self.add_edge(u, v, cap); self.add_edge(v, u, cap)
    def max_flow(self, s, t):
        flow = 0.0; n, g = self.n, self.g
        while True:
            level = [-1] * n; level[s] = 0; q = deque([s])
            while q:
                u = q.popleft()
                for v, cap, rev in g[u]:
                    if cap > 1e-12 and level[v] < 0:
                        level[v] = level[u] + 1; q.append(v)
            if level[t] < 0:
                break
            it = [0] * n
            def dfs(u, f):
                if u == t:
                    return f
                while it[u] < len(g[u]):
                    e = g[u][it[u]]; v, cap, rev = e
                    if cap > 1e-12 and level[v] == level[u] + 1:
                        ret = dfs(v, min(f, cap))
                        if ret > 1e-12:
                            e[1] -= ret; g[v][rev][1] += ret; return ret
                    it[u] += 1
                return 0.0
            while True:
                f = dfs(s, 1e18)
                if f <= 1e-12:
                    break
                flow += f
        return flow
    def min_cut_side(self, s):
        seen = [False] * self.n; seen[s] = True; q = deque([s])
        while q:
            u = q.popleft()
            for v, cap, rev in self.g[u]:
                if cap > 1e-12 and not seen[v]:
                    seen[v] = True; q.append(v)
        return seen


def alpha_expand(D, edges, init, labels=(0, 1, 2), max_iter=6):
    N = len(D); f = np.array(init, dtype=np.int32).copy()
    for _ in range(max_iter):
        changed = False
        for alpha in labels:
            free = [i for i in range(N) if f[i] != alpha]
            if not free:
                continue
            idx = {v: k for k, v in enumerate(free)}
            K = len(free); S, T = K, K + 1; din = Dinic(K + 2)
            unary0 = np.zeros(K); unary1 = np.zeros(K)
            for k, i in enumerate(free):
                unary0[k] = D[i, f[i]]; unary1[k] = D[i, alpha]
            for (i, j, w) in edges:
                if w <= 1e-12:
                    continue
                fi, fj = int(f[i]), int(f[j])
                if fi == alpha and fj == alpha:
                    continue
                if fi == alpha:
                    if j in idx:
                        unary1[idx[j]] -= w
                elif fj == alpha:
                    if i in idx:
                        unary1[idx[i]] -= w
                elif fi == fj:
                    a, b = idx[i], idx[j]; din.add_undirected(a, b, w)
                else:
                    a, b = idx[i], idx[j]
                    unary1[a] -= w * 0.5; unary1[b] -= w * 0.5
                    din.add_undirected(a, b, w * 0.5)
            off = min(unary0.min(), unary1.min())
            u0, u1 = unary0 - off, unary1 - off
            for k in range(K):
                if u1[k] > 0:
                    din.add_edge(S, k, float(u1[k]))
                if u0[k] > 0:
                    din.add_edge(k, T, float(u0[k]))
            din.max_flow(S, T)
            side = din.min_cut_side(S)
            newf = f.copy()
            for k, i in enumerate(free):
                if not side[k]:
                    newf[i] = alpha
            if not np.array_equal(newf, f):
                changed = True; f = newf
        if not changed:
            break
    return f


def boundary_expanded_frac(unit, paint_expanded, pairs, Mx):
    P = Mx + 1
    def collect(a, b, mask):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            return np.empty(0, np.int64), np.empty(0, np.float32)
        p = np.stack([np.minimum(a[m], b[m]), np.maximum(a[m], b[m])], axis=1).astype(np.int64)
        key = p[:, 0] * P + p[:, 1]
        return key, mask[m].astype(np.float32)
    kh, vh = collect(unit[:, :-1], unit[:, 1:], paint_expanded[:, :-1])
    kv, vv = collect(unit[:-1, :], unit[1:, :], paint_expanded[:-1, :])
    key = np.concatenate([kh, kv]); vals = np.concatenate([vh, vv])
    pkey = pairs[:, 0].astype(np.int64) * P + pairs[:, 1]
    out = np.zeros(len(pairs))
    if len(key):
        o = np.argsort(key); keys = key[o]; vs = vals[o]
        uniq, start = np.unique(keys, return_index=True)
        sums = np.add.reduceat(vs, start); cnts = np.diff(np.append(start, len(vs)))
        frac = sums / np.maximum(cnts, 1)
        pos = np.searchsorted(uniq, pkey)
        hit = (pos < len(uniq)) & (uniq[np.minimum(pos, len(uniq) - 1)] == pkey)
        out[hit] = frac[pos[hit]]
    return out


def mix_units(unit, d, weights=None):
    d16, dm = d["d16_s"], d["dm_s"]
    w_cy, w_dm, w_d16 = MIX_WEIGHTS if weights is None else weights
    cy = contact_y_map(unit)
    mix = w_cy * rank01(cy, unit) + w_dm * rank01(dm, unit) + w_d16 * rank01(d16, unit)
    Mx = int(unit.max())
    uids = [u for u in range(1, Mx + 1) if (unit == u).any()]
    xs = np.array([float(np.median(mix[unit == u])) for u in uids])
    ws = np.array([float((unit == u).sum()) for u in uids], dtype=np.float64)
    ws /= ws.sum()
    assign = optimal_1d_clusters(xs, ws, k=3)
    return mix, uids, xs, ws, assign


def gc_group(unit_m, d, lam=2.0, sigma=0.18, q=75, R=4, tc=40.0, tdm=0.06, td16=0.40,
             barrier_mode="zone", barrier_beta=1.0, mix_weights=None, barrier_floor=None):
    A = unit_features(unit_m, d)
    T = pair_table(A)
    mix, uids, xs, ws, assign = mix_units(unit_m, d, mix_weights)
    amap = np.full(int(unit_m.max()) + 1, -1, np.int32)
    for u, a in zip(uids, assign):
        amap[u] = int(a)
    centers = np.zeros(3)
    for l in range(3):
        mm = assign == l
        centers[l] = float((xs[mm] * ws[mm]).sum() / ws[mm].sum()) if mm.any() else float(np.mean(xs))
    N = len(uids); idx = {u: k for k, u in enumerate(uids)}
    D = np.zeros((N, 3))
    x_all = np.array([float(np.median(mix[unit_m == u])) for u in uids])
    for k in range(N):
        for l in range(3):
            D[k, l] = ((x_all[k] - centers[l]) / sigma) ** 2
    grad = d["grad"]
    paint = grad >= np.percentile(grad, q)
    expanded = cv2.distanceTransform((~paint).astype(np.uint8), cv2.DIST_L2, 5) <= float(R) if R > 0 else paint
    bfrac = boundary_expanded_frac(unit_m, expanded, A["pairs"], int(unit_m.max()))
    aff = np.exp(-(T["dc"] / tc) ** 2) * np.exp(-(T["ddm"] / tdm) ** 2) * np.exp(-(T["dd16"] / td16) ** 2)
    if barrier_mode == "zone":
        b = np.clip(bfrac, 0.0, 1.0)
        bf = BARRIER_FLOOR if barrier_floor is None else float(barrier_floor)
        if bf > 0:
            b = bf + (1.0 - bf) * b
        aff *= b ** barrier_beta
    elif barrier_mode == "frac":
        aff *= np.clip(1.0 - bfrac, 0.0, 1.0) ** barrier_beta
    edges = []
    for i in range(len(A["pairs"])):
        a, b = int(A["pairs"][i, 0]), int(A["pairs"][i, 1])
        if a in idx and b in idx:
            w = lam * aff[i]
            if w > 1e-9:
                edges.append((idx[a], idx[b], float(w)))
    init = np.array([int(amap[u]) for u in uids], np.int32)
    f = alpha_expand(D, edges, init) if edges else init
    amap2 = np.full(int(unit_m.max()) + 1, -1, np.int32)
    for u, a in zip(uids, f):
        amap2[u] = int(a)
    amap2[0] = -1
    return amap2[unit_m], amap2[unit_m]  # g, g_base placeholder




def monotonic_unit_labels(unit_group: np.ndarray, unit_depth: np.ndarray, unit_area: np.ndarray, K: int = 3) -> np.ndarray:
    """Project unit labels onto monotone non-decreasing depth order (weighted 2-threshold DP)."""
    if K != 3:
        return unit_group
    us = [u for u in range(1, len(unit_depth)) if unit_area[u] > 0]
    if not us:
        return unit_group
    us_sorted = sorted(us, key=lambda u: float(unit_depth[u]))
    g = np.array([int(unit_group[u]) for u in us_sorted], np.int32)
    w = np.array([float(unit_area[u]) for u in us_sorted], np.float64)
    N = len(us_sorted)
    C = np.zeros((3, N + 1), np.float64)
    for l in range(3):
        C[l, 1:] = np.cumsum(w * (g != l))
    best_cost, best_i, best_j = float("inf"), 0, N
    for i in range(N + 1):
        js = np.arange(i, N + 1)
        tot = C[0, i] + (C[1, js] - C[1, i]) + (C[2, N] - C[2, js])
        k = int(np.argmin(tot))
        if float(tot[k]) < best_cost - 1e-9:
            best_cost, best_i, best_j = float(tot[k]), i, int(js[k])
    out = unit_group.copy()
    for pos, u in enumerate(us_sorted):
        out[u] = 0 if pos < best_i else (1 if pos < best_j else 2)
    return out




def apply_tree_containers(um: np.ndarray, bgr_s: np.ndarray, d_s: np.ndarray, radius: int = 0,
                          fg_pct: float = 55.0, d_tol: float = 0.06, color_tol: float = 55.0,
                          max_unit_frac: float = 0.08):
    """Whole-tree container grouping: close small foreground units, union compatible units inside a container.
    Only unit grouping changes; background gap pixels keep their own labels/depth."""
    M = int(um.max())
    if radius <= 0 or M < 2:
        return um, int(len(np.unique(um[um > 0]))), {"radius": 0, "containers": 0, "merged_units": 0}
    h, w = um.shape
    flat = um.ravel().astype(np.int64)
    area = np.bincount(flat, minlength=M + 1).astype(np.float64)
    uids = [u for u in range(1, M + 1) if area[u] > 0]
    order = np.argsort(flat, kind="stable")
    fu = flat[order]; fd = d_s.ravel()[order]
    fl = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)[order]
    st = np.searchsorted(fu, np.arange(1, M + 1), side="left")
    en = np.searchsorted(fu, np.arange(1, M + 1), side="right")
    med = np.zeros(M + 1, np.float32); lab_mean = np.zeros((M + 1, 3), np.float32)
    for u in uids:
        s0, s1 = int(st[u - 1]), int(en[u - 1])
        if s1 > s0:
            med[u] = float(np.median(fd[s0:s1]))
            lab_mean[u] = fl[s0:s1].mean(axis=0)
    thr = float(np.percentile(med[uids], fg_pct))
    cand = [u for u in uids if med[u] >= thr and area[u] / float(h * w) <= max_unit_frac]
    if len(cand) < 2:
        return um, len(uids), {"radius": int(radius), "containers": 0, "merged_units": 0, "fg_units": len(cand)}
    cand_set = set(cand)
    fg = np.isin(um, cand).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius) + 1, 2 * int(radius) + 1))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    ncc, cc, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    uf = UnionFind(M + 1)
    containers = 0; merged = 0
    for cid in range(1, ncc):
        x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
        bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = cc[y0:y0 + bh, x0:x0 + bw] == cid
        us = [int(u) for u in np.unique(um[y0:y0 + bh, x0:x0 + bw][sub]) if int(u) in cand_set]
        if len(us) < 2:
            continue
        wts = np.array([area[u] for u in us], np.float64); wts /= max(wts.sum(), 1.0)
        comp_med = float(np.sum(wts * np.array([med[u] for u in us])))
        comp_col = np.sum(wts[:, None] * np.array([lab_mean[u] for u in us]), axis=0)
        keep = [u for u in us if abs(float(med[u]) - comp_med) <= float(d_tol)
                and float(np.linalg.norm(lab_mean[u] - comp_col)) <= float(color_tol)]
        if len(keep) < 2:
            continue
        root = keep[0]
        for u in keep[1:]:
            uf.union(root, u)
        containers += 1; merged += len(keep) - 1
    roots = np.array([uf.find(u) for u in range(M + 1)], dtype=np.int32)
    uniq = np.unique(roots[1:])
    lut = np.zeros(M + 1, np.int32)
    for idx, r in enumerate(uniq, start=1):
        lut[roots == r] = idx
    lut[0] = 0
    um2 = lut[um].astype(np.int32)
    return um2, int(len(uniq)), {"radius": int(radius), "containers": int(containers), "merged_units": int(merged), "fg_units": int(len(cand))}




def _root_ground_strip(sem, out, y0, y1, x0, x1, min_px):
    if y1 <= y0 or x1 <= x0:
        return None
    gm = np.isin(sem[y0:y1, x0:x1], ROOT_GROUND_IDS)
    cnt = int(gm.sum())
    if cnt < min_px:
        return None
    vals = out[y0:y1, x0:x1][gm]
    v, c = np.unique(vals, return_counts=True)
    target = int(v[np.argmax(c)])
    return target, float(c.max() / max(cnt, 1)), (x0, x1, y0, y1, gm), cnt


def _tree_ink_dark_mask(bgr: np.ndarray, fringe_r: int = 6, ink_delta: float = 0.045) -> np.ndarray | None:
    """Dark ink strokes (needles/twigs) contrasted against the local bright paper/sky envelope."""
    if fringe_r <= 0:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(fringe_r) + 1, 2 * int(fringe_r) + 1))
    local_bg = cv2.GaussianBlur(cv2.dilate(gray, kf), (0, 0), max(1.5, fringe_r * 0.5))
    return (local_bg - gray) > float(ink_delta)


def apply_clpd_tree_vote(labels: np.ndarray, sem: np.ndarray, depth: np.ndarray, um: np.ndarray | None = None,
                         mode: str = "majority", close_r: int = 4, min_area: float = 0.0005,
                         max_area: float = 0.80, unit_frac: float = 0.5,
                         root_ground: bool | None = None, root_band: float | None = None,
                         ground_gap: float | None = None, ground_min: float | None = None,
                         bgr: np.ndarray | None = None, fringe_r: int | None = None,
                         ink_delta: float | None = None):
    """Whole-tree layer vote using CLPD ID_TREES=3 components (closing connects leaf gaps).
    Tree pixels, attached units, nearby dark ink needle fringe, and the ground strip directly
    beneath the root are moved to the same layer."""
    rg = CLPD_TREE_ROOT_GROUND if root_ground is None else bool(root_ground)
    rb = CLPD_TREE_ROOT_BAND if root_band is None else float(root_band)
    gg = CLPD_TREE_GROUND_GAP if ground_gap is None else float(ground_gap)
    gm_frac = CLPD_TREE_GROUND_MIN if ground_min is None else float(ground_min)
    fr = CLPD_TREE_FRINGE_R if fringe_r is None else int(fringe_r)
    idelta = CLPD_TREE_INK_DELTA if ink_delta is None else float(ink_delta)
    h, w = labels.shape
    N = h * w
    raw_tree = (sem == 3)
    if not raw_tree.any():
        return labels.copy(), {"comps": 0, "changed_px": 0, "tiny": 0, "big": 0,
                               "root_anchored": 0, "root_shifted": 0, "ground_px": 0,
                               "tree_holes_filled": 0, "tree_hole_px": 0, "fringe_px": 0}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(close_r) + 1, 2 * int(close_r) + 1))
    closed = cv2.morphologyEx(raw_tree.astype(np.uint8), cv2.MORPH_CLOSE, k) if close_r > 0 else raw_tree.astype(np.uint8)
    ncc, cc, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    centers = {}
    for l in range(3):
        m = labels == l
        centers[l] = float(np.median(depth[m])) if m.any() else 0.5
    out = labels.copy()
    comps = tiny = big = changed_px = 0
    root_anchored = root_shifted = ground_px = 0
    tree_holes_filled = tree_hole_px = fringe_px = 0
    min_ground_px = max(16, int(round(gm_frac * N)))
    dark_mask = _tree_ink_dark_mask(bgr, fr, idelta) if (bgr is not None and fr > 0) else None
    for cid in range(1, ncc):
        x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
        bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = cc[y0:y0 + bh, x0:x0 + bw] == cid
        tm = sub & raw_tree[y0:y0 + bh, x0:x0 + bw]
        area = int(tm.sum())
        if area < min_area * N:
            tiny += 1; continue
        if area > max_area * N:
            big += 1; continue
        lab_sub = out[y0:y0 + bh, x0:x0 + bw]
        vals = lab_sub[tm]
        if mode == "depth":
            med = float(np.median(depth[y0:y0 + bh, x0:x0 + bw][tm]))
            target = min(centers, key=lambda l: abs(centers[l] - med))
        elif mode == "contact":
            ys = np.nonzero(tm)[0]
            y_cut = int(ys.max() - max(2, int(round(0.25 * bh))))
            bm = tm.copy(); bm[:y_cut] = False
            if not bm.any():
                bm = tm
            vals2 = lab_sub[bm]
            v, c = np.unique(vals2, return_counts=True)
            target = int(v[np.argmax(c)])
            med = float(np.median(depth[y0:y0 + bh, x0:x0 + bw][tm]))
            if abs(centers[target] - med) > 0.25:
                target = min(centers, key=lambda l: abs(centers[l] - med))
        else:
            v, c = np.unique(vals, return_counts=True)
            target = int(v[np.argmax(c)])
        tree_target = target
        ground_patch = None
        if rg:
            ys, xs = np.nonzero(tm)
            bottom = int(ys.max())
            root_h = max(3, int(round(bh * rb)))
            rm = tm & (np.arange(bh)[:, None] >= bh - root_h)
            rxs = np.nonzero(rm)[1]
            side_r = max(2, int(round(0.01 * min(h, w))))
            ga = max(0, x0 + int(rxs.min()) - side_r) if rxs.size else max(0, x0 - side_r)
            gb = min(w, x0 + int(rxs.max()) + side_r + 1) if rxs.size else min(w, x0 + bw + side_r)
            gy0 = max(0, y0 + bh - root_h)
            gy1 = min(h, y0 + bottom + 1 + max(3, int(round(h * gg))))
            found = None
            if gy1 > gy0 and gb > ga:
                gm = np.isin(sem[gy0:gy1, ga:gb], ROOT_GROUND_IDS)
                cnt = int(gm.sum())
                if cnt >= min_ground_px:
                    vals_g = out[gy0:gy1, ga:gb][gm]
                    vg, cg = np.unique(vals_g, return_counts=True)
                    tgt_g = int(vg[np.argmax(cg)])
                    found = (tgt_g, float(cg.max() / max(cnt, 1)), (ga, gb, gy0, gy1, gm), cnt)
            if found is None:
                gstart = y0 + bottom + 1
                gend = min(h, gstart + max(3, int(round(h * gg))))
                found = _root_ground_strip(sem, out, gstart, gend, ga, gb, min_ground_px)
            if found is None:
                gstart = y0 + bottom + 1
                gend = min(h, gstart + max(3, int(round(h * gg))))
                found = _root_ground_strip(sem, out, gstart, gend, x0, min(w, x0 + bw), min_ground_px)
            if found is not None:
                target = int(found[0])
                ground_patch = found[2]
                root_anchored += 1
                if target != tree_target:
                    root_shifted += 1
        tree_hole = None
        if CLPD_TREE_FILL_HOLES:
            inv = (~tm).astype(np.uint8)
            nh, ch, sth, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            if nh > 1:
                outside = set(np.unique(np.concatenate([ch[0, :], ch[-1, :], ch[:, 0], ch[:, -1]])).tolist())
                hole_acc = np.zeros_like(tm, dtype=bool)
                for hid in range(1, nh):
                    if hid in outside:
                        continue
                    area_h = int(sth[hid, cv2.CC_STAT_AREA])
                    if area_h <= max(4, int(round(CLPD_TREE_HOLE_MAX * N))):
                        hole_acc |= ch == hid
                if hole_acc.any():
                    tree_hole = hole_acc
                    tree_holes_filled += 1
                    tree_hole_px += int(hole_acc.sum())
        region = tm.copy()
        if tree_hole is not None:
            region |= tree_hole
        if um is not None:
            us = np.unique(um[y0:y0 + bh, x0:x0 + bw][tm])
            for u in us:
                if u <= 0:
                    continue
                mu = um == u
                if float((mu & raw_tree).sum()) / max(int(mu.sum()), 1) >= float(unit_frac):
                    region |= mu[y0:y0 + bh, x0:x0 + bw]
        cur = out[y0:y0 + bh, x0:x0 + bw]
        changed_px += int((cur[region] != target).sum())
        cur[region] = target
        if ground_patch is not None:
            gx0, gx1, gy0, gy1, gmask = ground_patch
            gsub = out[gy0:gy1, gx0:gx1]
            changed_px += int((gsub[gmask] != target).sum())
            gsub[gmask] = target
            ground_px += int(gmask.sum())
        if dark_mask is not None:
            ex0, ey0 = max(0, x0 - fr), max(0, y0 - fr)
            ex1, ey1 = min(w, x0 + bw + fr), min(h, y0 + bh + fr)
            seed = cc[ey0:ey1, ex0:ex1] == cid
            dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)
            cand = (dist <= float(fr)) & dark_mask[ey0:ey1, ex0:ex1] & (~seed)
            if cand.any():
                # Architectural outlines near trees keep their own semantic lock.
                cand &= ~np.isin(sem[ey0:ey1, ex0:ex1], (5, 8, 9, 11))
                if cand.any():
                    osub = out[ey0:ey1, ex0:ex1]
                    changed_px += int((osub[cand] != target).sum())
                    osub[cand] = target
                    fringe_px += int(cand.sum())
        comps += 1
    return out.astype(np.int32), {"comps": int(comps), "changed_px": int(changed_px), "tiny": int(tiny), "big": int(big),
                                  "root_anchored": int(root_anchored), "root_shifted": int(root_shifted),
                                  "ground_px": int(ground_px), "tree_holes_filled": int(tree_holes_filled),
                                  "tree_hole_px": int(tree_hole_px), "fringe_px": int(fringe_px)}


def absorb_small_components(labels: np.ndarray, min_area: float = 0.001, depth: np.ndarray | None = None,
                            max_rounds: int = 8):
    """Merge connected layer blocks smaller than min_area*canvas into the adjacent layer with longest shared border."""
    out = labels.astype(np.int32).copy()
    h, w = out.shape
    N = h * w
    thr = float(min_area) * N
    merged = 0
    absorbed_px = 0
    if thr <= 1.0:
        return out, {"min_area": float(min_area), "min_px": int(round(thr)), "merged": 0, "absorbed_px": 0}
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(max_rounds):
        any_merged = False
        K = int(out.max()) + 1
        for k in range(K):
            n, cc, st, _ = cv2.connectedComponentsWithStats((out == k).astype(np.uint8), connectivity=8)
            if n <= 1:
                continue
            centers = {}
            if depth is not None:
                for l in range(K):
                    m = out == l
                    centers[l] = float(np.median(depth[m])) if m.any() else 0.5
            order = np.argsort(st[1:, cv2.CC_STAT_AREA]) + 1
            for cid in order:
                area = int(st[cid, cv2.CC_STAT_AREA])
                if area >= thr:
                    break
                comp = cc == cid
                dil = cv2.dilate(comp.astype(np.uint8), k3) > 0
                neigh = out[dil & ~comp]
                neigh = neigh[neigh != k]
                if neigh.size == 0:
                    continue
                v, c = np.unique(neigh, return_counts=True)
                best = v[c == c.max()]
                if best.size > 1 and depth is not None:
                    comp_md = float(np.median(depth[comp]))
                    target = int(min(best, key=lambda l: abs(centers.get(int(l), 0.5) - comp_md)))
                else:
                    target = int(best[0])
                out[comp] = target
                merged += 1
                absorbed_px += area
                any_merged = True
        if not any_merged:
            break
    return out.astype(np.int32), {"min_area": float(min_area), "min_px": int(round(thr)),
                                  "merged": int(merged), "absorbed_px": int(absorbed_px)}


def graph_split_units(us, unit_depth, unit_area, A, T, lam=0.8, tc=18.0, tdm=0.03, td16=0.30, sigma=0.65, grel_scale=1.0):
    """Two-way edge-aware graph cut splitting a degenerate merged group; avoids straight depth-quantile cuts."""
    N = len(us)
    idx = {int(u): k for k, u in enumerate(us)}
    vals = np.array([unit_depth[u] for u in us], float)
    wts = np.array([unit_area[u] for u in us], float)
    o = np.argsort(vals, kind="stable")
    cw = np.cumsum(wts[o]); total = float(cw[-1]) if cw.size else 0.0
    rank = np.zeros(N, float)
    if total > 1e-9:
        for pos, oi in enumerate(o):
            rank[oi] = (cw[pos] - 0.5 * wts[o[pos]]) / total
    else:
        rank = np.linspace(0.0, 1.0, N) if N > 1 else np.zeros(N)
    D = np.zeros((N, 2), float)
    D[:, 0] = ((rank - 0.25) / sigma) ** 2
    D[:, 1] = ((rank - 0.75) / sigma) ** 2
    if SPLIT_GC_SEED_W > 0:
        lo_m = rank <= SPLIT_GC_SEED_FRAC
        hi_m = rank >= 1.0 - SPLIT_GC_SEED_FRAC
        D[lo_m, 1] += SPLIT_GC_SEED_W
        D[hi_m, 0] += SPLIT_GC_SEED_W
    grel = A.get("g_rel")
    edges = []
    for i in range(len(A["pairs"])):
        a, b = int(A["pairs"][i, 0]), int(A["pairs"][i, 1])
        if a in idx and b in idx:
            aff = np.exp(-(T["dc"][i] / tc) ** 2) * np.exp(-(T["ddm"][i] / tdm) ** 2) * np.exp(-(T["dd16"][i] / td16) ** 2)
            if grel is not None:
                aff *= np.exp(-(float(grel[i]) / grel_scale) ** 2)
            w = float(lam * aff)
            if w > 1e-9:
                edges.append((idx[a], idx[b], w))
    init = (rank > 0.5).astype(np.int32)
    f = alpha_expand(D, edges, init, labels=(0, 1), max_iter=4) if edges else init
    areas = np.array([float(wts[f == l].sum()) for l in (0, 1)])
    fallback = False
    if areas.min() < 0.05 * max(areas.sum(), 1.0):
        # balanced fallback: weighted depth quantile split
        f = np.zeros(N, np.int32)
        cut = int(np.searchsorted(cw, 0.5 * total, side="left"))
        cut = min(max(cut, 1), N - 1) if N > 1 else 0
        fz = np.zeros(N, np.int32); fz[cut:] = 1; f[o] = fz
        fallback = True
    m0 = float(np.average(vals[f == 0], weights=wts[f == 0])) if (f == 0).any() else 0.0
    m1 = float(np.average(vals[f == 1], weights=wts[f == 1])) if (f == 1).any() else 0.0
    if m0 > m1:
        f = 1 - f
    return f.astype(np.int32), {"edges": int(len(edges)), "fallback": bool(fallback),
                                "fracs": [round(float(wts[f == l].sum() / max(total, 1e-9)), 3) for l in (0, 1)]}


def apply_lowtex_semantic_constraint(labels: np.ndarray, sem: np.ndarray | None, grad: np.ndarray,
                                     grad_pct: float = 35.0, min_area: float = 0.002,
                                     skycloud_far: bool = True, water_vote: bool = True,
                                     sky_top_frac: float = 0.01,
                                     water_max_area: float = 0.08, water_min_purity: float = 0.65):
    """Gated low-texture semantic/region-continuity constraints:
    - only mid-layer (from=1) top-connected sky/cloud components -> far 0;
    - only coherent water components with area <= water_max_area and purity >= water_min_purity -> majority layer."""
    if sem is None:
        return labels.copy(), {"skycloud": [], "water": [], "changed_px": 0}
    out = labels.astype(np.int32).copy()
    h, w = out.shape
    N = h * w
    thr = float(np.percentile(grad, grad_pct))
    low = grad <= thr
    strel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    log_sky = []; log_water = []
    changed = 0
    if skycloud_far:
        sm = np.isin(sem, (4, 10)) & low
        closed = cv2.morphologyEx(sm.astype(np.uint8), cv2.MORPH_CLOSE, strel)
        n, cc, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        in_h, in_w = h, w
        for cid in range(1, n):
            core = (cc == cid) & sm
            area = int(core.sum())
            frac = area / N
            if area < min_area * N:
                continue
            vals, cnt = np.unique(out[core], return_counts=True)
            old = int(vals[np.argmax(cnt)])
            if old == 0 or old == 2:
                continue
            ys, xs = np.nonzero(core)
            touch_top = int(ys.min()) <= max(1, int(round(in_h * sky_top_frac)))
            if not touch_top:
                continue
            changed += int((out[core] != 0).sum())
            out[core] = 0
            log_sky.append({"area_frac": round(float(frac), 4), "from": old, "to": 0, "top": bool(touch_top)})
    if water_vote:
        sm = (sem == 1) & low
        closed = cv2.morphologyEx(sm.astype(np.uint8), cv2.MORPH_CLOSE, strel)
        n, cc, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for cid in range(1, n):
            core = (cc == cid) & sm
            area = int(core.sum())
            frac = area / N
            if area < min_area * N or frac > water_max_area:
                continue
            vals, cnt = np.unique(out[core], return_counts=True)
            target = int(vals[np.argmax(cnt)])
            purity = float(cnt.max() / max(area, 1))
            if purity < water_min_purity or purity >= 0.98:
                continue
            changed += int((out[core] != target).sum())
            out[core] = target
            log_water.append({"area_frac": round(float(frac), 4), "to": target, "purity": round(purity, 3)})
    return out.astype(np.int32), {"skycloud": log_sky, "water": log_water, "changed_px": int(changed),
                                  "grad_thr": round(thr, 5), "min_area": float(min_area)}


def apply_water_layer_guard(labels: np.ndarray, sem: np.ndarray | None,
                            near_label: int = 2, target_label: int = 1):
    """Keep open water in the middle layer instead of merging it into foreground rocks/trees."""
    out = labels.astype(np.int32).copy()
    if sem is None:
        return out, {"moved_px": 0, "from": int(near_label), "to": int(target_label)}
    water_near = (sem == 1) & (out == near_label)
    moved = int(water_near.sum())
    if moved:
        out[water_near] = target_label
    return out, {"moved_px": moved, "from": int(near_label), "to": int(target_label)}


def _fringe_ink_dark_mask(rgb: np.ndarray, fringe_r: int = 6, ink_delta: float = 0.055) -> np.ndarray | None:
    """Dark ink strokes contrasted against the local bright paper/water envelope."""
    if rgb is None or fringe_r <= 0:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    kr = max(3, int(fringe_r) * 2)
    kf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1))
    local_bg = cv2.GaussianBlur(cv2.dilate(gray, kf), (0, 0), max(1.5, kr * 0.5))
    return (local_bg - gray) > float(ink_delta)


def absorb_foreground_fringe(labels: np.ndarray, sem: np.ndarray | None, radius: int = FOREGROUND_FRINGE_R,
                             near_label: int | None = None, rgb: np.ndarray | None = None,
                             ink_delta: float = 0.055, fringe_r: int = 6, grow_steps: int = 4,
                             depth: np.ndarray | None = None):
    """Move foreground-semantic pixels and attached dark ink fringe into the front layer so detached
    rock/foliage edges never remain as floating fragments in the middle layer."""
    out = labels.astype(np.int32).copy()
    K = int(out.max()) + 1
    nl = (K - 1) if near_label is None else int(near_label)
    info = {"moved_px": 0, "from": nl, "radius": int(radius)}
    if radius <= 0 or (sem is None and rgb is None):
        return out, info
    near = (out == nl).astype(np.uint8)
    if not near.any():
        return out, info
    fg_sem = np.isin(sem, FOREGROUND_FRINGE_IDS) if sem is not None else np.zeros(out.shape, bool)
    dark = _fringe_ink_dark_mask(rgb, fringe_r, ink_delta)
    if dark is not None and dark.shape != out.shape:
        dark = cv2.resize(dark.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    dark_ok = dark if dark is not None else False
    depth_ok = None
    if depth is not None and depth.shape == out.shape:
        mid_m = out == (nl - 1)
        if mid_m.any():
            # Only absorb candidates that are genuinely near-depth; low-depth cloud/water strokes stay behind.
            mid_med = float(np.median(depth[mid_m]))
            near_med = float(np.median(depth[out == nl]))
            cut = mid_med + 0.20 * max(0.0, near_med - mid_med)
            depth_ok = depth >= cut
            info["depth_cut"] = round(cut, 4)
    if depth_ok is not None:
        dark_ok = dark_ok & depth_ok if dark is not None else False
        fg_ok = fg_sem & depth_ok
    else:
        fg_ok = fg_sem
    candidate = fg_ok | dark_ok
    cur = near.astype(bool)
    moved = 0
    steps = max(1, int(grow_steps))
    step_r = float(radius) / float(steps)
    for _ in range(steps):
        dist = cv2.distanceTransform((~cur).astype(np.uint8), cv2.DIST_L2, 5)
        newly = candidate & (out != nl) & (dist > 0) & (dist <= step_r + 0.5)
        if not newly.any():
            break
        out[newly] = nl
        cur |= newly
        moved += int(newly.sum())
    info["moved_px"] = moved
    return out, info


CLPD_ARCH_IDS = (5, 8, 9, 11)


def apply_clpd_arch_vote(labels: np.ndarray, sem: np.ndarray | None, rgb: np.ndarray | None = None,
                         close_r: int = 3, fringe_r: int = 4, ink_delta: float = 0.055,
                         min_area: float = 0.00012):
    """Keep CLPD building/bridge/boat/person structures coherent in one layer (majority vote) and absorb
    attached dark ink outlines, preventing thin roofs/railings from being cut into the far layer."""
    out = labels.astype(np.int32).copy()
    h, w = out.shape
    N = h * w
    if sem is None:
        return out, {"comps": 0, "changed_px": 0}
    raw = np.isin(sem, CLPD_ARCH_IDS)
    if not raw.any():
        return out, {"comps": 0, "changed_px": 0}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(close_r) + 1, 2 * int(close_r) + 1))
    closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    ncc, cc, stats, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)
    dark = _fringe_ink_dark_mask(rgb, fringe_r=max(fringe_r, 3), ink_delta=ink_delta) if rgb is not None else None
    min_px = max(12, int(round(float(min_area) * N)))
    changed = 0
    comps = 0
    for cid in range(1, ncc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
        bw, bh = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
        comp = cc[y0:y0 + bh, x0:x0 + bw] == cid
        seed = comp & raw[y0:y0 + bh, x0:x0 + bw]
        if not seed.any():
            continue
        region = comp.copy()
        if dark is not None and fringe_r > 0:
            dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)
            region |= (dist <= float(fringe_r)) & dark[y0:y0 + bh, x0:x0 + bw]
        sub = out[y0:y0 + bh, x0:x0 + bw]
        vals, cnt = np.unique(sub[seed], return_counts=True)
        target = int(vals[np.argmax(cnt)])
        changed += int((sub[region] != target).sum())
        sub[region] = target
        comps += 1
    return out.astype(np.int32), {"comps": int(comps), "changed_px": int(changed)}


def refine_labels_edge_aware(labels_w: np.ndarray, orig_rgb: np.ndarray, eps: float = 0.008, sigma: float = 0.8,
                             radius: int = 0):
    """Edge-aware full-resolution refinement: bilinear one-hot upsampling + guided filter (RGB luminance) + light smoothing."""
    hg, wg = labels_w.shape
    H, W = orig_rgb.shape[:2]
    K = int(labels_w.max()) + 1
    probs = []
    for k in range(K):
        p = (labels_w == k).astype(np.float32)
        if p.shape != (H, W):
            p = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)
        probs.append(p)
    prob = np.stack(probs, 0)
    prob /= np.maximum(prob.sum(0, keepdims=True), 1e-6)
    gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = int(radius) if int(radius) > 0 else int(max(3, min(12, round(min(H, W) / 160.0))))
    ksz = (2 * r + 1, 2 * r + 1)
    box = lambda a: cv2.boxFilter(a, -1, ksz, borderType=cv2.BORDER_REFLECT)
    mean_I = box(gray); mean_II = box(gray * gray); var_I = mean_II - mean_I * mean_I
    for k in range(K):
        p = prob[k]
        mean_p = box(p); mean_Ip = box(gray * p)
        a = (mean_Ip - mean_I * mean_p) / (var_I + eps)
        b = mean_p - a * mean_I
        prob[k] = box(a) * gray + box(b)
    if sigma > 0:
        prob = np.stack([cv2.GaussianBlur(prob[k], (0, 0), sigma) for k in range(K)], 0)
    out = np.argmax(prob, axis=0).astype(np.int32)
    return out, {"radius": r, "eps": float(eps), "sigma": float(sigma)}


def resolve_enclosed_holes(labels: np.ndarray, sem: np.ndarray | None, max_area: float = 0.02,
                           bg_frac: float = 0.6, force: bool | None = None, max_rounds: int = 4):
    """Resolve enclosed layer blocks into their surrounding depth layer.
    force=True: every non-border component completely enclosed by a single other depth layer (all sizes / semantics
    / layer orders) is merged into that enclosing layer, iterated to stability.
    force=False: legacy semantic rule (far-layer hole, <= max_area, bg fraction < bg_frac, single nearer neighbor)."""
    frc = CLPD_HOLE_FORCE if force is None else bool(force)
    out = labels.astype(np.int32).copy()
    h, w = out.shape
    N = h * w
    K = int(out.max()) + 1
    k3 = np.ones((3, 3), np.uint8)
    filled = []
    changed_px = 0
    if frc:
        for _ in range(max(1, int(max_rounds))):
            any_filled = False
            for j in range(K):
                n, cc, st, _ = cv2.connectedComponentsWithStats((out == j).astype(np.uint8), connectivity=8)
                for cid in range(1, n):
                    area = int(st[cid, cv2.CC_STAT_AREA])
                    if area > 0.5 * N:
                        continue
                    frac = area / float(N)
                    x0, y0 = int(st[cid, cv2.CC_STAT_LEFT]), int(st[cid, cv2.CC_STAT_TOP])
                    bw, bh = int(st[cid, cv2.CC_STAT_WIDTH]), int(st[cid, cv2.CC_STAT_HEIGHT])
                    touches_border = (x0 == 0 or y0 == 0 or x0 + bw >= w or y0 + bh >= h)
                    mask = cc[y0:y0 + bh, x0:x0 + bw] == cid
                    gx0, gy0 = max(0, x0 - 1), max(0, y0 - 1)
                    gx1, gy1 = min(w, x0 + bw + 1), min(h, y0 + bh + 1)
                    mask_pad = np.zeros((gy1 - gy0, gx1 - gx0), dtype=bool)
                    mask_pad[y0 - gy0:y0 - gy0 + bh, x0 - gx0:x0 - gx0 + bw] = mask
                    dil = cv2.dilate(mask_pad.astype(np.uint8), k3) > 0
                    neigh = out[gy0:gy1, gx0:gx1][dil & ~mask_pad]
                    neigh = neigh[neigh != j]
                    if neigh.size == 0:
                        continue
                    v, c = np.unique(neigh, return_counts=True)
                    dom = int(v[np.argmax(c)]); dom_share = float(c.max() / max(neigh.size, 1))
                    if touches_border:
                        if frac > 0.004 or bw >= 0.25 * w or bh >= 0.25 * h:
                            continue
                        if not (v.size == 1 or dom_share >= 0.85):
                            continue
                        target = dom
                        mode = "border"
                    elif v.size == 1:
                        target = dom
                        mode = "single"
                    elif frac <= 0.01 and dom_share >= 0.80:
                        target = dom
                        mode = "dominant"
                    else:
                        continue
                    if target == j or not (out[y0:y0 + bh, x0:x0 + bw][mask] == j).all():
                        continue
                    out[y0:y0 + bh, x0:x0 + bw][mask] = target
                    filled.append({"from": int(j), "to": target, "area_frac": round(float(frac), 4),
                                   "mode": mode, "bbox": [x0, y0, bw, bh]})
                    changed_px += area
                    any_filled = True
            if not any_filled:
                break
        return out.astype(np.int32), {"mode": "force", "filled": int(len(filled)), "filled_px": int(changed_px),
                                      "rounds": int(max_rounds), "details": filled}
    for j in range(K):
        n, cc, st, _ = cv2.connectedComponentsWithStats((out == j).astype(np.uint8), connectivity=8)
        for cid in range(1, n):
            area = int(st[cid, cv2.CC_STAT_AREA])
            frac = area / float(N)
            if frac > max_area:
                continue
            x0, y0 = int(st[cid, cv2.CC_STAT_LEFT]), int(st[cid, cv2.CC_STAT_TOP])
            bw, bh = int(st[cid, cv2.CC_STAT_WIDTH]), int(st[cid, cv2.CC_STAT_HEIGHT])
            if x0 == 0 or y0 == 0 or x0 + bw >= w or y0 + bh >= h:
                continue
            mask = cc[y0:y0 + bh, x0:x0 + bw] == cid
            dil = cv2.dilate(mask.astype(np.uint8), k3) > 0
            neigh = out[y0:y0 + bh, x0:x0 + bw][dil & ~mask]
            u = np.unique(neigh)
            u = u[u != j]
            if u.size != 1:
                continue
            target = int(u[0])
            if target <= j:
                continue
            if sem is None:
                continue
            semv = sem[y0:y0 + bh, x0:x0 + bw][mask]
            bgf = float(np.isin(semv, HOLE_BG_IDS).mean()) if semv.size else 0.0
            if bgf >= bg_frac:
                continue
            out[y0:y0 + bh, x0:x0 + bw][mask] = target
            filled.append({"from": int(j), "to": target, "area_frac": round(float(frac), 4),
                           "bg_frac": round(bgf, 3), "bbox": [x0, y0, bw, bh]})
            changed_px += area
    return out.astype(np.int32), {"mode": "semantic", "filled": int(len(filled)), "filled_px": int(changed_px),
                                  "max_area": float(max_area), "bg_frac_max": float(bg_frac),
                                  "details": filled}


# ---------- Stage 2 entry ----------


def render_color_blocks(orig_rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Render color-block layer map with boundary lines (blue=far, yellow=mid, red=near)."""
    import numpy as _np
    layer_col = _np.array([[104, 150, 190], [224, 176, 92], [214, 96, 82]], _np.uint8)
    vis = orig_rgb.astype(_np.float32).copy()
    lab = labels.astype(_np.int32)
    for k in range(3):
        m = lab == k
        vis[m] = 0.42 * vis[m] + 0.58 * layer_col[k].astype(_np.float32)
    out = _np.clip(vis, 0, 255).astype(_np.uint8)
    h, w = lab.shape
    fm = _np.zeros((h, w), bool); mn = _np.zeros((h, w), bool); fn = _np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = lab[: h - dy, : w - dx]; b = lab[dy:, dx:]
        diff = a != b; lo = _np.minimum(a, b); hi = _np.maximum(a, b)
        m1 = diff & (lo == 0) & (hi == 1); m2 = diff & (lo == 1) & (hi == 2); m3 = diff & (lo == 0) & (hi == 2)
        fm[: h - dy, : w - dx] |= m1; fm[dy:, dx:] |= m1
        mn[: h - dy, : w - dx] |= m2; mn[dy:, dx:] |= m2
        fn[: h - dy, : w - dx] |= m3; fn[dy:, dx:] |= m3
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    f = out.astype(_np.float32)
    for mask, col in ((fm, (20, 150, 255)), (mn, (255, 55, 45)), (fn, (255, 0, 210))):
        if not mask.any():
            continue
        m = cv2.dilate(mask.astype(_np.uint8), k3); halo = cv2.dilate(m, k3)
        f[halo > 0] = f[halo > 0] * 0.35 + _np.array([15, 18, 22], _np.float32) * 0.65
        f[m > 0] = _np.array(col, _np.float32) * 0.95 + f[m > 0] * 0.05
    return _np.clip(f, 0, 255).astype(_np.uint8)


def _allocate_sublayers(group_units, group_cov, K):
    alloc = [1, 1, 1]
    rem = max(0, K - 3)
    while rem > 0:
        cands = [g for g in (1, 2, 0) if len(group_units[g]) > alloc[g]]
        if not cands:
            break
        preferred = [g for g in cands if g in (1, 2)]
        if preferred:
            cands = preferred
        g = max(cands, key=lambda gg: group_cov[gg] / max(alloc[gg], 1))
        alloc[g] += 1
        rem -= 1
    return alloc


def build_layering_labels(orig_rgb: np.ndarray, depth: np.ndarray, depth_raw: np.ndarray | None = None,
                         sem_map: np.ndarray | None = None, sky_hard=None, num_layers: int = 3,
                         work_max_side: int | None = None, graphcut_cfg: dict | None = None):
    """Return (labels_ref int32 0..K-1, thresholds len K+1, meta)."""
    H, W = depth.shape[:2]
    wms = WORK_MAX_SIDE if work_max_side is None else work_max_side
    s = min(1.0, float(wms) / float(max(H, W)))
    hg, wg = max(64, int(round(H * s))), max(64, int(round(W * s)))
    bgr_s = cv2.cvtColor(cv2.resize(orig_rgb, (wg, hg), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    d_s = cv2.resize(depth.astype(np.float32), (wg, hg), interpolation=cv2.INTER_AREA)
    dr_s = cv2.resize(depth_raw.astype(np.float32), (wg, hg), interpolation=cv2.INTER_AREA) if depth_raw is not None else d_s
    unit = extract_units(bgr_s, d_s, region_size=14, wd=90.0, k=2.0, max_area=UNIT_MAX_AREA)
    um, n_units = merge_units_iter(unit, bgr_s, d_s, dr_s, MERGE_PARAMS, MERGE_ROUNDS)
    tree_info = None
    if TREE_RADIUS > 0:
        um, n_units, tree_info = apply_tree_containers(um, bgr_s, d_s, TREE_RADIUS, TREE_FG_PCT, TREE_DTOL, TREE_COLOR_TOL, TREE_MAX_UNIT_FRAC)
    lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    if n_units < 3:
        # degenerate fallback: depth quantiles
        qs = np.linspace(0.0, 1.0, num_layers + 1)
        thresholds = [round(float(x), 4) for x in qs]
        thresholds[-1] = 1.0001
        labels = np.clip(np.searchsorted(thresholds[1:-1], depth) , 0, num_layers - 1).astype(np.int32)
        return labels, thresholds, {"method": "graphcut-unit-constrained", "fallback": "too-few-units",
                                    "units": int(n_units), "layer_fracs": [round(float((labels == k).mean()), 4) for k in range(num_layers)],
                                    "intra_occ_pushed_px": 0}
    gray = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gb = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt(gx * gx + gy * gy)
    d = {"bgr_s": bgr_s, "lab_s": lab_s, "d16_s": d_s, "dm_s": dr_s,
         "grad": grad, "grad_scale": float(np.percentile(grad, 90)) + 1e-6}
    cfg = dict(GRAPH_CUT_CFG)
    if graphcut_cfg:
        cfg.update(graphcut_cfg)
    g3, _ = gc_group(um, d, mix_weights=MIX_WEIGHTS, barrier_floor=BARRIER_FLOOR, **cfg)

    # per-unit coarse group, median depth, pixel area
    M = int(um.max())
    unit_group = np.zeros(M + 1, np.int32)
    unit_depth = np.zeros(M + 1, np.float32)
    unit_area = np.bincount(um.ravel(), minlength=M + 1).astype(np.float64)
    flat_u = um.ravel()
    order = np.argsort(flat_u, kind="stable")
    fu, fg, fd = flat_u[order], g3.ravel()[order], d_s.ravel()[order]
    starts = np.searchsorted(fu, np.arange(1, M + 1), side="left")
    ends = np.searchsorted(fu, np.arange(1, M + 1), side="right")
    for u in range(1, M + 1):
        s0, s1 = int(starts[u - 1]), int(ends[u - 1])
        if s1 <= s0:
            continue
        gv = fg[s0:s1]
        gv = gv[gv >= 0]
        unit_group[u] = int(np.bincount(gv).argmax()) if gv.size else -1
        unit_depth[u] = float(np.median(fd[s0:s1]))
    # enforce global far/mid/near order by pixel-weighted group median depth
    g_med = {}
    for g in range(3):
        vals = d_s[g3 == g]
        if vals.size:
            g_med[g] = float(np.median(vals))
    order = sorted(g_med, key=lambda g: g_med[g])
    remap = {g: i for i, g in enumerate(order)}
    for u in range(1, M + 1):
        unit_group[u] = remap.get(int(unit_group[u]), 0)
    if MONOTONIC_FIX:
        unit_group = monotonic_unit_labels(unit_group, unit_depth, unit_area, K=3)
    group_units = {g: [u for u in range(1, M + 1) if unit_area[u] > 0 and unit_group[u] == g] for g in range(3)}
    tot_u = max(float(unit_area[1:].sum()), 1.0)
    group_cov = {g: float(sum(unit_area[u] for u in group_units[g]) / tot_u) for g in range(3)}

    def _units_wmed(us):
        vals = np.array([unit_depth[u] for u in us], float)
        wts = np.array([unit_area[u] for u in us], float)
        if vals.size == 0 or wts.sum() <= 0:
            return 0.5
        o = np.argsort(vals, kind="stable")
        cw = np.cumsum(wts[o])
        return float(vals[o][int(np.searchsorted(cw, 0.5 * cw[-1]))])

    # 3-layer grouping: far/mid/near coarse graph-cut groups; degenerate thin groups are merged and their layer quota splits larger groups
    group_merge_log = []
    valid = [g for g in range(3) if group_units[g] and group_cov[g] >= MIN_GROUP_FRAC]
    if not valid:
        valid = [g for g in range(3) if group_units[g]]
    if 0 < len(valid) < 3:
        for g in range(3):
            if g in valid or not group_units[g]:
                continue
            med_g = _units_wmed(group_units[g])
            tgt = min(valid, key=lambda vg: abs(_units_wmed(group_units[vg]) - med_g))
            group_merge_log.append([int(g), int(tgt), round(float(group_cov[g]), 4)])
            group_units[tgt].extend(group_units[g])
            group_cov[tgt] += group_cov[g]
            group_units[g] = []
            group_cov[g] = 0.0
    K = 3
    alloc = [0, 0, 0]
    for g in valid:
        alloc[g] = 1
    rem = max(0, K - sum(alloc))
    while rem > 0:
        cands = [g for g in valid if len(group_units[g]) > alloc[g]]
        if not cands:
            break
        g = max(cands, key=lambda gg: group_cov[gg] / max(alloc[gg], 1))
        alloc[g] += 1
        rem -= 1
    unit_layer = np.zeros(M + 1, np.int32)
    offset = 0
    layer_group = []
    split_gc_log = []
    A_sp = T_sp = None
    if SPLIT_GC and any(a > 1 for a in alloc):
        A_sp = unit_features(um, d)
        T_sp = pair_table(A_sp)
    for grp in range(3):
        us = group_units[grp]
        if not us or alloc[grp] <= 0:
            continue
        m_eff = min(alloc[grp], len(us))
        vals = np.array([unit_depth[u] for u in us], float)
        wts = np.array([unit_area[u] for u in us], float)
        if m_eff <= 1:
            assign = np.zeros(len(us), np.int32)
        elif m_eff == 2 and SPLIT_GC and A_sp is not None:
            assign, sinfo = graph_split_units(us, unit_depth, unit_area, A_sp, T_sp, lam=SPLIT_GC_LAM, sigma=SPLIT_GC_SIGMA)
            split_gc_log.append({"group": int(grp), **sinfo})
        else:
            o = np.argsort(vals, kind="stable")
            cw = np.cumsum(wts[o])
            total = float(cw[-1]) if cw.size else 0.0
            if total <= 1e-9:
                assign = (np.arange(len(us)) * m_eff // max(len(us), 1)).astype(np.int32)
            else:
                n = len(us)
                cuts = []
                for j in range(1, m_eff):
                    idx = int(np.searchsorted(cw, total * j / m_eff, side="left"))
                    lo = cuts[-1] + 1 if cuts else 1
                    hi = n - (m_eff - j)
                    hi = max(lo, hi)
                    idx = min(max(idx, lo), hi)
                    cuts.append(idx)
                cl_sorted = np.zeros(n, np.int32)
                for j, idx in enumerate(cuts, start=1):
                    cl_sorted[idx:] = j
                assign = np.zeros(n, np.int32)
                assign[o] = cl_sorted
        for u, a in zip(us, assign):
            unit_layer[u] = offset + int(a)
        layer_group.extend([grp] * m_eff)
        offset += m_eff
        if offset >= K:
            break
    labels_w = unit_layer[um].astype(np.int32)
    labels_w = np.clip(labels_w, 0, K - 1)
    tree_vote_info = None
    sem_w = cv2.resize(sem_map.astype(np.int32), (wg, hg), interpolation=cv2.INTER_NEAREST) if sem_map is not None else None
    if sem_map is not None and CLPD_TREE_VOTE:
        labels_w, tree_vote_info = apply_clpd_tree_vote(
            labels_w, sem_w, d_s, um=um, mode="majority", close_r=CLPD_TREE_CLOSE_R,
            min_area=CLPD_TREE_MIN_AREA, max_area=CLPD_TREE_MAX_AREA, unit_frac=CLPD_TREE_UNIT_FRAC,
            root_ground=CLPD_TREE_ROOT_GROUND, root_band=CLPD_TREE_ROOT_BAND,
            ground_gap=CLPD_TREE_GROUND_GAP, ground_min=CLPD_TREE_GROUND_MIN,
            bgr=bgr_s, fringe_r=CLPD_TREE_FRINGE_R, ink_delta=CLPD_TREE_INK_DELTA)
        labels_w = np.clip(labels_w, 0, K - 1).astype(np.int32)
    lowtex_info = None
    if sem_w is not None and LOWTEX_SEM_CONSTRAINT:
        labels_w, lowtex_info = apply_lowtex_semantic_constraint(
            labels_w, sem_w, grad, grad_pct=LOWTEX_SEM_GRAD_PCT, min_area=LOWTEX_MIN_AREA,
            skycloud_far=LOWTEX_SKYCLOUD_FAR, water_vote=LOWTEX_WATER_VOTE,
            sky_top_frac=LOWTEX_SKY_TOP_FRAC,
            water_max_area=LOWTEX_WATER_MAX_AREA, water_min_purity=LOWTEX_WATER_MIN_PURITY)
        labels_w = np.clip(labels_w, 0, K - 1).astype(np.int32)
    hole_info = None
    if (sem_w is not None or CLPD_HOLE_FORCE) and CLPD_HOLE_FILL:
        labels_w, hole_info = resolve_enclosed_holes(
            labels_w, sem_w, max_area=CLPD_HOLE_MAX_AREA, bg_frac=CLPD_HOLE_BG_FRAC, force=CLPD_HOLE_FORCE)
        labels_w = np.clip(labels_w, 0, K - 1).astype(np.int32)
    water_guard_info = None
    fringe_info = None
    if sem_w is not None:
        labels_w, water_guard_info = apply_water_layer_guard(labels_w, sem_w, near_label=K - 1, target_label=K - 2)
        labels_w, fringe_info = absorb_foreground_fringe(
            labels_w, sem_w, radius=FOREGROUND_FRINGE_R, near_label=K - 1,
            rgb=bgr_s, ink_delta=0.055, fringe_r=6, grow_steps=4, depth=d_s,
        )
    arch_info = None
    if sem_w is not None:
        labels_w, arch_info = apply_clpd_arch_vote(labels_w, sem_w, rgb=bgr_s, close_r=3, fringe_r=4)
    labels_w, small_block_info = absorb_small_components(labels_w, min_area=MIN_BLOCK_AREA, depth=d_s)
    labels_w = np.clip(labels_w, 0, K - 1).astype(np.int32)
    K_eff = int(max(labels_w.max() + 1, 1))
    # thresholds: midpoints between layer median depths (metadata only)
    centers = []
    for k in range(K):
        mk = labels_w == k
        centers.append(float(np.median(d_s[mk])) if mk.any() else 0.5)
    edges = [0.0]
    for k in range(1, K):
        edges.append(float(np.clip(0.5 * (centers[k - 1] + centers[k]), 1e-4, 1.0)))
    edges.append(1.0001)
    for k in range(1, K):
        edges[k] = max(edges[k], edges[k - 1] + 1e-4)
    edges[K] = 1.0001
    labels_w = np.clip(labels_w, 0, K - 1).astype(np.int32)
    edge_info = None
    edge_clean_info = None
    if EDGE_REFINE:
        labels_ref, edge_info = refine_labels_edge_aware(labels_w, orig_rgb, eps=EDGE_GUIDE_EPS, sigma=EDGE_SMOOTH_SIGMA,
                                                         radius=EDGE_GUIDE_RADIUS)
        labels_ref, edge_clean_info = absorb_small_components(labels_ref, min_area=MIN_BLOCK_AREA, max_rounds=2)
        labels_ref = np.clip(labels_ref, 0, K - 1).astype(np.int32)
    else:
        labels_ref = cv2.resize(labels_w, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    if sem_map is not None:
        sem_full = sem_map if sem_map.shape[:2] == (H, W) else cv2.resize(
            sem_map.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST
        )
        labels_ref, guard_full = apply_water_layer_guard(labels_ref, sem_full, near_label=K - 1, target_label=K - 2)
        if water_guard_info is not None:
            water_guard_info["moved_px_full"] = int(guard_full["moved_px"])
        full_r = max(12, int(round(FOREGROUND_FRINGE_R * max(H, W) / float(max(wg, hg)) * 1.5)))
        labels_ref, fringe_full = absorb_foreground_fringe(
            labels_ref, sem_full, radius=full_r, near_label=K - 1,
            rgb=orig_rgb, ink_delta=0.055, fringe_r=6, grow_steps=5, depth=depth,
        )
        if fringe_info is not None:
            fringe_info["moved_px_full"] = int(fringe_full["moved_px"])
        full_cr = max(4, int(round(3 * max(H, W) / float(max(wg, hg)))))
        labels_ref, arch_full = apply_clpd_arch_vote(
            labels_ref, sem_full, rgb=orig_rgb, close_r=full_cr, fringe_r=6,
        )
        if arch_info is not None:
            arch_info["comps_full"] = int(arch_full.get("comps", 0))
            arch_info["changed_px_full"] = int(arch_full.get("changed_px", 0))
    fracs = [round(float((labels_ref == k).mean()), 4) for k in range(K)]
    meta = {
        "method": "graphcut-unit-constrained",
        "units": int(n_units), "work_size": [int(wg), int(hg)],
        "group_fracs": {str(g): round(group_cov[g], 4) for g in range(3)},
        "sublayer_alloc": [int(a) for a in alloc],
        "min_group_frac": float(MIN_GROUP_FRAC), "group_merge": group_merge_log,
        "split_gc": split_gc_log,
        "edge_refine": edge_info, "edge_cleanup": edge_clean_info,
        "lowtex_constraint": lowtex_info,
        "layer_group": [int(x) for x in layer_group],
        "layer_fracs": fracs,
        "intra_occ_pushed_px": 0,
        "graphcut_cfg": cfg,
        "mix_weights": list(MIX_WEIGHTS), "barrier_floor": BARRIER_FLOOR,
        "merge_params": dict(MERGE_PARAMS) if isinstance(MERGE_PARAMS, dict) else MERGE_PARAMS,
        "merge_rounds": MERGE_ROUNDS, "work_max_side": int(wms), "monotonic_fix": bool(MONOTONIC_FIX),
        "tree_container": tree_info, "clpd_tree_vote": tree_vote_info,
        "small_block_cleanup": small_block_info,
        "water_layer_guard": water_guard_info,
        "foreground_fringe": fringe_info,
        "clpd_arch_vote": arch_info,
        "enclosed_hole_fill": hole_info,
        "layer_centers": [round(c, 4) for c in centers],
    }
    return labels_ref, [round(float(x), 4) for x in edges], meta

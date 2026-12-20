"""国画深度优化：墨色先验 + 留白/云雾/水面 + 边缘引导融合 + 法线图。

按项目规划 §2/§3.1 的「手动算法①②」与 guofeng-scroll README 第 2 步实现：
    1. InkPrior v2：明度（近浓远淡）/ 饱和度（设色浓淡，纯水墨自动退化）/
       笔触密度（DoG + 梯度幅值）/ 纵向位置（三远构图，按 framing 取幂次）
    2. VoidPrior：低笔触的平坦区按亮度与笔触走向分出 留白·天空 / 云雾 / 水面，
       在 prior 与模型可信度里都压向远景（DAV2 在这些区域最容易给光晕或乱猜）
    3. 自适应融合：模型局部结构越强越信模型（下限 alpha），平坦/留白信先验；
       guided filter 以原画灰度作引导，把结果对齐到墨线与笔触边界
    4. 法线图：对优化后的深度求梯度（OpenGL 约定，+Y 向上），供前端光照

用法：
    python -m src.depth_optimize outputs/xishan_large/original.jpg \
        --depth outputs/xishan_large/depth_model16.png \
        --out outputs/depth_opt_test --ablate 0.15,0.35,0.6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.common import (box_filter, colorize, guided_filter, label, load_depth16,
                     percentile_norm, read_image)

# InkPrior 四项权重；饱和度项再乘色度门控 sat_gate，纯水墨时自动让位给其余三项
W_LUM, W_SAT, W_TEX, W_VERT = 0.40, 0.10, 0.30, 0.20

# 三远构图：纵向先验的幂次（高远前景占满下半幅；平远前景只压在最底一条；深远居中）
FRAMING_GAMMA = {"gaoyuan": 1.0, "shenyuan": 1.3, "pingyuan": 1.8}

# 留白/云雾、水面被压向的深度等级（0 = 最远，1 = 最近）
VOID_LEVEL, WATER_LEVEL = 0.03, 0.22


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def ink_prior_v2(bgr: np.ndarray, r_tex: int = 16,
                 framing: str = "gaoyuan") -> tuple[np.ndarray, dict]:
    """返回 (prior, 分量)，prior 数值越大表示越近。"""
    if framing not in FRAMING_GAMMA:
        raise ValueError(f"unknown framing: {framing}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    # 近浓远淡：墨色越重越近
    lum = percentile_norm(1.0 - gray)

    # 设色浓淡：饱和度越高越近；整体色度跨度很小时门控趋 0，避免放大绢底噪声
    sat_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    sat = percentile_norm(sat_raw)
    spread = float(np.percentile(sat_raw, 95) - np.percentile(sat_raw, 20))
    sat_gate = float(np.clip((spread - 0.08) / 0.15, 0.0, 1.0))

    # 笔触密度：笔触尺度的 DoG 响应 + 梯度幅值，做局部均值
    g1 = cv2.GaussianBlur(gray, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(gray, (0, 0), 2.5)
    dog = box_filter(np.abs(g1 - g2), r_tex)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = box_filter(np.sqrt(gx * gx + gy * gy), r_tex)
    tex = 0.5 * percentile_norm(dog) + 0.5 * percentile_norm(grad)

    # 纵向位置（三远构图先验）：下近上远
    ramp = np.linspace(0.0, 1.0, h, dtype=np.float32) ** FRAMING_GAMMA[framing]
    vert = np.tile(ramp[:, None], (1, w))

    w_sat = W_SAT * sat_gate
    total = W_LUM + w_sat + W_TEX + W_VERT
    prior = (W_LUM * lum + w_sat * sat + W_TEX * tex + W_VERT * vert) / total
    comps = {"lum": lum, "sat": sat, "tex": tex, "vert": vert, "sat_gate": sat_gate}
    return percentile_norm(prior, 0.5, 99.5), comps


def void_prior(bgr: np.ndarray, r_flat: int = 24) -> tuple[np.ndarray, np.ndarray, dict]:
    """留白/云雾/水面。返回 (void, water, 分量)，均为 [0,1] 软掩码。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # 平坦度：局部笔触能量（梯度 + DoG）越低越接近 1
    dog = np.abs(cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 2.5))
    energy = percentile_norm(box_filter(np.sqrt(gx * gx + gy * gy) + 2.0 * dog, r_flat), 1, 95)
    flat = 1.0 - smoothstep(0.10, 0.40, energy)

    # 亮度：留白/云雾/水都是画里偏亮的空白区
    light = percentile_norm(gray, 1, 99)

    # 笔触走向：横笔（湖面水纹）→ 纵向梯度占优
    gy_e = box_filter(np.abs(gy), r_flat)
    gx_e = box_filter(np.abs(gx), r_flat)
    orient = (gy_e - gx_e) / (gy_e + gx_e + 1e-6)
    horiz = smoothstep(0.15, 0.55, orient)

    water = flat * horiz * smoothstep(0.40, 0.80, light)
    blank = flat * smoothstep(0.60, 0.92, light) * (1.0 - horiz)
    mist = flat * smoothstep(0.35, 0.70, light) * (1.0 - horiz) * (1.0 - blank)
    void = np.maximum(blank, mist).astype(np.float32)
    comps = {"flat": flat, "light": light, "horiz": horiz, "blank": blank, "mist": mist}
    return void, water.astype(np.float32), comps


def apply_void(prior: np.ndarray, void: np.ndarray, water: np.ndarray,
               strength: float = 0.85) -> np.ndarray:
    """把留白/云雾压向最远、水面压向中远，再重新归一。"""
    p = prior.astype(np.float32)
    p = p * (1.0 - strength * void) + VOID_LEVEL * strength * void
    w = 0.6 * water
    p = p * (1.0 - w) + WATER_LEVEL * w
    return percentile_norm(p, 0.5, 99.5)


def fuse(d_model: np.ndarray, prior: np.ndarray, bgr: np.ndarray,
         void: np.ndarray | None = None, water: np.ndarray | None = None,
         alpha: float = 0.35, r: int = 16, eps: float = 1e-2,
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """自适应融合：alpha 是模型的信任下限，模型结构越强越信模型；
    留白/云雾/水面处压低模型可信度；最后用原画灰度引导到墨线边界。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(d_model, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_model, cv2.CV_32F, 0, 1, ksize=3)
    conf = percentile_norm(box_filter(np.sqrt(gx * gx + gy * gy), 8), 2, 98)
    if void is not None or water is not None:
        gate = np.zeros_like(conf)
        if void is not None:
            gate = np.maximum(gate, void)
        if water is not None:
            gate = np.maximum(gate, water)
        conf = conf * (1.0 - 0.7 * gate)
    w_model = alpha + (1.0 - alpha) * conf
    base = w_model * d_model + (1.0 - w_model) * prior
    fused = guided_filter(gray, base, r=r, eps=eps)
    return percentile_norm(fused, 0.5, 99.5), w_model, conf


def normal_map(depth: np.ndarray, strength: float = 1.0, smooth: float = 0.0) -> np.ndarray:
    """由归一化深度（亮=近）生成法线贴图，返回 BGR 8-bit（OpenGL 约定，+Y 向上）。

    smooth：高斯平滑 sigma（像素），先抹掉笔触级深度纹理再求导；
            <=0 时按图像尺寸自动取 max(1.5, 0.003 * 长边)，2048 图约 6px。
    strength：梯度最强的 1% 像素对应的坡度 tan，默认 1.0（约 45°），
             按梯度 p99 自适应缩放，避免不同图尺寸/对比度下坡度失控。
    """
    h, w = depth.shape[:2]
    sigma = smooth if smooth > 0 else max(1.5, 0.003 * max(h, w))
    z = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), sigma)
    # Sobel ksize=3 在常量行方向上放大了 8 倍，除回每像素导数
    dx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.sqrt(dx * dx + dy * dy)
    s = float(strength) / max(float(np.percentile(mag, 99.0)), 1e-5)
    nx = -dx * s
    ny = dy * s          # 图像 y 向下，OpenGL 法线 +Y 向上，故取 +dy
    nz = np.ones_like(z)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack([nx * inv, ny * inv, nz * inv], axis=-1)
    rgb = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def optimize_depth(bgr: np.ndarray, d_model: np.ndarray, alpha: float = 0.35,
                   r: int = 16, eps: float = 1e-2, framing: str = "gaoyuan",
                   void_strength: float = 0.85, normal_strength: float = 1.0,
                   r_tex: int = 16, r_flat: int = 24) -> dict:
    """完整深度优化：InkPrior v2 → VoidPrior → 融合 → 法线。"""
    d_model = percentile_norm(np.asarray(d_model, dtype=np.float32), 1.0, 99.0)
    prior_raw, c_ink = ink_prior_v2(bgr, r_tex=r_tex, framing=framing)
    void, water, c_void = void_prior(bgr, r_flat=r_flat)
    prior = apply_void(prior_raw, void, water, strength=void_strength)
    fused, w_model, conf = fuse(d_model, prior, bgr, void, water, alpha=alpha, r=r, eps=eps)
    normal = normal_map(fused, strength=normal_strength)
    return {
        "d_model": d_model, "prior_raw": prior_raw, "prior": prior,
        "void": void, "water": water, "fused": fused,
        "w_model": w_model, "conf": conf, "normal": normal,
        "comps": {**c_ink, **c_void},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="国画深度优化：墨色/留白先验 + 边缘引导融合 + 法线图")
    ap.add_argument("image")
    ap.add_argument("--depth", required=True, help="DAV2 原始 16-bit 深度 PNG（亮=近）")
    ap.add_argument("--out", default="outputs/depth_opt_test")
    ap.add_argument("--alpha", type=float, default=0.35, help="融合时对模型深度的信任下限 0~1")
    ap.add_argument("--r", type=int, default=16, help="引导滤波半径")
    ap.add_argument("--eps", type=float, default=1e-2, help="引导滤波正则")
    ap.add_argument("--framing", choices=list(FRAMING_GAMMA), default="gaoyuan", help="三远构图先验")
    ap.add_argument("--void-strength", type=float, default=0.85, help="留白/云雾/水面压低的力度")
    ap.add_argument("--normal-strength", type=float, default=1.0, help="法线起伏强度（梯度 p99 对应的坡度 tan）")
    ap.add_argument("--ablate", default="", help="逗号分隔的 alpha 列表（如 0.15,0.35,0.6），额外输出 ablation.jpg")
    args = ap.parse_args()

    bgr = read_image(args.image)
    depth = load_depth16(args.depth, bgr.shape[:2])
    h, w = bgr.shape[:2]

    res = optimize_depth(bgr, depth, alpha=args.alpha, r=args.r,
                         eps=args.eps, framing=args.framing, void_strength=args.void_strength,
                         normal_strength=args.normal_strength)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "depth16.png"), (res["fused"] * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / "depth_model16.png"), (res["d_model"] * 65535).round().astype(np.uint16))
    cv2.imwrite(str(out / "depth_color.png"), colorize(res["fused"]))
    cv2.imwrite(str(out / "normal.png"), res["normal"])
    cv2.imwrite(str(out / "ink_prior.png"), (res["prior"] * 255).round().astype(np.uint8))
    cv2.imwrite(str(out / "void8.png"), (res["void"] * 255).round().astype(np.uint8))
    cv2.imwrite(str(out / "water8.png"), (res["water"] * 255).round().astype(np.uint8))

    panels = [label(bgr.copy(), "original"), label(colorize(res["d_model"]), "DAV2 model"),
              label(colorize(res["void"]), "void (blank/mist)"), label(colorize(res["prior"]), "InkPrior+void"),
              label(colorize(res["fused"]), f"fused a={args.alpha:g}"), label(res["normal"].copy(), "normal")]
    row = np.hstack(panels)
    scale = 2200 / row.shape[1]
    row = cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "optimize_compare.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 92])

    if args.ablate:
        alphas = [float(t) for t in args.ablate.replace(" ", "").split(",") if t]
        abl = [label(colorize(res["d_model"]), "no prior (DAV2)"),
               label(colorize(res["prior"]), "InkPrior+void")]
        for a in alphas:
            f_a, _, _ = fuse(res["d_model"], res["prior"], bgr, res["void"], res["water"],
                             alpha=a, r=args.r, eps=args.eps)
            abl.append(label(colorize(f_a), f"fused a={a:g}"))
        row = np.hstack(abl)
        scale = 2200 / row.shape[1]
        row = cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "ablation.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 92])

    meta = {
        "image": Path(args.image).name,
        "depth_source": args.depth,
        "size": [w, h],
        "params": {"alpha": args.alpha, "r": args.r, "eps": args.eps, "framing": args.framing,
                   "void_strength": args.void_strength, "normal_strength": args.normal_strength},
        "weights": {"lum": W_LUM, "sat": W_SAT, "tex": W_TEX, "vert": W_VERT,
                    "sat_gate": round(float(res["comps"]["sat_gate"]), 3)},
        "fractions": {"void": float((res["void"] > 0.5).mean()),
                      "water": float((res["water"] > 0.5).mean())},
        "stats": {"w_model_mean": float(res["w_model"].mean()),
                  "conf_mean": float(res["conf"].mean())},
    }
    (out / "optimize.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"alpha={args.alpha:g}  r={args.r}  eps={args.eps}  framing={args.framing}")
    print(f"sat_gate   : {res['comps']['sat_gate']:.2f}")
    print(f"void/water : {(res['void'] > 0.5).mean() * 100:.1f}% / {(res['water'] > 0.5).mean() * 100:.1f}%")
    print(f"model      : mean={res['d_model'].mean():.3f}")
    print(f"prior      : mean={res['prior'].mean():.3f}")
    print(f"fused      : mean={res['fused'].mean():.3f}")
    print(f"mean w_model={res['w_model'].mean():.3f}")
    print(f"outputs    : {out}")


if __name__ == "__main__":
    main()

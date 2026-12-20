"""Web 数据输出接口：把 outputs/<scene>/ 烘焙成前端可直接消费的资产包。

对齐参考仓库（tansir2024-coder/image-processing-guofeng-scroll）的 manifest 约定：
单分区（zones 只有 1 个）、每层一个 RGBA 贴图 + 一张整幅对照图，所有路径相对 manifest 所在目录。

产物：
    web/assets/scenes/
    ├── index.json                    # 场景列表（id / title / subtitle / cover）
    └── <scene_id>/
        ├── manifest.json             # version/id/title/subtitle/layout/width/height/aspect/
        │                             # numLayers/viewModes/overview/zones[1]/params/models/metrics
        ├── overview.jpg              # 场景缩略图（参考 overview.image）
        ├── original.jpg              # 原画（对照模式）
        ├── depth.png                 # 融合定序深度 8-bit 灰阶（亮 = 近；参考 depth）
        ├── depth_color.jpg           # 融合定序深度伪彩（inferno，暖 = 近；参考 depthColor）
        ├── depth_model.png           # DAV2 原始深度 8-bit 灰阶（消融对照；参考 depthM1）
        ├── depth_model_color.jpg     # DAV2 原始深度伪彩
        ├── normal.png                # 法线贴图（OpenGL +Y 向上）
        ├── labels.png / labels_color.jpg   # 墨色区域标签（参考 slicLabels）
        ├── inpaint_mask.png          # 远层窄环补洞掩码（参考 inpaintMaskAll）
        └── layers/{far,mid,near}.webp      # 三层 RGBA 剪纸贴图（远 / 中 / 近）

用法：
    python -m src.export.web --scenes outputs/xishan_large outputs/shenzhou_large --out web/assets/scenes
    python -m src.export.web --out web/assets/scenes   # 自动扫描 outputs/*/scene.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..core.common import colorize, read_image
from ..layering.regions import colorize_labels

SCENE_META = {
    "xishan_large": {"title": "溪山行旅图 · 局部", "subtitle": "北宋 · 范宽 · 三层剪纸立体"},
    "shenzhou_large": {"title": "沈周《亭柳图》", "subtitle": "明 · 沈周 · 三层剪纸立体"},
}
SCENE_ORDER = ["xishan_large", "shenzhou_large"]

LAYER_DEFS = [
    {"name": "far", "label": "远景层（远）", "tint": "#6f8fa6"},
    {"name": "mid", "label": "中景层（中）", "tint": "#c9a25e"},
    {"name": "near", "label": "近景层（近）", "tint": "#b8553f"},
]


def _resize_max(img: np.ndarray, max_side: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return img
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def _save_jpg(path: Path, img: np.ndarray, quality: int = 90) -> None:
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise SystemExit(f"写入失败：{path}")


def _save_webp_rgba(path: Path, bgra: np.ndarray, quality: int = 88) -> None:
    rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
    Image.fromarray(rgba).save(path, "WEBP", quality=quality, method=4)


def _load_depth16(path: Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"深度图读取失败：{path}")
    if raw.dtype == np.uint16:
        depth = raw.astype(np.float32) / 65535.0
    else:
        depth = raw.astype(np.float32) / 255.0
    if shape is not None and depth.shape[:2] != tuple(shape):
        depth = cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return depth


def _save_depth_pair(out: Path, depth16_path: Path, gray_name: str, color_name: str,
                     max_side: int, quality: int) -> None:
    depth = _load_depth16(depth16_path)
    gray8 = np.rint(_resize_max(depth, max_side) * 255.0).clip(0, 255).astype(np.uint8)
    if not cv2.imwrite(str(out / gray_name), gray8):
        raise SystemExit(f"写入失败：{out / gray_name}")
    color = _resize_max(colorize(depth), max_side)
    _save_jpg(out / color_name, color, quality=min(quality, 90))


def _load_labels(path: Path, shape: tuple[int, int], max_side: int) -> np.ndarray:
    lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise SystemExit(f"标签图读取失败：{path}")
    if lab.ndim == 3:
        lab = lab[..., 0]
    if lab.shape[:2] != shape:
        lab = cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return _resize_max(lab.astype(np.uint8), max_side, cv2.INTER_NEAREST)


def bake_scene(scene_dir: Path, out_root: Path, max_side: int, quality: int,
               overview_size: int) -> dict:
    scene_json = scene_dir / "scene.json"
    layers3_dir = scene_dir / "layers3"
    layers3_json = layers3_dir / "layers3.json"
    for p in (scene_json, layers3_json):
        if not p.exists():
            raise SystemExit(f"缺少输入：{p}")
    scene = json.loads(scene_json.read_text(encoding="utf-8"))
    layers3 = json.loads(layers3_json.read_text(encoding="utf-8"))
    scene_id = scene_dir.name
    meta = SCENE_META.get(scene_id, {"title": scene_id, "subtitle": "古画立体场景"})
    extra = scene_dir / "web_meta.json"
    if extra.exists():
        meta = {**meta, **json.loads(extra.read_text(encoding="utf-8"))}

    out = out_root / scene_id
    (out / "layers").mkdir(parents=True, exist_ok=True)

    bgr = read_image(scene_dir / "original.jpg")
    h, w = bgr.shape[:2]

    original_small = _resize_max(bgr, max_side)
    _save_jpg(out / "original.jpg", original_small, quality=90)

    overview = _resize_max(bgr, overview_size)
    _save_jpg(out / "overview.jpg", overview, quality=85)

    _save_depth_pair(out, scene_dir / "depth16.png", "depth.png", "depth_color.jpg",
                     max_side, quality)
    _save_depth_pair(out, scene_dir / "depth_model16.png", "depth_model.png",
                     "depth_model_color.jpg", max_side, quality)

    normal = cv2.imread(str(scene_dir / "normal.png"), cv2.IMREAD_UNCHANGED)
    if normal is not None:
        cv2.imwrite(str(out / "normal.png"), _resize_max(normal, max_side))

    labels = _load_labels(scene_dir / "labels.png", (h, w), max_side)
    cv2.imwrite(str(out / "labels.png"), labels)
    labels_color = _resize_max(colorize_labels(labels.astype(np.int32)), max_side)
    _save_jpg(out / "labels_color.jpg", labels_color, quality=90)

    inpaint_path = layers3_dir / "inpaint_mask.png"
    has_inpaint = inpaint_path.exists()
    if has_inpaint:
        mask = cv2.imread(str(inpaint_path), cv2.IMREAD_GRAYSCALE)
        mask = _resize_max(mask, max_side, cv2.INTER_NEAREST)
        cv2.imwrite(str(out / "inpaint_mask.png"), mask)

    groups = layers3.get("groups", {})
    shifts = layers3.get("shift_px", {"near": 24, "mid": 10, "far": 3})
    coverage = layers3.get("coverage", {})
    inpainted = float(layers3.get("inpainted_fraction", 0.0))

    layer_entries = []
    for index, defn in enumerate(LAYER_DEFS):
        name = defn["name"]
        src = layers3_dir / f"{name}.png"
        if not src.exists():
            raise SystemExit(f"缺少层贴图：{src}")
        rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise SystemExit(f"层贴图不是 RGBA：{src}")
        rgba_small = _resize_max(rgba, max_side)
        _save_webp_rgba(out / "layers" / f"{name}.webp", rgba_small, quality=quality)
        ids = sorted(int(v) for v in groups.get(name, []))
        layer_entries.append({
            "index": index,
            "name": name,
            "label": defn["label"],
            "tint": defn["tint"],
            "texture": f"layers/{name}.webp",
            "shiftPx": int(shifts.get(name, 0)),
            "regions": ids,
            "coverage": round(float(coverage.get(name, 1.0 if name == "far" else 0.0)), 4),
            "inpaintedRatio": round(inpainted, 4) if name == "far" else 0.0,
        })

    id2group = {rid: e["name"] for e in layer_entries for rid in e["regions"]}
    region_entries = []
    for l in scene.get("layers", []):
        rid = int(l["id"])
        region_entries.append({
            "id": rid,
            "level": round(float(l.get("level", 0.0)), 4),
            "contactY": round(float(l.get("contact_y", 0.0)), 4),
            "area": round(float(l.get("area", 0.0)), 4),
            "group": id2group.get(rid, "none"),
        })
    for entry in layer_entries:
        levels = [r["level"] for r in region_entries if r["group"] == entry["name"]]
        entry["level"] = round(float(np.mean(levels)), 4) if levels else 0.0

    assets = {
        "original": "original.jpg",
        "depth": "depth.png",
        "depthColor": "depth_color.jpg",
        "depthModel": "depth_model.png",
        "depthModelColor": "depth_model_color.jpg",
        "normal": "normal.png",
        "labels": "labels.png",
        "labelsColor": "labels_color.jpg",
    }
    if has_inpaint:
        assets["inpaintMask"] = "inpaint_mask.png"

    total_bytes = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    optimize = scene.get("optimize", {})
    depth_infer = scene.get("depth_infer", {})
    manifest = {
        "version": 1,
        "interface": "guhua-stereo-web/1",
        "id": scene_id,
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "layout": "single",
        "width": w,
        "height": h,
        "aspect": round(w / float(h), 5),
        "numLayers": len(layer_entries),
        "viewModes": ["3d", "original", "depth", "layers", "inpaint"],
        "overview": {"image": "overview.jpg", "width": overview.shape[1], "height": overview.shape[0]},
        "zones": [
            {
                "id": "z0",
                "index": 0,
                "u0": 0.0,
                "u1": 1.0,
                "v0": 0.0,
                "v1": 1.0,
                "baseWidth": w,
                "baseHeight": h,
                "assets": assets,
                "layers": layer_entries,
                "regions": region_entries,
            }
        ],
        "params": {
            "shiftPx": {k: int(v) for k, v in shifts.items()},
            "maxShiftPx": int(scene.get("max_shift_px", 80)),
            "alpha": optimize.get("alpha"),
            "framing": optimize.get("framing"),
            "voidStrength": optimize.get("void_strength"),
            "depthInfer": depth_infer,
        },
        "models": {
            "depth": f"{depth_infer.get('model', '-')} @{depth_infer.get('infer_size', '-')}",
            "optimize": "InkPrior v2 + VoidPrior + guided filter",
            "layers": "SLIC ink regions + contact ordering + group assignment",
            "inpaint": "Telea narrow ring",
        },
        "metrics": {
            "regionCount": len(region_entries),
            "inpaintedFraction": round(inpainted, 4),
            "coverage": {k: round(float(v), 4) for k, v in coverage.items()},
            "webAssetsBytes": int(total_bytes),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return manifest


def write_index(out_root: Path) -> list[dict]:
    entries = []
    for mpath in sorted(out_root.glob("*/manifest.json")):
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"warning: 跳过损坏的 manifest {mpath}: {exc}")
            continue
        entries.append({
            "id": m.get("id", mpath.parent.name),
            "path": mpath.parent.name,
            "title": m.get("title", mpath.parent.name),
            "subtitle": m.get("subtitle", ""),
            "cover": f"{mpath.parent.name}/{m.get('overview', {}).get('image', 'overview.jpg')}",
            "width": m.get("width"),
            "height": m.get("height"),
            "aspect": m.get("aspect"),
            "numLayers": m.get("numLayers"),
        })
    rank = {sid: i for i, sid in enumerate(SCENE_ORDER)}
    entries.sort(key=lambda e: (rank.get(e["id"], len(rank)), e["id"]))
    (out_root / "index.json").write_text(
        json.dumps({"scenes": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


def _discover_scenes() -> list[Path]:
    root = Path("outputs")
    found = []
    for scene_json in sorted(root.glob("*/scene.json")):
        d = scene_json.parent
        if (d / "layers3" / "layers3.json").exists():
            found.append(d)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description="Web 数据输出接口：烘焙 manifest + 压缩贴图资产包")
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="场景输出目录（含 scene.json 与 layers3/）；缺省自动扫描 outputs/*/")
    ap.add_argument("--out", default="web/assets/scenes", help="Web 资产包输出目录")
    ap.add_argument("--max-side", type=int, default=2048, help="贴图长边上限（px）")
    ap.add_argument("--quality", type=int, default=88, help="WebP / JPEG 压缩质量")
    ap.add_argument("--overview-size", type=int, default=960, help="overview.jpg 长边上限")
    args = ap.parse_args()

    scenes = [Path(s) for s in args.scenes] if args.scenes else _discover_scenes()
    if not scenes:
        raise SystemExit("没有找到可用场景（需要 outputs/<scene>/{scene.json, layers3/layers3.json}）")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for scene_dir in scenes:
        if not scene_dir.is_dir():
            raise SystemExit(f"场景目录不存在：{scene_dir}")
        manifest = bake_scene(scene_dir, out_root, args.max_side, args.quality,
                              args.overview_size)
        m = manifest["metrics"]
        print(f"{manifest['id']}: {manifest['width']}x{manifest['height']}  "
              f"layers={manifest['numLayers']}  regions={m['regionCount']}  "
              f"inpaint={m['inpaintedFraction'] * 100:.1f}%  "
              f"assets={m['webAssetsBytes'] / 1024 / 1024:.2f} MB")
    entries = write_index(out_root)
    print(f"index -> {out_root / 'index.json'}  ({len(entries)} scenes)")
    print(f"outputs -> {out_root}")


if __name__ == "__main__":
    main()

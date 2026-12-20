"""Visual test helper: depth estimation + 3-layer color-block map for one image.

Not part of the production entry points (production: src.workflow.scene / src.workflow.pipeline).

Usage:
    python tests/colorblocks.py --image path/to/painting.jpg --out outputs/demo \
        --models-dir models
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import MODELS_DIR, PipelineConfig
from src.depth.fusion import prepare_layering_depth
from src.depth.engine import run_depth_engine
from src.layering.labels import build_layering_labels, render_color_blocks


def read_rgb(path: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if im.ndim == 2:
        return cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
    if im.shape[2] == 4:
        return cv2.cvtColor(im, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory containing model weights")
    ap.add_argument("--cache-dir", default=None, help="Optional Stage-1 model cache directory")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    orig = read_rgb(Path(args.image).expanduser().resolve())
    h, w = orig.shape[:2]
    cfg = PipelineConfig(models_dir=Path(args.models_dir).expanduser().resolve())
    if args.device:
        cfg.device = args.device
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None

    t0 = time.perf_counter()
    dres = run_depth_engine(orig, cfg, cache_dir=cache_dir, reuse_cached_models=not args.no_cache)
    t1 = time.perf_counter()
    depth_fused_ref, depth_raw_aux, depth_fusion_meta = prepare_layering_depth(
        work_rgb=dres["work_rgb"], depth_work=dres["depth_work"],
        ref_rgb=dres["ref_rgb"], depth_ref=dres["depth_ref"], cfg=cfg,
        fallback_raw=dres["depth_marigold_work"],
    )
    t2 = time.perf_counter()
    labels_ref, thresholds, meta = build_layering_labels(
        orig_rgb=dres["ref_rgb"], depth=depth_fused_ref, depth_raw=depth_raw_aux,
        sem_map=dres["sem_ref"], sky_hard=dres["sky_hard_ref"], num_layers=3,
    )
    t3 = time.perf_counter()
    labels = cv2.resize(labels_ref.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST) \
        if labels_ref.shape != (h, w) else labels_ref.astype(np.int32)
    vis = render_color_blocks(orig, labels)
    cv2.imencode(".jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(
        str(out_dir / "color_blocks.jpg"))
    cv2.imencode(".png", labels.astype(np.uint8))[1].tofile(str(out_dir / "labels.png"))
    fracs = [round(float((labels == k).mean()), 4) for k in range(3)]
    manifest = {
        "version": 1, "pipeline": "layering",
        "image": str(Path(args.image)), "width": int(w), "height": int(h),
        "layers": {"0": "far", "1": "mid", "2": "near"},
        "layer_fracs": fracs, "thresholds": thresholds,
        "assets": {"original": "color_blocks.jpg", "labels": "labels.png"},
        "depth_fusion": depth_fusion_meta,
        "stage2_meta": meta,
        "timings": {
            "stage1_depth_s": round(t1 - t0, 3),
            "depth_fusion_s": round(t2 - t1, 3),
            "stage2_s": round(t3 - t2, 3),
            "total_s": round(time.perf_counter() - t0, 3),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {out_dir / 'color_blocks.jpg'} | layer_fracs={fracs} | total={manifest['timings']['total_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the complete depth-layering + LDI scene pipeline on one image.

Usage:
    python -m src.workflow.scene --image path/to/painting.jpg --scene-id demo \
        --out-root outputs/scenes --models-dir models --no-sd
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from ..core.config import MODELS_DIR, PipelineConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--scene-id", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--models-dir", default=str(MODELS_DIR), help="Directory containing model weights")
    ap.add_argument("--title", default=None)
    ap.add_argument("--subtitle", default=None)
    ap.add_argument("--style", default="blue-green", choices=["blue-green", "ink-wash"])
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-sd", action="store_true", help="Use LaMa fallback instead of SDXL hidden-band inpainting")
    ap.add_argument("--da3-model", default=None, help="DA3 weights folder under models-dir (default: DA3_MODEL env or da3-small)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from . import runner as runner_mod

    if args.no_sd:
        _Orig = runner_mod.GenerativeBandInpainter

        class _NoSDBandInpainter(_Orig):
            def __init__(self, config, style="blue-green", enable_sd_detail=True):
                super().__init__(config, style=style, enable_sd_detail=False)

        runner_mod.GenerativeBandInpainter = _NoSDBandInpainter

    cfg_kwargs = {"models_dir": Path(args.models_dir).expanduser().resolve()}
    if args.da3_model:
        cfg_kwargs["da3_model"] = args.da3_model
    cfg = PipelineConfig(**cfg_kwargs)
    t0 = time.perf_counter()
    m = runner_mod.run_scene_pipeline(
        image_path=Path(args.image).expanduser().resolve(),
        scene_id=args.scene_id,
        title=args.title or args.scene_id,
        subtitle=args.subtitle or "Depth layering (prior fusion + 3-layer graph cut)",
        style=args.style,
        output_root=Path(args.out_root).expanduser().resolve(),
        config=cfg,
        num_layers=3,
        cache_dir=Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None,
        reuse_cached_models=not args.no_cache,
    )
    print(
        f"[done] {args.scene_id} in {time.perf_counter() - t0:.1f}s | K={m['numLayers']} "
        f"stage2={m.get('stage2DepthFusion')} timings={m['metrics']['timings']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

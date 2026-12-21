"""
Scene pipeline runner (`src/workflow/runner.py`)
=====================================================
End-to-end offline preprocessing for Guofeng Scroll 3D (True-Depth Occlusion-Aware LDI):
  Stage 1: Painting-Grade Composite Depth Engine
           (Uncorrupted Marigold v1.1 + CLPD SegFormer-B5 + Sky/Water-Masked Multi-Scale
            DA3MONO-Large + Painting Structural/Atmospheric Priors + CUDA Joint Bilateral Snap)
  Stage 2: Globally Consistent True-Depth LDI Sheet Decomposition
           (Type-1 Continuous Seam-Free Overlap vs Type-2 True-Occlusion Hidden Bands)
  Stage 3: Pure-Context LaMa + Native-Res Tiled SDXL-Inpainting 1.0 + Laplacian Pyramid Blend
           (strictly on Type-2 hidden occlusion bands; Type-1 continuous regions remain 100% original!)
  Stage 4: Streamed UHD Detail Assets + Manifest (schema version: 8)
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
import torch

from ..core.config import PipelineConfig, SCENES_DIR
from ..depth.methods.semantic import ID_BRIDGE, ID_BUILDING, ID_GRASS, ID_MOUNTAIN, ID_RIVER, ID_ROCK, render_clpd_semantic_map
from ..depth.methods.da3 import DA3_LABELS
from ..depth.methods.common import (
    compute_normal_map,
    detect_water_mask,
    render_colormap_depth,
    render_ink_depth,
)
from ..completion.generative import GenerativeBandInpainter
from ..completion.inpaint import LaMaInpainter, traditional_inpaint_color
from ..rendering.alpha import bleed_alpha_edges
from ..core.frame_utils import _compute_zones, _fit_multiple8, _layer_label, _save_gray, _save_rgb, _save_rgba
from ..completion.detail import extract_high_freq_detail, generate_xuan_paper_grain
from ..depth.engine import run_depth_engine, stabilize_foliage_depth, stabilize_foreground_depth
from ..layering.labels import build_layering_labels, render_color_blocks
from ..depth.fusion import prepare_layering_depth
from ..layering.ldi import extract_zone_ldi_sheets, resize_zone_label_depth

Image.MAX_IMAGE_PIXELS = None
logger = logging.getLogger(__name__)
ProgressCallback = Callable[[str, float, str], None]


def run_scene_pipeline(
    image_path: str | Path,
    scene_id: str,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    style: str = "blue-green",
    output_root: Path = SCENES_DIR,
    config: Optional[PipelineConfig] = None,
    num_layers: Optional[int] = None,
    cache_dir: Optional[Path] = None,
    reuse_cached_models: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict:
    cfg = config or PipelineConfig()
    t_total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def notify(stage: str, pct: float, msg: str) -> None:
        logger.info("[pipeline %3.0f%%] %s: %s", pct * 100, stage, msg)
        if progress_cb:
            progress_cb(stage, pct, msg)

    out_dir = Path(output_root) / scene_id
    zones_root = out_dir / "zones"
    out_dir.mkdir(parents=True, exist_ok=True)
    zones_root.mkdir(parents=True, exist_ok=True)

    notify("load", 0.03, "读取极高清古画并规划分区")
    pil_full = Image.open(image_path).convert("RGB")
    full_w, full_h = pil_full.size
    full_rgb = np.array(pil_full)

    # ---- Stage 1: Painting-Grade Composite Depth Engine ----
    notify("depth", 0.08, "阶段1 · 复合深度引擎（Marigold v1.1 + CLPD + 掩码多尺度 DA3 + 边缘吸附）")
    dres = run_depth_engine(
        full_rgb,
        cfg,
        cache_dir=cache_dir,
        reuse_cached_models=reuse_cached_models,
    )
    timings.update(dres["timings"])

    layout = dres["layout"]
    depth_ref = dres["depth_ref"]
    depth_work = dres["depth_work"]
    depth_mari_work = dres["depth_marigold_work"]
    sem_work = dres["sem_work"]
    sem_ref = dres["sem_ref"]
    sky_hard_ref = dres["sky_hard_ref"]
    ref_h, ref_w = depth_ref.shape[:2]

    # Best-pipeline Stage-2 depth preparation: 0.9 reference depth + 0.1 Ink/Void prior, DAV2 raw auxiliary
    t_depth_aug = time.perf_counter()
    depth_fused_ref, depth_raw_aux, depth_fusion_meta = prepare_layering_depth(
        work_rgb=dres["work_rgb"],
        depth_work=depth_work,
        ref_rgb=dres["ref_rgb"],
        depth_ref=depth_ref,
        cfg=cfg,
        fallback_raw=depth_mari_work,
    )
    timings["stage2_depth_aug_s"] = round(time.perf_counter() - t_depth_aug, 3)

    zone_defs = _compute_zones(full_w, full_h, layout)

    overview_max = 2400 if layout != "standard" else 1440
    overview_rgb = _fit_multiple8(full_rgb, overview_max)
    ov_size = (overview_rgb.shape[1], overview_rgb.shape[0])
    _save_rgb(out_dir / "overview.jpg", overview_rgb, quality=92)
    Image.fromarray(generate_xuan_paper_grain(size=512), mode="L").save(out_dir / "paper_grain.png")

    ov_depth = cv2.resize(depth_ref, ov_size, interpolation=cv2.INTER_AREA)
    _save_gray(out_dir / "depth_overview.png", ov_depth)
    _save_rgb(out_dir / "depth_ink_overview.jpg", render_ink_depth(ov_depth), quality=90)
    _save_rgb(
        out_dir / "depth_m1_overview.jpg",
        render_ink_depth(cv2.resize(depth_mari_work, ov_size, interpolation=cv2.INTER_AREA)),
        quality=90,
    )
    _save_rgb(
        out_dir / "clpd_sem_overview.jpg",
        render_clpd_semantic_map(cv2.resize(sem_work, ov_size, interpolation=cv2.INTER_NEAREST), overview_rgb),
        quality=90,
    )

    # ---- Stage 2: Globally Consistent True-Depth Occlusion-Aware LDI Strata ----
    notify("ldi_strata", 0.30, "阶段2 · 真深度遮挡感知 LDI 切分（连续面无缝 + 真实遮挡锐利撕裂）")
    t_ldi = time.perf_counter()
    # Stage 2 uses exactly 3 object-level layers (far / mid / near)
    k_layers = 3
    if num_layers is not None and int(num_layers) != 3:
        logger.warning("[layering] Stage 2 is fixed to 3 layers; ignoring num_layers=%s", num_layers)

    global_labels_ref, thresholds, ldi_meta = build_layering_labels(
        orig_rgb=dres["ref_rgb"],
        depth=depth_fused_ref,
        depth_raw=depth_raw_aux,
        sem_map=sem_ref,
        sky_hard=sky_hard_ref,
        num_layers=k_layers,
    )
    # Render-only canopy depth smoothing after labels are fixed: keeps tree layer geometry flat
    # without perturbing global depth normalization or the layer assignment.
    t_fol = time.perf_counter()
    depth_render_ref, foliage_meta = stabilize_foliage_depth(
        depth_fused_ref, dres["ref_rgb"], sem_ref, label_map=global_labels_ref
    )
    depth_render_ref, foreground_meta = stabilize_foreground_depth(
        depth_render_ref, global_labels_ref, sem_ref
    )
    depth_fusion_meta["foliage_depth"] = foliage_meta
    depth_fusion_meta["foreground_depth"] = foreground_meta
    timings["foliage_stabilize_s"] = round(time.perf_counter() - t_fol, 3)
    if isinstance(ldi_meta, dict):
        ldi_meta["depth_fusion"] = depth_fusion_meta
    timings["ldi_global_s"] = round(time.perf_counter() - t_ldi, 3)

    water_global_ref = np.maximum(
        detect_water_mask(dres["ref_rgb"], depth_fused_ref),
        cv2.GaussianBlur((sem_ref == ID_RIVER).astype(np.float32), (0, 0), 3.0) * 0.85,
    ).astype(np.float32)

    # ---- Stage 3a: Per-Zone LDI Sheet Extraction + Pure-Context LaMa ----
    notify("zones_lama", 0.36, f"阶段3 · {len(zone_defs)} 分区 LDI 构建 + 遮挡带 LaMa 结构补全")
    t_inpaint = time.perf_counter()
    lama = LaMaInpainter(cfg)
    lama_backend = "none"

    zone_base_max = 1280 if len(zone_defs) > 1 else 1440
    zone_uhd_max = 1920 if len(zone_defs) > 1 else 2048
    zone_records: List[Dict] = []

    for z_idx, zdef in enumerate(zone_defs):
        z_dir = zones_root / zdef["id"]
        z_dir.mkdir(parents=True, exist_ok=True)
        pct = 0.36 + 0.16 * (z_idx / max(len(zone_defs), 1))
        notify("zones_lama", pct, f"分区 {z_idx + 1}/{len(zone_defs)} · K={k_layers} 真深度 LDI + LaMa")

        x0, y0, x1, y1 = zdef["x0"], zdef["y0"], zdef["x1"], zdef["y1"]
        native_crop = full_rgb[y0:y1, x0:x1].copy()
        base_rgb = _fit_multiple8(native_crop, zone_base_max)
        bh, bw = base_rgb.shape[:2]

        rx0 = int(round(zdef["u0"] * ref_w))
        rx1 = max(rx0 + 8, int(round(zdef["u1"] * ref_w)))
        ry0 = int(round(zdef["v0"] * ref_h))
        ry1 = max(ry0 + 8, int(round(zdef["v1"] * ref_h)))

        z_depth, z_labels = resize_zone_label_depth(
            depth_render_ref, global_labels_ref, rx0, ry0, rx1, ry1, bw, bh, k_layers
        )
        z_sem = cv2.resize(sem_ref[ry0:ry1, rx0:rx1], (bw, bh), interpolation=cv2.INTER_NEAREST)
        z_water = cv2.resize(water_global_ref[ry0:ry1, rx0:rx1], (bw, bh), interpolation=cv2.INTER_LINEAR)

        # Also save Marigold raw depth for depth-source ablation view
        wx0 = int(round(zdef["u0"] * depth_mari_work.shape[1]))
        wx1 = max(wx0 + 8, int(round(zdef["u1"] * depth_mari_work.shape[1])))
        wy0 = int(round(zdef["v0"] * depth_mari_work.shape[0]))
        wy1 = max(wy0 + 8, int(round(zdef["v1"] * depth_mari_work.shape[0])))
        z_mari = cv2.resize(depth_mari_work[wy0:wy1, wx0:wx1], (bw, bh), interpolation=cv2.INTER_LINEAR)

        _save_rgb(z_dir / "original.jpg", base_rgb, quality=94)
        _save_gray(z_dir / "depth.png", z_depth)
        _save_gray(z_dir / "depth_m1.png", z_mari)
        _save_gray(z_dir / "depth_global.png", z_depth)
        _save_rgb(z_dir / "depth_ink.jpg", render_ink_depth(z_depth), quality=90)
        _save_rgb(z_dir / "depth_color.jpg", render_colormap_depth(z_depth), quality=90)
        Image.fromarray(compute_normal_map(z_depth, strength=cfg.normal_strength), mode="RGB").save(
            z_dir / "normal.png", compress_level=4
        )
        Image.fromarray(z_sem.astype(np.uint8), mode="L").save(z_dir / "clpd_sem.png", compress_level=3)
        _save_rgb(z_dir / "clpd_sem_vis.jpg", render_clpd_semantic_map(z_sem, base_rgb), quality=90)
        _save_gray(z_dir / "water_mask.png", z_water)
        Image.fromarray(z_labels.astype(np.uint8), mode="L").save(z_dir / "stage2_labels.png", compress_level=3)
        _save_rgb(z_dir / "stage2_color_blocks.jpg", render_color_blocks(base_rgb, z_labels), quality=92)

        z_fg = ((z_labels == k_layers - 1) & np.isin(z_sem, [ID_MOUNTAIN, ID_BUILDING, ID_BRIDGE, ID_ROCK, ID_GRASS])).astype(np.uint8)
        sheets = extract_zone_ldi_sheets(
            depth=z_depth,
            label_map=z_labels,
            num_layers=k_layers,
            thresholds=thresholds,
            occ_thresh=0.04,
            max_parallax_px=58,
            cont_overlap_px=12,
            foreground_mask=z_fg,
        )

        lama_rgbs: List[np.ndarray] = []
        trad_rgbs: List[np.ndarray] = []
        occ_all = np.zeros((bh, bw), dtype=np.float32)

        for sh in sheets:
            exact_orig = (sh.visible_mask > 0) | (sh.cont_overlap_mask > 0)
            if sh.index == 0:
                # Layer 0 skips LaMa -> clean aged-silk extrapolation directly in Stage 3
                lama_rgb = base_rgb.copy()
                trad_rgb = traditional_inpaint_color(base_rgb, sh.visible_mask, sh.inpaint_mask)
            elif sh.inpaint_mask.any():
                # Strictly isolate foreground halo from LaMa context!
                clean_ctx_mask = (exact_orig & (sh.context_exclude == 0)).astype(np.uint8)
                fill_mask = ((sh.inpaint_mask > 0) | (sh.context_exclude > 0)).astype(np.uint8)
                lama_rgb, _, lama_backend = lama.inpaint_layer(
                    rgb=base_rgb,
                    layer_depth=sh.layer_depth,
                    visible_mask=clean_ctx_mask,
                    inpaint_mask=fill_mask,
                    depth_min=sh.depth_min,
                    depth_max=sh.depth_max,
                )
                lama_rgb[exact_orig] = base_rgb[exact_orig]
                trad_rgb = traditional_inpaint_color(base_rgb, clean_ctx_mask, fill_mask)
                trad_rgb[exact_orig] = base_rgb[exact_orig]
            else:
                lama_rgb = base_rgb.copy()
                trad_rgb = base_rgb.copy()

            lama_rgbs.append(lama_rgb)
            trad_rgbs.append(trad_rgb)
            occ_all = np.maximum(occ_all, sh.synth_mask_soft)

        _save_gray(z_dir / "inpaint_mask_all.png", occ_all)
        zone_records.append(
            {
                "zdef": zdef,
                "z_dir": z_dir,
                "native_crop": native_crop,
                "base_rgb": base_rgb,
                "sheets": sheets,
                "z_water": z_water,
                "lama_rgbs": lama_rgbs,
                "trad_rgbs": trad_rgbs,
            }
        )

    lama.release()

    # Release large Stage-1/2 host buffers before loading SDXL (keeps peak RAM low on 16GB machines)
    depth_meta = dres.get("meta", {})
    overview_w, overview_h = overview_rgb.shape[1], overview_rgb.shape[0]
    da3_model_name = depth_meta.get("da3", {}).get("model")
    if not da3_model_name:
        da3_key = Path(str(getattr(cfg, "da3_model", "da3-small"))).name
        da3_model_name = DA3_LABELS.get(da3_key, da3_key)
    if da3_model_name == "missing":
        da3_model_name = "Marigold-fallback"
    del full_rgb, pil_full, dres, depth_ref, depth_work, depth_mari_work
    del sem_work, sem_ref, sky_hard_ref, overview_rgb, ov_depth
    del global_labels_ref, depth_fused_ref, depth_raw_aux, depth_render_ref, water_global_ref
    try:
        del z_depth, z_labels, z_sem, z_water, z_mari, z_fg, occ_all, sheets, lama_rgbs, trad_rgbs
        del native_crop, base_rgb
    except NameError:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Stage 3b: Native-Res Tiled SDXL-Inpainting 1.0 on Type-2 Occlusion Bands Only! ----
    notify("sdxl_inpaint", 0.54, "阶段3 · 分块 SDXL-Inpainting 1.0 遮挡带笔触生成 + 拉普拉斯无缝融合")
    gen_inpainter = GenerativeBandInpainter(cfg, style=style, enable_sd_detail=True)
    gen_backend_used = lama_backend
    detail_backend_used = "uhd-ink-hf-detail"
    total_occ_cov = 0.0
    zones_manifest: List[Dict] = []

    try:
        for z_idx, rec in enumerate(zone_records):
            zdef = rec["zdef"]
            z_dir = rec["z_dir"]
            base_rgb = rec["base_rgb"]
            native_crop = rec["native_crop"]
            sheets = rec["sheets"]
            bh, bw = base_rgb.shape[:2]

            pct = 0.54 + 0.34 * (z_idx / max(len(zone_records), 1))
            notify("sdxl_inpaint", pct, f"分区 {z_idx + 1}/{len(zone_records)} · SDXL-Inpainting 1.0 + UHD 细节")

            layer_metas: List[Dict] = []
            for li, sh in enumerate(sheets):
                lama_rgb = rec["lama_rgbs"][li]
                trad_rgb = rec["trad_rgbs"][li]
                exact_orig = (sh.visible_mask > 0) | (sh.cont_overlap_mask > 0)

                if sh.inpaint_mask.any():
                    # Pass exact_orig as visible context (minus 3px halo) and ONLY Type-2 inpaint_mask!
                    vis_for_sdxl = (exact_orig & (sh.context_exclude == 0)).astype(np.uint8)
                    ours_rgb, gen_backend = gen_inpainter.refine_narrow_band(
                        lama_rgb=lama_rgb,
                        orig_rgb=base_rgb,
                        visible_mask=vis_for_sdxl,
                        inpaint_mask=sh.inpaint_mask,
                        layer_idx=sh.index,
                        water_mask=rec["z_water"],
                    )
                    if "sdxl" in gen_backend:
                        gen_backend_used = gen_backend
                    if sh.index > 0:
                        ours_rgb[exact_orig] = base_rgb[exact_orig]
                else:
                    ours_rgb = base_rgb.copy()

                # Bleed RGB strictly into alpha == 0 exterior so GPU bilinear sampling NEVER sees dark fringes
                ours_bled = bleed_alpha_edges(ours_rgb, sh.render_alpha, radius=6) if sh.index > 0 else ours_rgb
                trad_bled = bleed_alpha_edges(trad_rgb, sh.render_alpha, radius=6) if sh.index > 0 else trad_rgb

                ours_file = f"layer_{sh.index}_ours.png"
                trad_file = f"layer_{sh.index}_trad.png"
                depth_file = f"layer_{sh.index}_depth.png"
                synth_file = f"layer_{sh.index}_synth_mask.png"

                _save_rgba(z_dir / ours_file, ours_bled, sh.render_alpha)
                _save_rgba(z_dir / trad_file, trad_bled, sh.render_alpha)
                _save_gray(z_dir / depth_file, sh.layer_depth)

                # Pack R=synth_mask (Type-2 generated band), G=crisp_visible (for Exploded View), B=silhouette_rim
                mask_pack = np.stack(
                    [
                        np.clip(sh.synth_mask_soft * 255.0, 0, 255).astype(np.uint8),
                        np.clip(sh.crisp_visible * 255.0, 0, 255).astype(np.uint8),
                        np.clip(sh.silhouette_rim * 255.0, 0, 255).astype(np.uint8),
                    ],
                    axis=-1,
                )
                Image.fromarray(mask_pack, mode="RGB").save(z_dir / synth_file, compress_level=4)

                total_occ_cov += sh.occ_coverage
                layer_metas.append(
                    {
                        "index": sh.index,
                        "label": _layer_label(sh.index, k_layers),
                        "depthMin": round(sh.depth_min, 4),
                        "depthMax": round(sh.depth_max, 4),
                        "depthMean": round(sh.depth_mean, 4),
                        "coverage": round(float(sh.visible_mask.mean()), 4),
                        "inpaintCoverage": sh.occ_coverage,
                        "majorOcclusionPx": int(getattr(sh, "major_occ_px", 0)),
                        "thinOcclusionPx": int(getattr(sh, "thin_occ_px", 0)),
                        "oursTexture": ours_file,
                        "tradTexture": trad_file,
                        "depthTexture": depth_file,
                        "synthMask": synth_file,
                    }
                )

            # Remove any stale extra layer files from previous runs with larger K
            for old_i in range(k_layers, 10):
                for suffix in ("ours.png", "trad.png", "depth.png", "synth_mask.png"):
                    (z_dir / f"layer_{old_i}_{suffix}").unlink(missing_ok=True)

            # Streamed UHD detail asset for crisp zoom-in
            uhd_rgb = _fit_multiple8(native_crop, zone_uhd_max)
            uhd_refined, detail_backend_used = gen_inpainter.refine_uhd_texture_generative(uhd_rgb, hf_strength=0.35)
            uhd_h, uhd_w = uhd_refined.shape[:2]
            detail_hf = extract_high_freq_detail(uhd_refined, base_rgb)
            _save_rgb(z_dir / "uhd_detail.jpg", uhd_refined, quality=94)
            Image.fromarray(detail_hf, mode="RGB").save(z_dir / "detail_hf.png", compress_level=4)

            zones_manifest.append(
                {
                    "id": zdef["id"],
                    "index": zdef["index"],
                    "u0": zdef["u0"],
                    "u1": zdef["u1"],
                    "v0": zdef["v0"],
                    "v1": zdef["v1"],
                    "fadeLeft": zdef["fadeLeft"],
                    "fadeRight": zdef["fadeRight"],
                    "fadeTop": zdef["fadeTop"],
                    "fadeBottom": zdef["fadeBottom"],
                    "baseWidth": bw,
                    "baseHeight": bh,
                    "nativeWidth": int(native_crop.shape[1]),
                    "nativeHeight": int(native_crop.shape[0]),
                    "uhdWidth": uhd_w,
                    "uhdHeight": uhd_h,
                    "assets": {
                        "original": "original.jpg",
                        "originalSr": "uhd_detail.jpg",
                        "detailHf": "detail_hf.png",
                        "depth": "depth.png",
                        "depthM1": "depth_m1.png",
                        "depthGlobal": "depth_global.png",
                        "depthInk": "depth_ink.jpg",
                        "depthColor": "depth_color.jpg",
                        "clpdSem": "clpd_sem.png",
                        "clpdSemVis": "clpd_sem_vis.jpg",
                        "normal": "normal.png",
                        "waterMask": "water_mask.png",
                        "inpaintMaskAll": "inpaint_mask_all.png",
                        "labels": "stage2_labels.png",
                        "colorBlocks": "stage2_color_blocks.jpg",
                    },
                    "layers": layer_metas,
                }
            )
    finally:
        gen_inpainter.release()

    timings["inpaint_and_uhd_s"] = round(time.perf_counter() - t_inpaint, 2)
    timings["total_s"] = round(time.perf_counter() - t_total_start, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0

    manifest = {
        "version": 8,
        "paradigm": "true-depth-ldi",
        "id": scene_id,
        "title": title or scene_id,
        "subtitle": subtitle or f"{full_w}×{full_h} | 真深度 LDI（{len(zones_manifest)} 分区）",
        "style": style,
        "layout": layout,
        "width": full_w,
        "height": full_h,
        "aspect": round(full_w / float(full_h), 4),
        "numLayers": k_layers,
        "thresholds": thresholds,
        "ldiMeta": ldi_meta,
        "stage2DepthFusion": depth_fusion_meta,
        "depthMeta": depth_meta,
        "depthMethods": {
            "m1_vit": {
                "label": "复合真深度 (Marigold v1.1 + 掩码DA3 + CLPD + 边缘吸附)",
                "model": f"Marigold-v1.1 + Masked-{da3_model_name} + CLPD-B5 + CUDA-Bilateral",
                "elapsed_s": timings.get("stage1_total_s", 0.0),
            },
        },
        "activeComposition": {
            "preset": "optimal_fusion",
            "weights": {"m1_vit": 1.0},
            "modifiers": ["clpd_sky_water", "clpd_tree_anchor", "clpd_arch_boost"],
        },
        "overview": {
            "image": "overview.jpg",
            "depth": "depth_overview.png",
            "depthInk": "depth_ink_overview.jpg",
            "depthM1": "depth_m1_overview.jpg",
            "clpdSemVis": "clpd_sem_overview.jpg",
            "paperGrain": "paper_grain.png",
            "width": overview_w,
            "height": overview_h,
        },
        "zones": zones_manifest,
        "models": {
            "depth": f"真深度LDI ({k_layers}层 · Marigold-v1.1 + 掩码{da3_model_name} + CLPD-B5)",
            "inpaint": gen_backend_used,
            "detail": detail_backend_used,
            "device": cfg.device,
        },
        "metrics": {
            "timings": timings,
            "peakVramMB": peak_vram_mb,
            "zoneCount": len(zones_manifest),
            "avgOccInpaintCoverage": round(total_occ_cov / max(len(zones_manifest), 1), 4),
        },
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        from ..export.web import write_index

        write_index(out_dir.parent)
    except Exception as exc:
        logger.warning("[web] 场景索引更新失败：%s", exc)
    notify("done", 1.0, f"预处理完成（总耗时 {timings['total_s']:.1f}s，峰值显存 {peak_vram_mb:.0f} MB）")
    return manifest

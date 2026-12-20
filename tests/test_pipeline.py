"""pipeline 基础单元测试（CPU、合成图，无需模型权重）。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.core.common import box_filter, colorize, guided_filter, label, percentile_norm
from src.depth import optimize as depth_optimize, prior as ink_prior
from src.layering import masks as object_masks, order as layer_order, regions as ink_layers


def _synthetic_painting(h: int = 160, w: int = 200) -> np.ndarray:
    """上亮下暗的暖色底 + 底部一块浓墨前景，模拟山水画局部。"""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    base = np.repeat(210.0 - 100.0 * yy, w, axis=1)
    bgr = np.dstack([base * 0.82, base * 0.90, base]).astype(np.float32)
    cv2.rectangle(bgr, (w // 5, int(h * 0.65)), (w * 4 // 5, int(h * 0.97)), (40, 40, 45), -1)
    return np.clip(bgr, 0, 255).astype(np.uint8)


class CommonTest(unittest.TestCase):
    def test_percentile_norm_range(self):
        x = np.linspace(-2.0, 5.0, 1000, dtype=np.float32).reshape(20, 50)
        y = percentile_norm(x, 5, 95)
        self.assertEqual(y.dtype, np.float32)
        self.assertAlmostEqual(float(y.min()), 0.0, places=5)
        self.assertAlmostEqual(float(y.max()), 1.0, places=5)

    def test_box_filter_keeps_constant(self):
        x = np.full((32, 48), 0.37, np.float32)
        np.testing.assert_allclose(box_filter(x, 4), x, atol=1e-6)

    def test_guided_filter_preserves_step_edge(self):
        h, w = 64, 96
        guide = np.zeros((h, w), np.float32)
        guide[:, w // 2:] = 1.0
        out = guided_filter(guide, guide.copy(), r=8, eps=1e-4)
        self.assertEqual(out.shape, guide.shape)
        self.assertLess(float(out[:, w // 4].mean()), 0.02)
        self.assertGreater(float(out[:, w * 3 // 4].mean()), 0.98)

    def test_colorize_and_label(self):
        norm = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
        vis = colorize(norm)
        self.assertEqual(vis.shape, (64, 64, 3))
        self.assertEqual(label(np.zeros((40, 60, 3), np.uint8), "t").shape, (88, 60, 3))


class DepthOptimizeTest(unittest.TestCase):
    def test_optimize_depth_end_to_end(self):
        bgr = _synthetic_painting()
        h, w = bgr.shape[:2]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        d_model = np.tile(np.clip(1.0 - yy * 1.2, 0, 1), (1, w)).astype(np.float32)
        res = depth_optimize.optimize_depth(bgr, d_model, alpha=0.35)
        self.assertEqual(set(res), {"d_model", "prior_raw", "prior", "void", "water",
                                    "fused", "w_model", "conf", "normal", "comps"})
        self.assertEqual(res["fused"].shape, (h, w))
        self.assertGreaterEqual(float(res["fused"].min()), 0.0)
        self.assertLessEqual(float(res["fused"].max()), 1.0)
        self.assertEqual(res["normal"].shape, (h, w, 3))
        self.assertEqual(res["normal"].dtype, np.uint8)

    def test_normal_map_flat_depth(self):
        depth = np.full((64, 64), 0.5, np.float32)
        n = depth_optimize.normal_map(depth)
        b, g, r = (int(v) for v in n[32, 32])  # BGR
        self.assertEqual((b, g), (255, 128))
        self.assertAlmostEqual(r, 128, delta=2)

    def test_void_prior_detects_blank(self):
        h, w = 120, 160
        bgr = np.full((h, w, 3), 250, np.uint8)
        bgr[int(h * 0.6):, :] = 30
        void, _, _ = depth_optimize.void_prior(bgr)
        self.assertGreater(float(void[:h // 4].mean()), 0.8)
        self.assertLess(float(void[int(h * 0.7):].mean()), 0.1)


class InkPriorTest(unittest.TestCase):
    def test_v1_prior_and_fuse(self):
        bgr = _synthetic_painting()
        prior, comps = ink_prior.ink_prior(bgr)
        self.assertEqual(prior.shape, bgr.shape[:2])
        self.assertTrue({"lum", "tex", "vert"} <= set(comps))
        d_model = np.full(bgr.shape[:2], 0.5, np.float32)
        fused, w_model = ink_prior.fuse(d_model, prior, bgr)
        self.assertEqual(fused.shape, prior.shape)
        self.assertTrue(((w_model >= 0.35 - 1e-6) & (w_model <= 1.0 + 1e-6)).all())


class LayerOrderTest(unittest.TestCase):
    def test_reorder_contact_makes_bottom_near(self):
        h, w = 120, 160
        depth = np.tile(np.linspace(0.1, 0.9, h, dtype=np.float32)[:, None], (1, w))
        rank = np.ones((h, w), np.int32)
        rank[h // 2:, :] = 2
        ordered, stats = layer_order.reorder(depth, rank, "contact", beta=0.6)
        by_id = {s["id"]: s for s in stats}
        self.assertLess(by_id[1]["new_level"], by_id[2]["new_level"])
        self.assertGreater(float(ordered[h * 3 // 4].mean()), float(ordered[h // 4].mean()))

    def test_contact_stats(self):
        depth = np.zeros((100, 50), np.float32)
        depth[70:, :] = 0.8
        mask = np.zeros((100, 50), bool)
        mask[40:, :] = True
        s = layer_order.contact_stats(depth, mask)
        self.assertAlmostEqual(s["contact_y"], 0.99, delta=0.02)
        self.assertAlmostEqual(s["contact_depth"], 0.8, places=5)


@unittest.skipUnless(hasattr(cv2, "ximgproc"), "需要 opencv-contrib（cv2.ximgproc）")
class InkLayersTest(unittest.TestCase):
    def test_segment_regions(self):
        bgr = _synthetic_painting(160, 200)
        labels = ink_layers.segment_regions(bgr, max_side=160, max_layers=4)
        self.assertEqual(labels.shape, bgr.shape[:2])
        ids = np.unique(labels)
        self.assertEqual(int(ids.min()), 1)
        self.assertLessEqual(len(ids), 4)


class ObjectMasksTest(unittest.TestCase):
    def _setup(self):
        # 4 个区域号：id1 大背景(类 50%)，id2/id3 同一对象的两段（树冠/树干），id4 孤立小块
        labels = np.ones((100, 100), np.int32)
        labels[:, 50:] = 2
        labels[70:, 50:] = 3
        labels[5:15, 5:15] = 4
        objects = np.zeros((100, 100), np.int32)
        objects[10:, 50:] = 1       # 对象1 覆盖 id2 + id3（id3 完整在对象内）
        objects[5:17, 5:15] = 2     # 对象2 覆盖 id4(主体) + 少量 id1
        return labels, objects

    def test_same_object_merged_into_majority_group(self):
        labels, objects = self._setup()
        groups = {"near": {1}, "mid": {2, 4}, "far": {3}}
        # 对象1: id2 占 72%、id3 占 27% → id3 应被并入 id2 所在组 mid
        new, moves, _ = object_masks.apply_object_constraints(labels, objects, groups)
        self.assertEqual(new["mid"], {2, 3, 4})
        self.assertEqual(new["far"], set())
        self.assertEqual(len(moves), 1)
        self.assertIn("id3", moves[0])

    def test_ambiguous_or_oversized_left_untouched(self):
        labels, objects = self._setup()
        # 对象2: id1 面积远大于对象，不应被移动
        groups = {"near": {2, 3}, "mid": {1}, "far": {4}}
        new, moves, notes = object_masks.apply_object_constraints(labels, objects, groups)
        self.assertEqual(new["mid"], {1})
        self.assertEqual(new["far"], {4})
        self.assertTrue(any("面积远大于对象" in n for n in notes))

    def test_largest_first_partition(self):
        masks = np.zeros((3, 20, 20), bool)
        masks[0, :, :10] = True          # 左半
        masks[1, :, :] = True            # 最大：全图（应最先占满）
        masks[2, :5, :5] = True          # 最小：被覆盖，应被丢弃
        scores = np.array([0.9, 0.8, 0.9], np.float32)
        obj, info = object_masks.largest_first_partition(masks, scores)
        self.assertEqual(len(info), 1)
        self.assertTrue((obj == 1).all())
        self.assertEqual(info[0]["mask"], 1)


class AutoGroupTest(unittest.TestCase):
    def test_optimal_1d_clusters(self):
        from src.layering.grouping import optimal_1d_clusters
        vals = np.array([0.10, 0.12, 0.50, 0.52, 0.90, 0.92], np.float32)
        assign = optimal_1d_clusters(vals, np.ones(6, np.float32), k=3)
        self.assertEqual(list(assign), [0, 0, 1, 1, 2, 2])

    def test_build_units_merges_object_regions(self):
        from src.layering.grouping import build_units
        labels = np.ones((40, 60), np.int32)
        labels[:, 20:30] = 2
        labels[:, 30:] = 3
        objects = np.zeros((40, 60), np.int32)
        objects[:, 20:] = 1          # 对象1 主体 id3(占 75%) + id2(占 25%) -> 应合并
        unit_labels, unit_regions = build_units(labels, objects)
        self.assertEqual(len(unit_regions), 2)
        self.assertIn([2, 3], list(unit_regions.values()))
        self.assertTrue((unit_labels[:, 20:] == unit_labels[0, 20]).all())


class ExportWebTest(unittest.TestCase):
    def test_bake_scene_manifest(self):
        import json
        import tempfile
        from pathlib import Path

        from src.export import web as export_web

        with tempfile.TemporaryDirectory() as td:
            scene_dir = Path(td) / "demo_scene"
            (scene_dir / "layers3").mkdir(parents=True)
            h, w = 32, 48
            bgr = np.full((h, w, 3), 180, np.uint8)
            cv2.imwrite(str(scene_dir / "original.jpg"), bgr)
            d = np.linspace(0, 1, h * w, dtype=np.float32).reshape(h, w)
            cv2.imwrite(str(scene_dir / "depth16.png"), (d * 65535).round().astype(np.uint16))
            cv2.imwrite(str(scene_dir / "depth_model16.png"), (d * 65535).round().astype(np.uint16))
            cv2.imwrite(str(scene_dir / "normal.png"), np.full((h, w, 3), 128, np.uint8))
            labels = np.ones((h, w), np.uint8)
            labels[:, w // 2:] = 2
            cv2.imwrite(str(scene_dir / "labels.png"), labels)
            rgba = np.dstack([bgr, np.full((h, w), 255, np.uint8)])
            for name in ("far", "mid", "near"):
                cv2.imwrite(str(scene_dir / "layers3" / f"{name}.png"), rgba)
            cv2.imwrite(str(scene_dir / "layers3" / "inpaint_mask.png"), np.zeros((h, w), np.uint8))
            (scene_dir / "layers3" / "layers3.json").write_text(json.dumps({
                "groups": {"near": [2], "mid": [], "far": [1]},
                "shift_px": {"near": 24, "mid": 10, "far": 3},
                "coverage": {"near": 0.5, "mid": 0.0}, "inpainted_fraction": 0.01,
            }), encoding="utf-8")
            (scene_dir / "scene.json").write_text(json.dumps({
                "image": {"file": "original.jpg", "width": w, "height": h},
                "optimize": {"alpha": 0.35, "framing": "gaoyuan", "void_strength": 0.85},
                "layers": [{"id": 1, "level": 0.2, "contact_y": 0.3, "area": 0.5},
                           {"id": 2, "level": 0.8, "contact_y": 0.9, "area": 0.5}],
                "max_shift_px": 80,
            }), encoding="utf-8")

            out_root = Path(td) / "web"
            manifest = export_web.bake_scene(scene_dir, out_root, max_side=64, quality=80,
                                             overview_size=32)
            self.assertEqual(manifest["id"], "demo_scene")
            self.assertEqual(manifest["layout"], "single")
            zone = manifest["zones"][0]
            self.assertEqual([l["name"] for l in zone["layers"]], ["far", "mid", "near"])
            self.assertEqual(zone["layers"][2]["shiftPx"], 24)
            self.assertIn("inpaintMask", zone["assets"])
            for rel in ("manifest.json", "overview.jpg", "depth.png", "inpaint_mask.png",
                        "layers/far.webp", "layers/mid.webp", "layers/near.webp"):
                self.assertTrue((out_root / "demo_scene" / rel).exists(), rel)


if __name__ == "__main__":
    unittest.main()

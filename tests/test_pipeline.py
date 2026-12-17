"""pipeline 基础单元测试（CPU、合成图，无需模型权重）。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from pipeline import depth_optimize, ink_layers, ink_prior, layer_order
from pipeline.common import box_filter, colorize, guided_filter, label, percentile_norm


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


if __name__ == "__main__":
    unittest.main()

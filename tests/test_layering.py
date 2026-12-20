"""Unit tests for the unified layering and depth-fusion modules (CPU, synthetic arrays)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.depth import fusion
from src.layering import labels as layering


class ColorBlockTest(unittest.TestCase):
    def test_render_color_blocks(self):
        rgb = np.full((32, 48, 3), 180, np.uint8)
        labels = np.zeros((32, 48), np.int32)
        labels[10:20, 16:32] = 1
        labels[20:, 30:] = 2
        vis = layering.render_color_blocks(rgb, labels)
        self.assertEqual(vis.shape, (32, 48, 3))
        self.assertEqual(vis.dtype, np.uint8)

    def test_absorb_small_components(self):
        labels = np.ones((30, 30), np.int32)
        labels[10:12, 10:12] = 2  # 4 px < 0.01 * 900
        out, info = layering.absorb_small_components(labels, min_area=0.01)
        self.assertTrue((out == 1).all())
        self.assertEqual(info["merged"], 1)
        self.assertEqual(info["absorbed_px"], 4)

    def test_enclosed_hole_force(self):
        labels = np.full((40, 40), 2, np.int32)
        labels[14:22, 14:22] = 1  # fully enclosed by layer 2
        out, info = layering.resolve_enclosed_holes(labels, None, force=True)
        self.assertTrue((out == 2).all())
        self.assertEqual(info["filled"], 1)
        self.assertEqual(info["details"][0]["from"], 1)
        self.assertEqual(info["details"][0]["to"], 2)


class LowTextureConstraintTest(unittest.TestCase):
    def test_gated_sky_and_water(self):
        h, w = 60, 80
        sem = np.zeros((h, w), np.int32)
        labels = np.ones((h, w), np.int32)
        # top-connected mid sky -> far 0
        sem[0:10, 10:30] = 10
        # non-top cloud patch -> preserved
        sem[20:30, 10:20] = 4
        # small coherent water component -> majority layer 2
        sem[40:50, 10:30] = 1
        labels[40:43, 10:30] = 1
        labels[43:50, 10:30] = 2
        grad = np.zeros((h, w), np.float32)
        out, info = layering.apply_lowtex_semantic_constraint(
            labels, sem, grad, grad_pct=100.0, min_area=0.002,
            sky_top_frac=0.01, water_max_area=0.08, water_min_purity=0.65)
        self.assertTrue((out[0:10, 10:30] == 0).all())
        self.assertTrue((out[20:30, 10:20] == 1).all())
        self.assertTrue((out[40:50, 10:30] == 2).all())
        self.assertEqual(len(info["skycloud"]), 1)
        self.assertEqual(len(info["water"]), 1)
        self.assertEqual(info["water"][0]["to"], 2)


class DepthFusionTest(unittest.TestCase):
    def test_priors_and_void(self):
        h, w = 96, 128
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        base = np.repeat(220.0 - 90.0 * yy, w, axis=1)
        bgr = np.dstack([base * 0.82, base * 0.90, base]).astype(np.float32)
        cv2.rectangle(bgr, (w // 5, int(h * 0.65)), (w * 4 // 5, int(h * 0.95)), (40, 40, 45), -1)
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        prior, _ = fusion.ink_prior_v2(bgr)
        void, water, _ = fusion.void_prior(bgr)
        out = fusion.apply_void(prior, void, water, strength=0.85)
        for arr in (prior, void, water, out):
            self.assertEqual(arr.shape, (h, w))
            self.assertGreaterEqual(float(arr.min()), 0.0)
            self.assertLessEqual(float(arr.max()), 1.0)

    def test_percentile_norm(self):
        x = np.linspace(-2.0, 5.0, 500, dtype=np.float32).reshape(20, 25)
        y = fusion.percentile_norm(x, 5, 95)
        self.assertAlmostEqual(float(y.min()), 0.0, places=5)
        self.assertAlmostEqual(float(y.max()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()

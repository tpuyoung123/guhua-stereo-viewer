"""Unit tests for the unified layering and depth-fusion modules (CPU, synthetic arrays)."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.depth import engine as depth_engine
from src.depth import fusion
from src.layering import labels as layering
from src.layering import ldi as ldi_layers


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


class TreeConsistencyTest(unittest.TestCase):
    def test_large_tree_locked_with_ink_fringe(self):
        h, w = 80, 120
        bgr = np.full((h, w, 3), 235, np.uint8)
        sem = np.zeros((h, w), np.int32)
        labels = np.zeros((h, w), np.int32)
        sem[10:65, 10:60] = 3
        bgr[10:65, 10:60] = 55
        labels[10:40, 10:60] = 2
        labels[40:65, 10:60] = 0
        # Dark needle fringe outside CLPD tree mask (misclassified as cloud)
        sem[20:45, 61:64] = 4
        bgr[20:45, 61:64] = 45
        depth = np.full((h, w), 0.35, np.float32)
        out, info = layering.apply_clpd_tree_vote(
            labels, sem, depth, bgr=bgr, mode="majority", close_r=2,
            min_area=0.0005, max_area=0.80, root_ground=False,
            fringe_r=4, ink_delta=0.04,
        )
        self.assertTrue((out[10:65, 10:60] == 2).all())
        self.assertTrue((out[20:45, 61:64] == 2).all())
        self.assertGreater(info["fringe_px"], 0)


class LdiThinOcclusionTest(unittest.TestCase):
    def test_thin_needle_border_demoted_to_overlap(self):
        h, w = 80, 160
        depth = np.full((h, w), 0.35, np.float32)
        labels = np.ones((h, w), np.int32)
        labels[:10, :] = 0
        depth[:10, :] = 0.10
        depth[30:55, 20:50] = 0.85
        labels[30:55, 20:50] = 2
        depth[40, 120:130] = 0.85
        labels[40, 120:130] = 2
        sheets = ldi_layers.extract_zone_ldi_sheets(
            depth, labels, num_layers=3, thresholds=[0.0, 0.25, 0.6, 1.0001],
            occ_thresh=0.055, max_parallax_px=24,
        )
        mid = sheets[1]
        self.assertGreater(int(mid.inpaint_mask[30:55, 20:50].sum()), 0)
        self.assertEqual(int(mid.inpaint_mask[35:46, 115:135].sum()), 0)
        self.assertGreater(int(mid.cont_overlap_mask[35:46, 115:135].sum()), 0)
        self.assertGreater(mid.major_occ_px, 0)
        self.assertGreater(mid.thin_occ_px, 0)

    def test_label_consistent_zone_resample(self):
        labels = np.full((40, 60), 2, np.int32)
        labels[0:2, 0:2] = 0  # tiny far-layer hole inside a 3x4 near-tree destination cell
        depth = np.full((40, 60), 0.92, np.float32)
        depth[0:2, 0:2] = 0.08
        z_depth, z_labels = ldi_layers.resize_zone_label_depth(
            depth, labels, 0, 0, 60, 40, 20, 10, 3
        )
        self.assertTrue((z_labels == 2).all())
        self.assertGreater(float(z_depth.min()), 0.85)

    def test_smooth_exterior_depth_has_no_voronoi_cliffs(self):
        depth = np.full((64, 64), 0.5, np.float32)
        support = np.zeros((64, 64), bool)
        support[8:24, 8:24] = True
        support[40:56, 40:56] = True
        depth[support] = 0.9
        out = ldi_layers._smooth_exterior_depth(depth, support)
        self.assertTrue(np.allclose(out[support], 0.9, atol=1e-5))
        gy = np.abs(np.diff(out, axis=0))
        gx = np.abs(np.diff(out, axis=1))
        self.assertLess(float(max(gx.max(), gy.max())), 0.2)


class FoliageDepthTest(unittest.TestCase):
    def test_flattens_canopy_depth_jitter(self):
        h, w = 80, 120
        rgb = np.full((h, w, 3), 230, np.uint8)
        sem = np.zeros((h, w), np.int32)
        y0, y1, x0, x1 = 15, 60, 20, 80
        rgb[y0:y1, x0:x1] = 45
        sem[y0:y1, x0:x1] = 3
        rgb[25:45, 82:86] = 40
        sem[25:45, 82:86] = 4
        depth = np.full((h, w), 0.35, np.float32)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        depth[y0:y1, x0:x1] = 0.75 + 0.15 * ((yy + xx) % 2).astype(np.float32)
        out, info = depth_engine.stabilize_foliage_depth(depth, rgb, sem)
        self.assertLess(float(out[y0:y1, x0:x1].std()), float(depth[y0:y1, x0:x1].std()))
        self.assertLess(info["after_lap"], info["before_lap"])
        self.assertGreater(info["tree_px"], (y1 - y0) * (x1 - x0))
        self.assertAlmostEqual(float(out[70, 110]), 0.35, places=5)


if __name__ == "__main__":
    unittest.main()
